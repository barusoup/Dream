//! BC7 block compression: a quality-first encoder and a complete decoder.
//!
//! BC7 stores every 4x4 texel block in 16 bytes (8 bits per texel, a quarter
//! of RGBA8) and GPUs sample it natively, so a BC7 texture costs a quarter of
//! the memory and bandwidth of the same image in RGBA8, mip chain included.
//!
//! The encoder tries mode 6 (one RGBA endpoint pair, 16 levels) on every
//! block, mode 1 (two subsets over the 64 partitions, 8 levels each) on
//! opaque blocks and mode 5 (separate colour and alpha) on blocks with
//! alpha, and keeps whichever reconstructs the block with the least squared
//! error. Endpoints come from a principal-axis fit refined by least squares
//! with every p-bit choice tried. Blocks encode in parallel.
//!
//! The decoder implements all eight modes (with their partition and anchor
//! tables), so it reads BC7 from any encoder. It is the CPU fallback for
//! devices without BC support and the source of RGBA8 for CPU consumers.

/// Bytes in one 4x4 block.
pub const BLOCK_BYTES: usize = 16;

#[derive(Clone, Copy)]
struct ModeInfo {
    subsets: usize,
    partition_bits: u32,
    rotation_bits: u32,
    index_sel_bits: u32,
    color_bits: u32,
    alpha_bits: u32,
    endpoint_pbits: bool,
    shared_pbits: bool,
    index_bits: u32,
    index2_bits: u32,
}

#[allow(clippy::too_many_arguments)]
const fn mode(
    subsets: usize,
    partition_bits: u32,
    rotation_bits: u32,
    index_sel_bits: u32,
    color_bits: u32,
    alpha_bits: u32,
    endpoint_pbits: bool,
    shared_pbits: bool,
    index_bits: u32,
    index2_bits: u32,
) -> ModeInfo {
    ModeInfo {
        subsets,
        partition_bits,
        rotation_bits,
        index_sel_bits,
        color_bits,
        alpha_bits,
        endpoint_pbits,
        shared_pbits,
        index_bits,
        index2_bits,
    }
}

const MODES: [ModeInfo; 8] = [
    mode(3, 4, 0, 0, 4, 0, true, false, 3, 0),
    mode(2, 6, 0, 0, 6, 0, false, true, 3, 0),
    mode(3, 6, 0, 0, 5, 0, false, false, 2, 0),
    mode(2, 6, 0, 0, 7, 0, true, false, 2, 0),
    mode(1, 0, 2, 1, 5, 6, false, false, 2, 3),
    mode(1, 0, 2, 0, 7, 8, false, false, 2, 2),
    mode(1, 0, 0, 0, 7, 7, true, false, 4, 0),
    mode(2, 6, 0, 0, 5, 5, true, false, 2, 0),
];

const WEIGHTS2: [u32; 4] = [0, 21, 43, 64];
const WEIGHTS3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const WEIGHTS4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

fn weights(bits: u32) -> &'static [u32] {
    match bits {
        2 => &WEIGHTS2,
        3 => &WEIGHTS3,
        _ => &WEIGHTS4,
    }
}

// Partition, anchor and weight tables of the BC7 specification (the same
// values as DirectXTex and bc7enc). Tests check every anchor lies in its own
// subset and the two-subset table against its 16-bit mask form.
#[rustfmt::skip]
const PARTITION2: [[u8; 16]; 64] = [
    [0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1],[0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1],[0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1],[0,0,0,1,0,0,1,1,0,0,1,1,0,1,1,1],
    [0,0,0,0,0,0,0,1,0,0,0,1,0,0,1,1],[0,0,1,1,0,1,1,1,0,1,1,1,1,1,1,1],[0,0,0,1,0,0,1,1,0,1,1,1,1,1,1,1],[0,0,0,0,0,0,0,1,0,0,1,1,0,1,1,1],
    [0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,1],[0,0,1,1,0,1,1,1,1,1,1,1,1,1,1,1],[0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1],[0,0,0,0,0,0,0,0,0,0,0,1,0,1,1,1],
    [0,0,0,1,0,1,1,1,1,1,1,1,1,1,1,1],[0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1],[0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1],[0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1],
    [0,0,0,0,1,0,0,0,1,1,1,0,1,1,1,1],[0,1,1,1,0,0,0,1,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,1,0,0,0,1,1,1,0],[0,1,1,1,0,0,1,1,0,0,0,1,0,0,0,0],
    [0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0],[0,0,0,0,1,0,0,0,1,1,0,0,1,1,1,0],[0,0,0,0,0,0,0,0,1,0,0,0,1,1,0,0],[0,1,1,1,0,0,1,1,0,0,1,1,0,0,0,1],
    [0,0,1,1,0,0,0,1,0,0,0,1,0,0,0,0],[0,0,0,0,1,0,0,0,1,0,0,0,1,1,0,0],[0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0],[0,0,1,1,0,1,1,0,0,1,1,0,1,1,0,0],
    [0,0,0,1,0,1,1,1,1,1,1,0,1,0,0,0],[0,0,0,0,1,1,1,1,1,1,1,1,0,0,0,0],[0,1,1,1,0,0,0,1,1,0,0,0,1,1,1,0],[0,0,1,1,1,0,0,1,1,0,0,1,1,1,0,0],
    [0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1],[0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1],[0,1,0,1,1,0,1,0,0,1,0,1,1,0,1,0],[0,0,1,1,0,0,1,1,1,1,0,0,1,1,0,0],
    [0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0],[0,1,0,1,0,1,0,1,1,0,1,0,1,0,1,0],[0,1,1,0,1,0,0,1,0,1,1,0,1,0,0,1],[0,1,0,1,1,0,1,0,1,0,1,0,0,1,0,1],
    [0,1,1,1,0,0,1,1,1,1,0,0,1,1,1,0],[0,0,0,1,0,0,1,1,1,1,0,0,1,0,0,0],[0,0,1,1,0,0,1,0,0,1,0,0,1,1,0,0],[0,0,1,1,1,0,1,1,1,1,0,1,1,1,0,0],
    [0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0],[0,0,1,1,1,1,0,0,1,1,0,0,0,0,1,1],[0,1,1,0,0,1,1,0,1,0,0,1,1,0,0,1],[0,0,0,0,0,1,1,0,0,1,1,0,0,0,0,0],
    [0,1,0,0,1,1,1,0,0,1,0,0,0,0,0,0],[0,0,1,0,0,1,1,1,0,0,1,0,0,0,0,0],[0,0,0,0,0,0,1,0,0,1,1,1,0,0,1,0],[0,0,0,0,0,1,0,0,1,1,1,0,0,1,0,0],
    [0,1,1,0,1,1,0,0,1,0,0,1,0,0,1,1],[0,0,1,1,0,1,1,0,1,1,0,0,1,0,0,1],[0,1,1,0,0,0,1,1,1,0,0,1,1,1,0,0],[0,0,1,1,1,0,0,1,1,1,0,0,0,1,1,0],
    [0,1,1,0,1,1,0,0,1,1,0,0,1,0,0,1],[0,1,1,0,0,0,1,1,0,0,1,1,1,0,0,1],[0,1,1,1,1,1,1,0,1,0,0,0,0,0,0,1],[0,0,0,1,1,0,0,0,1,1,1,0,0,1,1,1],
    [0,0,0,0,1,1,1,1,0,0,1,1,0,0,1,1],[0,0,1,1,0,0,1,1,1,1,1,1,0,0,0,0],[0,0,1,0,0,0,1,0,1,1,1,0,1,1,1,0],[0,1,0,0,0,1,0,0,0,1,1,1,0,1,1,1],
];

#[rustfmt::skip]
const PARTITION3: [[u8; 16]; 64] = [
    [0,0,1,1,0,0,1,1,0,2,2,1,2,2,2,2],[0,0,0,1,0,0,1,1,2,2,1,1,2,2,2,1],[0,0,0,0,2,0,0,1,2,2,1,1,2,2,1,1],[0,2,2,2,0,0,2,2,0,0,1,1,0,1,1,1],
    [0,0,0,0,0,0,0,0,1,1,2,2,1,1,2,2],[0,0,1,1,0,0,1,1,0,0,2,2,0,0,2,2],[0,0,2,2,0,0,2,2,1,1,1,1,1,1,1,1],[0,0,1,1,0,0,1,1,2,2,1,1,2,2,1,1],
    [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2],[0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2],[0,0,0,0,1,1,1,1,2,2,2,2,2,2,2,2],[0,0,1,2,0,0,1,2,0,0,1,2,0,0,1,2],
    [0,1,1,2,0,1,1,2,0,1,1,2,0,1,1,2],[0,1,2,2,0,1,2,2,0,1,2,2,0,1,2,2],[0,0,1,1,0,1,1,2,1,1,2,2,1,2,2,2],[0,0,1,1,2,0,0,1,2,2,0,0,2,2,2,0],
    [0,0,0,1,0,0,1,1,0,1,1,2,1,1,2,2],[0,1,1,1,0,0,1,1,2,0,0,1,2,2,0,0],[0,0,0,0,1,1,2,2,1,1,2,2,1,1,2,2],[0,0,2,2,0,0,2,2,0,0,2,2,1,1,1,1],
    [0,1,1,1,0,1,1,1,0,2,2,2,0,2,2,2],[0,0,0,1,0,0,0,1,2,2,2,1,2,2,2,1],[0,0,0,0,0,0,1,1,0,1,2,2,0,1,2,2],[0,0,0,0,1,1,0,0,2,2,1,0,2,2,1,0],
    [0,1,2,2,0,1,2,2,0,0,1,1,0,0,0,0],[0,0,1,2,0,0,1,2,1,1,2,2,2,2,2,2],[0,1,1,0,1,2,2,1,1,2,2,1,0,1,1,0],[0,0,0,0,0,1,1,0,1,2,2,1,1,2,2,1],
    [0,0,2,2,1,1,0,2,1,1,0,2,0,0,2,2],[0,1,1,0,0,1,1,0,2,0,0,2,2,2,2,2],[0,0,1,1,0,1,2,2,0,1,2,2,0,0,1,1],[0,0,0,0,2,0,0,0,2,2,1,1,2,2,2,1],
    [0,0,0,0,0,0,0,2,1,1,2,2,1,2,2,2],[0,2,2,2,0,0,2,2,0,0,1,2,0,0,1,1],[0,0,1,1,0,0,1,2,0,0,2,2,0,2,2,2],[0,1,2,0,0,1,2,0,0,1,2,0,0,1,2,0],
    [0,0,0,0,1,1,1,1,2,2,2,2,0,0,0,0],[0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0],[0,1,2,0,2,0,1,2,1,2,0,1,0,1,2,0],[0,0,1,1,2,2,0,0,1,1,2,2,0,0,1,1],
    [0,0,1,1,1,1,2,2,2,2,0,0,0,0,1,1],[0,1,0,1,0,1,0,1,2,2,2,2,2,2,2,2],[0,0,0,0,0,0,0,0,2,1,2,1,2,1,2,1],[0,0,2,2,1,1,2,2,0,0,2,2,1,1,2,2],
    [0,0,2,2,0,0,1,1,0,0,2,2,0,0,1,1],[0,2,2,0,1,2,2,1,0,2,2,0,1,2,2,1],[0,1,0,1,2,2,2,2,2,2,2,2,0,1,0,1],[0,0,0,0,2,1,2,1,2,1,2,1,2,1,2,1],
    [0,1,0,1,0,1,0,1,0,1,0,1,2,2,2,2],[0,2,2,2,0,1,1,1,0,2,2,2,0,1,1,1],[0,0,0,2,1,1,1,2,0,0,0,2,1,1,1,2],[0,0,0,0,2,1,1,2,2,1,1,2,2,1,1,2],
    [0,2,2,2,0,1,1,1,0,1,1,1,0,2,2,2],[0,0,0,2,1,1,1,2,1,1,1,2,0,0,0,2],[0,1,1,0,0,1,1,0,0,1,1,0,2,2,2,2],[0,0,0,0,0,0,0,0,2,1,1,2,2,1,1,2],
    [0,1,1,0,0,1,1,0,2,2,2,2,2,2,2,2],[0,0,2,2,0,0,1,1,0,0,1,1,0,0,2,2],[0,0,2,2,1,1,2,2,1,1,2,2,0,0,2,2],[0,0,0,0,0,0,0,0,0,0,0,0,2,1,1,2],
    [0,0,0,2,0,0,0,1,0,0,0,2,0,0,0,1],[0,2,2,2,1,2,2,2,0,2,2,2,1,2,2,2],[0,1,0,1,2,2,2,2,2,2,2,2,2,2,2,2],[0,1,1,1,2,0,1,1,2,2,0,1,2,2,2,0],
];

/// Bit `i` is set when texel `i` belongs to subset 1 of a two-subset
/// partition (the 16-bit mask form used by BC7 reference code).
#[cfg(test)]
#[rustfmt::skip]
const PARTITION2_MASK: [u16; 64] = [
    0xCCCC,0x8888,0xEEEE,0xECC8,0xC880,0xFEEC,0xFEC8,0xEC80,0xC800,0xFFEC,0xFE80,0xE800,0xFFE8,0xFF00,0xFFF0,0xF000,
    0xF710,0x008E,0x7100,0x08CE,0x008C,0x7310,0x3100,0x8CCE,0x088C,0x3110,0x6666,0x366C,0x17E8,0x0FF0,0x718E,0x399C,
    0xAAAA,0xF0F0,0x5A5A,0x33CC,0x3C3C,0x55AA,0x9696,0xA55A,0x73CE,0x13C8,0x324C,0x3BDC,0x6996,0xC33C,0x9966,0x0660,
    0x0272,0x04E4,0x4E40,0x2720,0xC936,0x936C,0x39C6,0x639C,0x9336,0x9CC6,0x817E,0xE718,0xCCF0,0x0FCC,0x7744,0xEE22,
];

#[rustfmt::skip]
const ANCHOR2: [u8; 64] = [
    15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15, 15, 2, 8, 2, 2, 8, 8,15,  2, 8, 2, 2, 8, 8, 2, 2,
    15,15, 6, 8, 2, 8,15,15,  2, 8, 2, 2, 2,15,15, 6,  6, 2, 6, 8,15,15, 2, 2, 15,15,15,15,15, 2, 2,15,
];

#[rustfmt::skip]
const ANCHOR3_1: [u8; 64] = [
     3, 3,15,15, 8, 3,15,15,  8, 8, 6, 6, 6, 5, 3, 3,  3, 3, 8,15, 3, 3, 6,10,  5, 8, 8, 6, 8, 5,15,15,
     8,15, 3, 5, 6,10, 8,15, 15, 3,15, 5,15,15,15,15,  3,15, 5, 5, 5, 8, 5,10,  5,10, 8,13,15,12, 3, 3,
];

#[rustfmt::skip]
const ANCHOR3_2: [u8; 64] = [
    15, 8, 8, 3,15,15, 3, 8, 15,15,15,15,15,15,15, 8, 15, 8,15, 3,15, 8,15, 8,  3,15, 6,10,15,15,10, 8,
    15, 3,15,10,10, 8, 9,10,  6,15, 8,15, 3, 6, 6, 8, 15, 3,15,15,15,15,15,15, 15,15,15,15, 3,15,15, 8,
];

/// Subset of texel `i` and the anchor texel of each subset.
fn subset_of(subsets: usize, partition: usize, i: usize) -> usize {
    match subsets {
        2 => PARTITION2[partition][i] as usize,
        3 => PARTITION3[partition][i] as usize,
        _ => 0,
    }
}

fn anchors(subsets: usize, partition: usize) -> [usize; 3] {
    match subsets {
        2 => [0, ANCHOR2[partition] as usize, 0],
        3 => [
            0,
            ANCHOR3_1[partition] as usize,
            ANCHOR3_2[partition] as usize,
        ],
        _ => [0, 0, 0],
    }
}

/// Bit-replicate an `n`-bit value to eight bits.
fn expand(value: u32, bits: u32) -> u32 {
    if bits >= 8 {
        return value & 0xff;
    }
    let v = value << (8 - bits);
    v | (v >> bits)
}

fn interpolate(e0: u32, e1: u32, weight: u32) -> u32 {
    ((64 - weight) * e0 + weight * e1 + 32) >> 6
}

struct BitReader {
    bits: u128,
    pos: u32,
}

impl BitReader {
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let value = ((self.bits >> self.pos) & ((1u128 << n) - 1)) as u32;
        self.pos += n;
        value
    }
}

#[derive(Default)]
struct BitWriter {
    bits: u128,
    pos: u32,
}

impl BitWriter {
    fn write(&mut self, value: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.bits |= ((value as u128) & ((1u128 << n) - 1)) << self.pos;
        self.pos += n;
    }

    fn finish(self) -> [u8; 16] {
        debug_assert_eq!(self.pos, 128);
        self.bits.to_le_bytes()
    }
}

/// Decode one 16-byte BC7 block to 16 RGBA8 texels in row order. Reserved
/// mode bytes decode to transparent black, as the specification requires.
pub fn decode_block(block: &[u8; 16]) -> [[u8; 4]; 16] {
    let bits = u128::from_le_bytes(*block);
    let mode_index = (block[0]).trailing_zeros() as usize;
    if mode_index >= 8 {
        return [[0; 4]; 16];
    }
    let m = MODES[mode_index];
    let mut r = BitReader {
        bits,
        pos: mode_index as u32 + 1,
    };
    let partition = r.read(m.partition_bits) as usize;
    let rotation = r.read(m.rotation_bits);
    let index_sel = r.read(m.index_sel_bits);
    let ns = m.subsets;
    let mut ep = [[[0u32; 4]; 2]; 3];
    for c in 0..3 {
        for subset in ep.iter_mut().take(ns) {
            for e in subset.iter_mut() {
                e[c] = r.read(m.color_bits);
            }
        }
    }
    if m.alpha_bits > 0 {
        for subset in ep.iter_mut().take(ns) {
            for e in subset.iter_mut() {
                e[3] = r.read(m.alpha_bits);
            }
        }
    }
    let (mut cbits, mut abits) = (m.color_bits, m.alpha_bits);
    if m.endpoint_pbits {
        for subset in ep.iter_mut().take(ns) {
            for e in subset.iter_mut() {
                let p = r.read(1);
                for v in e.iter_mut() {
                    *v = (*v << 1) | p;
                }
            }
        }
    }
    if m.shared_pbits {
        for subset in ep.iter_mut().take(ns) {
            let p = r.read(1);
            for e in subset.iter_mut() {
                for v in e.iter_mut() {
                    *v = (*v << 1) | p;
                }
            }
        }
    }
    if m.endpoint_pbits || m.shared_pbits {
        cbits += 1;
        if abits > 0 {
            abits += 1;
        }
    }
    for subset in ep.iter_mut().take(ns) {
        for e in subset.iter_mut() {
            for v in e.iter_mut().take(3) {
                *v = expand(*v, cbits);
            }
            e[3] = if abits > 0 { expand(e[3], abits) } else { 255 };
        }
    }
    let anchor = anchors(ns, partition);
    let mut idx = [0u32; 16];
    for (i, slot) in idx.iter_mut().enumerate() {
        let s = subset_of(ns, partition, i);
        let n = m.index_bits - u32::from(i == anchor[s]);
        *slot = r.read(n);
    }
    let mut idx2 = [0u32; 16];
    if m.index2_bits > 0 {
        for (i, slot) in idx2.iter_mut().enumerate() {
            *slot = r.read(m.index2_bits - u32::from(i == 0));
        }
    }
    let mut out = [[0u8; 4]; 16];
    for (i, texel) in out.iter_mut().enumerate() {
        let s = subset_of(ns, partition, i);
        let (e0, e1) = (ep[s][0], ep[s][1]);
        let (ci, cb, ai, ab) = if m.index2_bits == 0 {
            (idx[i], m.index_bits, idx[i], m.index_bits)
        } else if index_sel == 0 {
            (idx[i], m.index_bits, idx2[i], m.index2_bits)
        } else {
            (idx2[i], m.index2_bits, idx[i], m.index_bits)
        };
        let cw = weights(cb)[ci as usize];
        let aw = weights(ab)[ai as usize];
        let mut px = [0u32; 4];
        for c in 0..3 {
            px[c] = interpolate(e0[c], e1[c], cw);
        }
        px[3] = interpolate(e0[3], e1[3], aw);
        match rotation {
            1 => px.swap(0, 3),
            2 => px.swap(1, 3),
            3 => px.swap(2, 3),
            _ => {}
        }
        *texel = px.map(|v| v.min(255) as u8);
    }
    out
}

/// Bytes of a BC7 image of `width` x `height` texels (one mip level).
pub fn level_bytes(width: u32, height: u32) -> usize {
    width.div_ceil(4) as usize * height.div_ceil(4) as usize * BLOCK_BYTES
}

/// Decode a BC7 image (one mip level) to RGBA8 texels in row order.
/// `data` must hold [`level_bytes`] bytes.
pub fn decode(data: &[u8], width: u32, height: u32) -> Vec<u8> {
    assert_eq!(data.len(), level_bytes(width, height), "BC7 level size");
    let (w, h) = (width as usize, height as usize);
    let bw = w.div_ceil(4);
    let mut out = vec![0u8; w * h * 4];
    for (b, block) in data.as_chunks::<16>().0.iter().enumerate() {
        let (bx, by) = (b % bw, b / bw);
        let texels = decode_block(block);
        for (i, texel) in texels.iter().enumerate() {
            let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
            if x < w && y < h {
                let o = (y * w + x) * 4;
                out[o..o + 4].copy_from_slice(texel);
            }
        }
    }
    out
}

/// Encode RGBA8 texels (row order, `width * height * 4` bytes) to one BC7
/// mip level of [`level_bytes`] bytes. Edge blocks replicate the last row
/// and column. Blocks encode in parallel across the available cores.
pub fn encode(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    assert_eq!(
        rgba.len(),
        width as usize * height as usize * 4,
        "BC7 encode: RGBA8 size"
    );
    let (w, h) = (width as usize, height as usize);
    let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
    let blocks = bw * bh;
    let mut out = vec![0u8; blocks * BLOCK_BYTES];
    if out.is_empty() {
        return out;
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(blocks);
    if threads <= 1 {
        encode_blocks(rgba, w, h, bw, 0, &mut out);
        return out;
    }
    // Split by block count, not rows: a wide, short image still uses every
    // core, and every chunk has the same amount of work.
    let blocks_per = blocks.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_index, chunk) in out.chunks_mut(blocks_per * BLOCK_BYTES).enumerate() {
            scope.spawn(move || {
                encode_blocks(rgba, w, h, bw, chunk_index * blocks_per, chunk);
            });
        }
    });
    out
}

/// Encode consecutive blocks starting at block `first` into `out`.
fn encode_blocks(rgba: &[u8], w: usize, h: usize, bw: usize, first: usize, out: &mut [u8]) {
    for (offset, block) in out.as_chunks_mut::<BLOCK_BYTES>().0.iter_mut().enumerate() {
        let b = first + offset;
        let (bx, by) = (b % bw, b / bw);
        let mut px = [[0u8; 4]; 16];
        for (i, texel) in px.iter_mut().enumerate() {
            let x = (bx * 4 + i % 4).min(w - 1);
            let y = (by * 4 + i / 4).min(h - 1);
            let o = (y * w + x) * 4;
            texel.copy_from_slice(&rgba[o..o + 4]);
        }
        *block = encode_block(&px);
    }
}

/// Encode one block of 16 RGBA8 texels (row order).
pub fn encode_block(px: &[[u8; 4]; 16]) -> [u8; 16] {
    let pixels: [[f32; 4]; 16] = px.map(|p| p.map(f32::from));
    let opaque = px.iter().all(|p| p[3] == 255);
    let mut best = encode_mode6(&pixels);
    // An exact mode-6 fit cannot be beaten: skip the expensive search on flat
    // and smooth blocks. The decoded result is unchanged.
    if best.0 == 0.0 {
        return best.1;
    }
    if opaque {
        let candidate = encode_mode1(&pixels);
        if candidate.0 < best.0 {
            best = candidate;
        }
    } else {
        let candidate = encode_separate(&pixels);
        if candidate.0 < best.0 {
            best = candidate;
        }
    }
    best.1
}

/// How one subset's endpoints are quantised.
#[derive(Clone, Copy)]
struct Quant {
    color_bits: u32,
    /// 0: alpha is not stored (always 255).
    alpha_bits: u32,
    pbits: PBits,
    index_bits: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum PBits {
    None,
    PerEndpoint,
    Shared,
}

/// A fitted subset: stored endpoint values, p-bits, expanded endpoints,
/// per-texel indices (for the subset's texels, in texel order) and error.
#[derive(Clone, Copy)]
struct Fit {
    stored: [[u32; 4]; 2],
    pbits: [u32; 2],
    indices: [u32; 16],
    error: f32,
}

/// Quantise one component `v` (0..255) to `bits` (plus p-bit `p` when
/// `with_p`), returning (stored value, expanded 8-bit value).
fn quantize(v: f32, bits: u32, p: Option<u32>) -> (u32, u32) {
    let total = bits + u32::from(p.is_some());
    let max = (1u32 << total) - 1;
    let x = (v / 255.0 * max as f32).round() as i64;
    let mut best = (0u32, 0u32);
    let mut best_err = f32::MAX;
    for candidate in [x - 2, x - 1, x, x + 1, x + 2] {
        if candidate < 0 || candidate > i64::from(max) {
            continue;
        }
        let c = candidate as u32;
        if let Some(p) = p
            && c & 1 != p
        {
            continue;
        }
        let e = expand(c, total);
        let err = (e as f32 - v).abs();
        if err < best_err {
            best_err = err;
            best = (if p.is_some() { c >> 1 } else { c }, e);
        }
    }
    best
}

/// Expanded 8-bit endpoints for a pair of float endpoints under `q` with
/// p-bits `pb`, plus their stored values.
fn quantize_pair(ends: &[[f32; 4]; 2], q: Quant, pb: [u32; 2]) -> ([[u32; 4]; 2], [[u32; 4]; 2]) {
    let mut stored = [[0u32; 4]; 2];
    let mut expanded = [[0u32; 4]; 2];
    for e in 0..2 {
        let p = match q.pbits {
            PBits::None => None,
            PBits::PerEndpoint => Some(pb[e]),
            PBits::Shared => Some(pb[0]),
        };
        for c in 0..3 {
            let (s, x) = quantize(ends[e][c], q.color_bits, p);
            stored[e][c] = s;
            expanded[e][c] = x;
        }
        if q.alpha_bits > 0 {
            let (s, x) = quantize(ends[e][3], q.alpha_bits, p);
            stored[e][3] = s;
            expanded[e][3] = x;
        } else {
            expanded[e][3] = 255;
        }
    }
    (stored, expanded)
}

/// Best index per texel for expanded endpoints, and the total error.
fn assign<const N: usize>(
    pixels: &[[f32; 4]; 16],
    members: &[usize],
    expanded: &[[u32; 4]; 2],
    index_bits: u32,
) -> ([u32; 16], f32) {
    let w = weights(index_bits);
    let mut palette = [[0f32; N]; 16];
    for (k, entry) in palette.iter_mut().enumerate().take(w.len()) {
        for (c, value) in entry.iter_mut().enumerate() {
            *value = interpolate(expanded[0][c], expanded[1][c], w[k]) as f32;
        }
    }
    let mut indices = [0u32; 16];
    let mut total = 0.0;
    for &i in members {
        let p = &pixels[i];
        let mut best = (0u32, f32::MAX);
        for (k, entry) in palette.iter().enumerate().take(w.len()) {
            let mut err = 0.0;
            for c in 0..N {
                let diff = entry[c] - p[c];
                err += diff * diff;
            }
            if err < best.1 {
                best = (k as u32, err);
            }
        }
        indices[i] = best.0;
        total += best.1;
    }
    (indices, total)
}

/// Principal-axis endpoints of the texels in `members` over the first `N`
/// channels. `N` is a const generic so the compiler unrolls every channel
/// loop for RGB, RGBA and scalar fits.
fn initial_endpoints<const N: usize>(pixels: &[[f32; 4]; 16], members: &[usize]) -> [[f32; 4]; 2] {
    let n = members.len().max(1) as f32;
    let mut mean = [0f32; N];
    let mut lo = [f32::MAX; N];
    let mut hi = [f32::MIN; N];
    for &i in members {
        for c in 0..N {
            let v = pixels[i][c];
            mean[c] += v;
            lo[c] = lo[c].min(v);
            hi[c] = hi[c].max(v);
        }
    }
    for m in &mut mean {
        *m /= n;
    }
    let mut cov = [[0f32; N]; N];
    for &i in members {
        let d: [f32; N] = std::array::from_fn(|c| pixels[i][c] - mean[c]);
        for a in 0..N {
            for b in 0..N {
                cov[a][b] += d[a] * d[b];
            }
        }
    }
    // Power iteration for the principal axis, seeded with the extent.
    let mut axis = [0f32; N];
    for c in 0..N {
        axis[c] = hi[c] - lo[c] + 1e-3;
    }
    for _ in 0..8 {
        let mut next = [0f32; N];
        for a in 0..N {
            for b in 0..N {
                next[a] += cov[a][b] * axis[b];
            }
        }
        let len = next.iter().map(|v| v * v).sum::<f32>().sqrt();
        if len < 1e-6 {
            break;
        }
        axis = next.map(|v| v / len);
    }
    let (mut tmin, mut tmax) = (f32::MAX, f32::MIN);
    for &i in members {
        let mut t = 0.0;
        for c in 0..N {
            t += (pixels[i][c] - mean[c]) * axis[c];
        }
        tmin = tmin.min(t);
        tmax = tmax.max(t);
    }
    if tmin > tmax {
        (tmin, tmax) = (0.0, 0.0);
    }
    let mut ends = [[0f32; 4]; 2];
    for c in 0..N {
        ends[0][c] = (mean[c] + axis[c] * tmin).clamp(0.0, 255.0);
        ends[1][c] = (mean[c] + axis[c] * tmax).clamp(0.0, 255.0);
    }
    ends
}

/// Least-squares endpoints for fixed indices of the first `N` channels.
fn refit<const N: usize>(
    pixels: &[[f32; 4]; 16],
    members: &[usize],
    indices: &[u32; 16],
    index_bits: u32,
    previous: &[[f32; 4]; 2],
) -> [[f32; 4]; 2] {
    let w = weights(index_bits);
    let (mut a, mut b, mut c) = (0f32, 0f32, 0f32);
    let mut x0 = [0f32; N];
    let mut x1 = [0f32; N];
    for &i in members {
        let t = w[indices[i] as usize] as f32 / 64.0;
        let s = 1.0 - t;
        a += s * s;
        b += s * t;
        c += t * t;
        for ch in 0..N {
            x0[ch] += s * pixels[i][ch];
            x1[ch] += t * pixels[i][ch];
        }
    }
    let det = a * c - b * b;
    if det.abs() < 1e-6 {
        return *previous;
    }
    let mut ends = *previous;
    for ch in 0..N {
        ends[0][ch] = ((c * x0[ch] - b * x1[ch]) / det).clamp(0.0, 255.0);
        ends[1][ch] = ((a * x1[ch] - b * x0[ch]) / det).clamp(0.0, 255.0);
    }
    ends
}

/// Fit one subset: principal axis, then three rounds of index assignment and
/// least-squares refit, trying every p-bit combination at each round.
fn fit_subset<const N: usize>(pixels: &[[f32; 4]; 16], members: &[usize], q: Quant) -> Fit {
    let combos: &[[u32; 2]] = match q.pbits {
        PBits::None => &[[0, 0]],
        PBits::Shared => &[[0, 0], [1, 1]],
        PBits::PerEndpoint => &[[0, 0], [0, 1], [1, 0], [1, 1]],
    };
    let mut ends = initial_endpoints::<N>(pixels, members);
    let mut best = Fit {
        stored: [[0; 4]; 2],
        pbits: [0; 2],
        indices: [0; 16],
        error: f32::MAX,
    };
    for _ in 0..3 {
        let mut round_best: Option<Fit> = None;
        for &pb in combos {
            let (stored, expanded) = quantize_pair(&ends, q, pb);
            let (indices, error) = assign::<N>(pixels, members, &expanded, q.index_bits);
            if round_best.is_none_or(|f| error < f.error) {
                round_best = Some(Fit {
                    stored,
                    pbits: pb,
                    indices,
                    error,
                });
            }
            if error == 0.0 {
                break;
            }
        }
        let round = round_best.expect("one p-bit combination");
        if round.error < best.error {
            best = round;
        }
        if best.error == 0.0 {
            break;
        }
        ends = refit::<N>(pixels, members, &round.indices, q.index_bits, &ends);
    }
    best
}

/// Swap a subset's endpoints and invert its indices when its anchor texel's
/// index has the high bit set (the anchor's high bit is implicit zero).
fn fix_anchor(fit: &mut Fit, members: &[usize], anchor: usize, index_bits: u32) {
    let half = 1u32 << (index_bits - 1);
    if fit.indices[anchor] < half {
        return;
    }
    fit.stored.swap(0, 1);
    fit.pbits.swap(0, 1);
    let max = (1u32 << index_bits) - 1;
    for &i in members {
        fit.indices[i] = max - fit.indices[i];
    }
}

const ALL: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

fn encode_mode6(pixels: &[[f32; 4]; 16]) -> (f32, [u8; 16]) {
    let q = Quant {
        color_bits: 7,
        alpha_bits: 7,
        pbits: PBits::PerEndpoint,
        index_bits: 4,
    };
    let mut fit = fit_subset::<4>(pixels, &ALL, q);
    fix_anchor(&mut fit, &ALL, 0, 4);
    let mut w = BitWriter::default();
    w.write(1 << 6, 7);
    for c in 0..4 {
        w.write(fit.stored[0][c], 7);
        w.write(fit.stored[1][c], 7);
    }
    w.write(fit.pbits[0], 1);
    w.write(fit.pbits[1], 1);
    for (i, &index) in fit.indices.iter().enumerate() {
        w.write(index, if i == 0 { 3 } else { 4 });
    }
    (fit.error, w.finish())
}

/// Cheap two-subset error estimate for one partition: the variance left
/// off each subset's principal axis.
fn partition_estimate(pixels: &[[f32; 4]; 16], partition: usize) -> f32 {
    let mut total = 0.0;
    for s in 0..2 {
        let mut n = 0.0f32;
        let mut sum = [0f32; 3];
        let mut sq = [[0f32; 3]; 3];
        for (i, p) in pixels.iter().enumerate() {
            if PARTITION2[partition][i] as usize != s {
                continue;
            }
            n += 1.0;
            for a in 0..3 {
                sum[a] += p[a];
                for b in 0..3 {
                    sq[a][b] += p[a] * p[b];
                }
            }
        }
        if n == 0.0 {
            continue;
        }
        let mut cov = [[0f32; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                cov[a][b] = sq[a][b] - sum[a] * sum[b] / n;
            }
        }
        let trace = cov[0][0] + cov[1][1] + cov[2][2];
        let mut axis = [1.0f32, 1.0, 1.0];
        let mut lambda = 0.0;
        for _ in 0..6 {
            let next: [f32; 3] = std::array::from_fn(|a| (0..3).map(|b| cov[a][b] * axis[b]).sum());
            let len = next.iter().map(|v| v * v).sum::<f32>().sqrt();
            if len < 1e-6 {
                break;
            }
            lambda = len;
            axis = next.map(|v| v / len);
        }
        total += (trace - lambda).max(0.0);
    }
    total
}

fn encode_mode1(pixels: &[[f32; 4]; 16]) -> (f32, [u8; 16]) {
    let q = Quant {
        color_bits: 6,
        alpha_bits: 0,
        pbits: PBits::Shared,
        index_bits: 3,
    };
    // Rank the 64 partitions by estimate and fully encode the best few.
    let mut ranked: [(f32, usize); 64] =
        std::array::from_fn(|p| (partition_estimate(pixels, p), p));
    ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut best: Option<(f32, usize, [Fit; 2])> = None;
    for &(_, partition) in ranked.iter().take(4) {
        // Fixed stack storage: no heap allocation per partition (the old
        // Vec pairs were the encoder's largest allocation hotspot).
        let mut members = [[0usize; 16]; 2];
        let mut lens = [0usize; 2];
        for (i, &s) in PARTITION2[partition].iter().enumerate() {
            let s = s as usize;
            members[s][lens[s]] = i;
            lens[s] += 1;
        }
        let slices = [&members[0][..lens[0]], &members[1][..lens[1]]];
        let mut fits = [
            fit_subset::<3>(pixels, slices[0], q),
            fit_subset::<3>(pixels, slices[1], q),
        ];
        let error = fits[0].error + fits[1].error;
        if best.as_ref().is_none_or(|b| error < b.0) {
            let anchor = anchors(2, partition);
            fix_anchor(&mut fits[0], slices[0], anchor[0], 3);
            fix_anchor(&mut fits[1], slices[1], anchor[1], 3);
            best = Some((error, partition, fits));
        }
    }
    let (error, partition, fits) = best.expect("a partition");
    let anchor = anchors(2, partition);
    let mut w = BitWriter::default();
    w.write(1 << 1, 2);
    w.write(partition as u32, 6);
    for c in 0..3 {
        for fit in &fits {
            w.write(fit.stored[0][c], 6);
            w.write(fit.stored[1][c], 6);
        }
    }
    w.write(fits[0].pbits[0], 1);
    w.write(fits[1].pbits[0], 1);
    for i in 0..16 {
        let s = PARTITION2[partition][i] as usize;
        let bits = if i == anchor[s] { 2 } else { 3 };
        w.write(fits[s].indices[i], bits);
    }
    (error, w.finish())
}

/// Modes 4 and 5: colour and alpha with separate indices. Every channel
/// rotation (which channel takes the scalar slot) is tried, and for mode 4
/// both index-precision assignments.
fn encode_separate(pixels: &[[f32; 4]; 16]) -> (f32, [u8; 16]) {
    let mut best: Option<(f32, [u8; 16])> = None;
    for mode in [4usize, 5] {
        for rotation in 0u32..4 {
            for index_sel in 0..if mode == 4 { 2u32 } else { 1 } {
                let candidate = encode_separate_one(pixels, mode, rotation, index_sel);
                if best.is_none_or(|b| candidate.0 < b.0) {
                    best = Some(candidate);
                }
            }
        }
    }
    best.expect("a separate-alpha candidate")
}

fn encode_separate_one(
    pixels: &[[f32; 4]; 16],
    mode: usize,
    rotation: u32,
    index_sel: u32,
) -> (f32, [u8; 16]) {
    let m = MODES[mode];
    // Rotation swaps a colour channel with alpha before the fit; the decoder
    // swaps it back after interpolation.
    let rotated: [[f32; 4]; 16] = pixels.map(|p| {
        let mut p = p;
        match rotation {
            1 => p.swap(0, 3),
            2 => p.swap(1, 3),
            3 => p.swap(2, 3),
            _ => {}
        }
        p
    });
    let (color_bits_idx, alpha_bits_idx) = if index_sel == 0 {
        (m.index_bits, m.index2_bits)
    } else {
        (m.index2_bits, m.index_bits)
    };
    let color_q = Quant {
        color_bits: m.color_bits,
        alpha_bits: 0,
        pbits: PBits::None,
        index_bits: color_bits_idx,
    };
    let mut color = fit_subset::<3>(&rotated, &ALL, color_q);
    fix_anchor(&mut color, &ALL, 0, color_bits_idx);
    // The scalar channel is fitted through the same machinery by moving it
    // into channel 0 of a scratch block.
    let scalar: [[f32; 4]; 16] = rotated.map(|p| [p[3], 0.0, 0.0, 255.0]);
    let alpha_q = Quant {
        color_bits: m.alpha_bits,
        alpha_bits: 0,
        pbits: PBits::None,
        index_bits: alpha_bits_idx,
    };
    let mut alpha = fit_subset::<1>(&scalar, &ALL, alpha_q);
    fix_anchor(&mut alpha, &ALL, 0, alpha_bits_idx);
    // The first index set is the 2-bit one (index_bits), the second the
    // index2_bits one; index_sel decides which of them colour uses.
    let (first, second) = if index_sel == 0 {
        (&color, &alpha)
    } else {
        (&alpha, &color)
    };
    let mut w = BitWriter::default();
    w.write(1 << mode, mode as u32 + 1);
    w.write(rotation, 2);
    if mode == 4 {
        w.write(index_sel, 1);
    }
    for c in 0..3 {
        w.write(color.stored[0][c], m.color_bits);
        w.write(color.stored[1][c], m.color_bits);
    }
    w.write(alpha.stored[0][0], m.alpha_bits);
    w.write(alpha.stored[1][0], m.alpha_bits);
    for (i, &index) in first.indices.iter().enumerate() {
        w.write(index, m.index_bits - u32::from(i == 0));
    }
    for (i, &index) in second.indices.iter().enumerate() {
        w.write(index, m.index2_bits - u32::from(i == 0));
    }
    (color.error + alpha.error, w.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc7_tables_are_consistent() {
        for p in 0..64 {
            let mask = (0..16).fold(0u16, |m, i| m | (u16::from(PARTITION2[p][i]) << i));
            assert_eq!(mask, PARTITION2_MASK[p], "two-subset partition {p}");
            assert_eq!(PARTITION2[p][ANCHOR2[p] as usize], 1, "anchor 2/{p}");
            assert_eq!(PARTITION3[p][ANCHOR3_1[p] as usize], 1, "anchor 3.1/{p}");
            assert_eq!(PARTITION3[p][ANCHOR3_2[p] as usize], 2, "anchor 3.2/{p}");
            assert_eq!(PARTITION2[p][0], 0);
            assert_eq!(PARTITION3[p][0], 0);
        }
    }

    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        let mse = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
            .sum::<f64>()
            / a.len() as f64;
        if mse == 0.0 {
            return f64::INFINITY;
        }
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }

    fn test_image(w: u32, h: u32, alpha: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        let mut seed = 0x1234_5678u32;
        for y in 0..h {
            for x in 0..w {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let noise = (seed % 24) as i32 - 12;
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let edge = if (x / 7 + y / 5) % 2 == 0 { 40 } else { 0 };
                let r = (fx * 200.0) as i32 + noise + edge;
                let g = (fy * 180.0 + 30.0) as i32 + noise / 2;
                let b = ((fx + fy) * 90.0) as i32 + edge;
                let a = if alpha {
                    ((fx * 255.0) as i32 + noise).clamp(0, 255)
                } else {
                    255
                };
                out.extend_from_slice(&[
                    r.clamp(0, 255) as u8,
                    g.clamp(0, 255) as u8,
                    b.clamp(0, 255) as u8,
                    a as u8,
                ]);
            }
        }
        out
    }

    #[test]
    fn bc7_round_trip_keeps_quality() {
        for (alpha, floor) in [(false, 38.0), (true, 36.0)] {
            let (w, h) = (61, 37);
            let image = test_image(w, h, alpha);
            let encoded = encode(&image, w, h);
            assert_eq!(encoded.len(), level_bytes(w, h));
            let decoded = decode(&encoded, w, h);
            let quality = psnr(&image, &decoded);
            assert!(quality > floor, "alpha {alpha}: PSNR {quality:.2} dB");
        }
    }

    #[test]
    fn bc7_flat_blocks_are_near_exact() {
        for colour in [
            [0u8, 0, 0, 255],
            [255, 255, 255, 255],
            [12, 200, 99, 255],
            [40, 80, 120, 7],
        ] {
            let block = encode_block(&[colour; 16]);
            for texel in decode_block(&block) {
                for c in 0..4 {
                    let d = (i32::from(texel[c]) - i32::from(colour[c])).abs();
                    assert!(d <= 1, "{colour:?} decoded {texel:?}");
                }
            }
        }
    }

    #[test]
    fn bc7_reserved_mode_decodes_to_transparent_black() {
        assert_eq!(decode_block(&[0u8; 16]), [[0u8; 4]; 16]);
    }
}
