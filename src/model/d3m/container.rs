//! The `.d3m` container: header, section table, manifest and section
//! payloads, with per-section CRC-32, optional DEFLATE and the lane-delta
//! filter. See the module docs of [`super`] for the byte layout.

use std::borrow::Cow;

pub(super) const MAGIC: [u8; 4] = *b"D3MF";
pub(super) const VERSION: u16 = 1;
pub(super) const HEADER_LEN: usize = 32;
pub(super) const ENTRY_LEN: usize = 32;
/// Payloads start on this boundary.
pub(super) const ALIGN: usize = 16;
pub(super) const MAX_SECTIONS: usize = 1 << 20;
pub(super) const MAX_MANIFEST: usize = 64 << 20;
/// Largest decoded section (4 GiB); manifests cap real sizes far lower.
pub(super) const MAX_SECTION: u64 = 1 << 32;

pub(super) const CODEC_NONE: u8 = 0;
pub(super) const CODEC_DEFLATE: u8 = 1;

/// One section table entry.
#[derive(Clone, Copy, Debug)]
pub(super) struct Entry {
    pub codec: u8,
    /// Lane width in bytes of the delta filter (0, 1, 2 or 4).
    pub lane: u8,
    /// Element size in bytes the filter walks (0 when unfiltered).
    pub stride: u16,
    pub crc: u32,
    pub offset: u64,
    pub stored: u64,
    pub raw: u64,
}

/// A parsed container borrowing the file bytes.
pub(super) struct Container<'a> {
    bytes: &'a [u8],
    entries: Vec<Entry>,
    pub manifest: &'a [u8],
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

impl<'a> Container<'a> {
    /// Check the header, the table and the manifest checksum. Section
    /// payloads are checked when they are read.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_LEN {
            return Err("d3m: file is too short for a header".into());
        }
        if bytes[..4] != MAGIC {
            return Err("d3m: not a .d3m file (bad magic)".into());
        }
        let version = u16_at(bytes, 4);
        if version != VERSION {
            return Err(format!("d3m: unsupported version {version}"));
        }
        let flags = u16_at(bytes, 6);
        if flags != 0 {
            return Err(format!("d3m: unsupported flags 0x{flags:04x}"));
        }
        let count = u32_at(bytes, 8) as usize;
        let manifest_offset = u32_at(bytes, 12) as usize;
        let manifest_len = u32_at(bytes, 16) as usize;
        let manifest_crc = u32_at(bytes, 20);
        let file_len = u64_at(bytes, 24);
        if file_len != bytes.len() as u64 {
            return Err(format!(
                "d3m: file is {} bytes but its header says {file_len} (truncated or padded)",
                bytes.len()
            ));
        }
        if count > MAX_SECTIONS {
            return Err(format!("d3m: too many sections ({count})"));
        }
        if manifest_len > MAX_MANIFEST {
            return Err(format!("d3m: manifest is too large ({manifest_len} bytes)"));
        }
        let table_end = HEADER_LEN + count * ENTRY_LEN;
        if manifest_offset != table_end {
            return Err("d3m: the manifest does not follow the section table".into());
        }
        let manifest_end = table_end
            .checked_add(manifest_len)
            .filter(|&end| end <= bytes.len())
            .ok_or("d3m: manifest runs past the end of the file")?;
        let manifest = &bytes[table_end..manifest_end];
        if crc32fast::hash(manifest) != manifest_crc {
            return Err("d3m: manifest checksum mismatch (corrupt file)".into());
        }
        let mut entries = Vec::with_capacity(count);
        let mut previous_end = manifest_end as u64;
        for index in 0..count {
            let at = HEADER_LEN + index * ENTRY_LEN;
            let entry = Entry {
                codec: bytes[at],
                lane: bytes[at + 1],
                stride: u16_at(bytes, at + 2),
                crc: u32_at(bytes, at + 4),
                offset: u64_at(bytes, at + 8),
                stored: u64_at(bytes, at + 16),
                raw: u64_at(bytes, at + 24),
            };
            if entry.codec > CODEC_DEFLATE {
                return Err(format!(
                    "d3m: section {index} has unknown codec {}",
                    entry.codec
                ));
            }
            if !matches!(entry.lane, 0 | 1 | 2 | 4)
                || (entry.lane == 0) != (entry.stride == 0)
                || (entry.lane != 0 && !entry.stride.is_multiple_of(u16::from(entry.lane)))
            {
                return Err(format!("d3m: section {index} has an invalid filter"));
            }
            // DEFLATE expands at most ~1032:1, so a larger claim is a lie
            // (and would allocate before inflating fails).
            if entry.raw > MAX_SECTION
                || (entry.codec == CODEC_NONE && entry.raw != entry.stored)
                || (entry.codec == CODEC_DEFLATE
                    && entry.raw > entry.stored.saturating_mul(1040).saturating_add(64))
            {
                return Err(format!("d3m: section {index} has an invalid length"));
            }
            if entry.stride != 0 && !entry.raw.is_multiple_of(u64::from(entry.stride)) {
                return Err(format!("d3m: section {index} is not whole elements"));
            }
            // Sections are stored in table order, aligned and disjoint.
            let end = entry
                .offset
                .checked_add(entry.stored)
                .filter(|&end| end <= bytes.len() as u64)
                .ok_or_else(|| format!("d3m: section {index} runs past the end of the file"))?;
            if !entry.offset.is_multiple_of(ALIGN as u64) || entry.offset < previous_end {
                return Err(format!("d3m: section {index} is misplaced"));
            }
            previous_end = end;
            entries.push(entry);
        }
        Ok(Self {
            bytes,
            entries,
            manifest,
        })
    }

    pub fn entry(&self, index: usize) -> Option<&Entry> {
        self.entries.get(index)
    }

    /// The decoded bytes of section `index`, which must decode to exactly
    /// `expected` bytes (the manifest's view; this also bounds the
    /// decompression). Borrowed from the file when stored plain.
    pub fn section(&self, index: usize, expected: usize) -> Result<Cow<'a, [u8]>, String> {
        let entry = self
            .entries
            .get(index)
            .ok_or_else(|| format!("d3m: section {index} does not exist"))?;
        if entry.raw != expected as u64 {
            return Err(format!(
                "d3m: section {index} holds {} bytes, expected {expected}",
                entry.raw
            ));
        }
        let start = entry.offset as usize;
        let stored = &self.bytes[start..start + entry.stored as usize];
        if crc32fast::hash(stored) != entry.crc {
            return Err(format!(
                "d3m: section {index} checksum mismatch (corrupt file)"
            ));
        }
        let mut data: Cow<'a, [u8]> = match entry.codec {
            CODEC_DEFLATE => {
                let mut out = vec![0u8; expected];
                let written = miniz_oxide::inflate::decompress_slice_iter_to_slice(
                    &mut out,
                    std::iter::once(stored),
                    false,
                    true,
                )
                .map_err(|status| format!("d3m: section {index} does not inflate: {status:?}"))?;
                if written != expected {
                    return Err(format!(
                        "d3m: section {index} inflates to {written} bytes, expected {expected}"
                    ));
                }
                Cow::Owned(out)
            }
            _ => Cow::Borrowed(stored),
        };
        if entry.lane != 0 {
            let mut owned = data.into_owned();
            unfilter(&mut owned, entry.lane as usize, entry.stride as usize);
            data = Cow::Owned(owned);
        }
        Ok(data)
    }
}

/// Lane-delta filter: each `lane`-byte little-endian integer lane of every
/// `stride`-byte element becomes its difference from the same lane of the
/// previous element (wrapping), then the bytes are split into `stride`
/// planes (byte k of every element together). Neighbouring vertices and keys
/// are similar, so the planes hold long runs of small values that DEFLATE
/// packs far better than the interleaved values.
pub(super) fn filter(data: &[u8], lane: usize, stride: usize) -> Vec<u8> {
    let n = data.len() / stride;
    let mut delta = data.to_vec();
    for e in (1..n).rev() {
        for j in (0..stride).step_by(lane) {
            let cur = e * stride + j;
            let prev = cur - stride;
            match lane {
                1 => delta[cur] = data[cur].wrapping_sub(data[prev]),
                2 => {
                    let v = u16::from_le_bytes([data[cur], data[cur + 1]])
                        .wrapping_sub(u16::from_le_bytes([data[prev], data[prev + 1]]));
                    delta[cur..cur + 2].copy_from_slice(&v.to_le_bytes());
                }
                _ => {
                    let a = u32::from_le_bytes(data[cur..cur + 4].try_into().expect("lane"));
                    let b = u32::from_le_bytes(data[prev..prev + 4].try_into().expect("lane"));
                    delta[cur..cur + 4].copy_from_slice(&a.wrapping_sub(b).to_le_bytes());
                }
            }
        }
    }
    let mut out = vec![0u8; data.len()];
    for e in 0..n {
        for k in 0..stride {
            out[k * n + e] = delta[e * stride + k];
        }
    }
    out
}

/// Inverse of [`filter`], in place.
pub(super) fn unfilter(data: &mut [u8], lane: usize, stride: usize) {
    let n = data.len() / stride;
    let planes = data.to_vec();
    for k in 0..stride {
        let plane = &planes[k * n..(k + 1) * n];
        for (e, &byte) in plane.iter().enumerate() {
            data[e * stride + k] = byte;
        }
    }
    for e in 1..n {
        for j in (0..stride).step_by(lane) {
            let cur = e * stride + j;
            let prev = cur - stride;
            match lane {
                1 => data[cur] = data[cur].wrapping_add(data[prev]),
                2 => {
                    let v = u16::from_le_bytes([data[cur], data[cur + 1]])
                        .wrapping_add(u16::from_le_bytes([data[prev], data[prev + 1]]));
                    data[cur..cur + 2].copy_from_slice(&v.to_le_bytes());
                }
                _ => {
                    let a = u32::from_le_bytes(data[cur..cur + 4].try_into().expect("lane"));
                    let b = u32::from_le_bytes(data[prev..prev + 4].try_into().expect("lane"));
                    data[cur..cur + 4].copy_from_slice(&a.wrapping_add(b).to_le_bytes());
                }
            }
        }
    }
}

/// A section the writer has encoded.
struct Stored {
    entry: Entry,
    bytes: Vec<u8>,
}

/// Collects sections and lays out the file. Sections are packed in
/// parallel by [`Writer::finish`].
#[derive(Default)]
pub(super) struct Writer {
    pending: Vec<(Vec<u8>, Packing)>,
}

/// How a section may be packed.
#[derive(Clone, Copy)]
pub(super) struct Packing {
    /// Delta lane width (0: no filter).
    pub lane: u8,
    /// Element size the filter walks.
    pub stride: u16,
    /// Try DEFLATE; kept only when it saves at least 5%.
    pub compress: bool,
}

impl Packing {
    #[cfg(test)]
    pub const PLAIN: Packing = Packing {
        lane: 0,
        stride: 0,
        compress: false,
    };

    pub fn filtered(lane: u8, stride: usize, compress: bool) -> Self {
        Self {
            lane,
            stride: stride as u16,
            compress,
        }
    }
}

/// Filter and DEFLATE one section when that pays.
fn pack(raw: &[u8], packing: Packing) -> Stored {
    let mut chosen: Option<(u8, u16, Vec<u8>)> = None;
    if packing.compress && raw.len() >= 64 {
        let filtered = (packing.lane != 0 && packing.stride != 0)
            .then(|| filter(raw, packing.lane as usize, packing.stride as usize));
        let source = filtered.as_deref().unwrap_or(raw);
        let packed = miniz_oxide::deflate::compress_to_vec(source, 8);
        if (packed.len() as f64) <= raw.len() as f64 * 0.95 {
            let (lane, stride) = if filtered.is_some() {
                (packing.lane, packing.stride)
            } else {
                (0, 0)
            };
            chosen = Some((lane, stride, packed));
        }
    }
    let (codec, lane, stride, bytes) = match chosen {
        Some((lane, stride, packed)) => (CODEC_DEFLATE, lane, stride, packed),
        None => (CODEC_NONE, 0, 0, raw.to_vec()),
    };
    Stored {
        entry: Entry {
            codec,
            lane,
            stride,
            crc: crc32fast::hash(&bytes),
            offset: 0,
            stored: bytes.len() as u64,
            raw: raw.len() as u64,
        },
        bytes,
    }
}

impl Writer {
    /// Add a section; returns its index.
    pub fn add(&mut self, raw: Vec<u8>, packing: Packing) -> u32 {
        self.pending.push((raw, packing));
        (self.pending.len() - 1) as u32
    }

    /// Sections added so far.
    pub fn len(&self) -> u32 {
        self.pending.len() as u32
    }

    /// Pack every section, then lay out header, table, manifest and
    /// payloads.
    pub fn finish(self, manifest: &[u8]) -> Vec<u8> {
        // Largest first so one big texture does not finish last alone.
        let mut order: Vec<usize> = (0..self.pending.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.pending[i].0.len()));
        let packed = super::par_map(&order, |&i| {
            let (raw, packing) = &self.pending[i];
            Ok(pack(raw, *packing))
        })
        .expect("packing cannot fail");
        let mut sections: Vec<Option<Stored>> = (0..order.len()).map(|_| None).collect();
        for (i, stored) in order.into_iter().zip(packed) {
            sections[i] = Some(stored);
        }
        let mut sections: Vec<Stored> = sections.into_iter().map(|s| s.expect("packed")).collect();

        let count = sections.len();
        let table_end = HEADER_LEN + count * ENTRY_LEN;
        let mut cursor = (table_end + manifest.len()).next_multiple_of(ALIGN);
        for section in &mut sections {
            section.entry.offset = cursor as u64;
            cursor = (cursor + section.bytes.len()).next_multiple_of(ALIGN);
        }
        let total = sections.last().map_or(table_end + manifest.len(), |s| {
            s.entry.offset as usize + s.bytes.len()
        });
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(count as u32).to_le_bytes());
        out.extend_from_slice(&(table_end as u32).to_le_bytes());
        out.extend_from_slice(&(manifest.len() as u32).to_le_bytes());
        out.extend_from_slice(&crc32fast::hash(manifest).to_le_bytes());
        out.extend_from_slice(&(total as u64).to_le_bytes());
        for section in &sections {
            let e = section.entry;
            out.push(e.codec);
            out.push(e.lane);
            out.extend_from_slice(&e.stride.to_le_bytes());
            out.extend_from_slice(&e.crc.to_le_bytes());
            out.extend_from_slice(&e.offset.to_le_bytes());
            out.extend_from_slice(&e.stored.to_le_bytes());
            out.extend_from_slice(&e.raw.to_le_bytes());
        }
        out.extend_from_slice(manifest);
        for section in &sections {
            out.resize(section.entry.offset as usize, 0);
            out.extend_from_slice(&section.bytes);
        }
        debug_assert_eq!(out.len(), total);
        out
    }
}
