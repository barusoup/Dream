//! The `.d3m` container: header, section table, manifest and section
//! payloads, with per-section CRC-32, optional Zstandard compression and the
//! lane-delta filter. See the module docs of [`super`] for the byte layout.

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
pub(super) const CODEC_ZSTD: u8 = 2;

/// Zstandard level the writer uses. Level 12 captures nearly all of level
/// 19's ratio on block-compressed textures while compressing several times
/// faster, so packing stays hidden behind encoding.
const ZSTD_LEVEL: i32 = 12;
/// Largest Zstandard window the reader accepts (64 MiB).
const ZSTD_MAX_WINDOW_LOG: u32 = 26;
/// Stack buffers serve every real filter element (the largest is a 64-byte
/// matrix or cubic key); larger hostile strides use a heap fallback.
const STACK_STRIDE: usize = 64;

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
            if !matches!(entry.codec, CODEC_NONE | CODEC_ZSTD) {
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
            // A Zstandard RLE block expands at most ~32768:1, so a larger
            // claim is a lie (and would allocate before decoding fails). The
            // bound also sizes the output buffer before bulk decoding.
            if entry.raw > MAX_SECTION
                || (entry.codec == CODEC_NONE && entry.raw != entry.stored)
                || (entry.codec == CODEC_ZSTD
                    && entry.raw > entry.stored.saturating_mul(40_000).saturating_add(256))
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

    /// Decode section `index`'s stored bytes (checksum, decompression) while
    /// leaving an optional lane filter lazy. The result must decode to
    /// exactly `expected` bytes.
    pub(super) fn decode(&self, index: usize, expected: usize) -> Result<Section<'a>, String> {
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
        let start = usize::try_from(entry.offset)
            .map_err(|_| format!("d3m: section {index} offset is out of range"))?;
        let stored_len = usize::try_from(entry.stored)
            .map_err(|_| format!("d3m: section {index} length is out of range"))?;
        let end = start
            .checked_add(stored_len)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| format!("d3m: section {index} runs past the end of the file"))?;
        let stored = &self.bytes[start..end];
        if crc32fast::hash(stored) != entry.crc {
            return Err(format!(
                "d3m: section {index} checksum mismatch (corrupt file)"
            ));
        }
        let data: Cow<'a, [u8]> = match entry.codec {
            CODEC_ZSTD => Cow::Owned(decode_zstd(stored, expected, index)?),
            _ => Cow::Borrowed(stored),
        };
        Ok(Section {
            data,
            lane: entry.lane as usize,
            stride: entry.stride as usize,
        })
    }

    /// The fully decoded bytes of section `index`. Used by format tests.
    #[cfg(test)]
    pub fn section(&self, index: usize, expected: usize) -> Result<Vec<u8>, String> {
        let section = self.decode(index, expected)?;
        let mut out = Vec::with_capacity(expected);
        section.for_each_chunk(1, |bytes| out.extend_from_slice(bytes));
        Ok(out)
    }
}

/// Decode a Zstandard section into exactly `expected` bytes. The manifest
/// and parse-time ratio bound cap the allocation, and the window limit stops
/// a tiny frame from requesting a huge decode table.
fn decode_zstd(stored: &[u8], expected: usize, index: usize) -> Result<Vec<u8>, String> {
    if expected > stored.len().saturating_mul(40_000).saturating_add(256) {
        return Err(format!("d3m: section {index} has an invalid length"));
    }
    let mut decoder = zstd::bulk::Decompressor::new()
        .map_err(|error| format!("d3m: section {index} zstd init: {error}"))?;
    decoder
        .window_log_max(ZSTD_MAX_WINDOW_LOG)
        .map_err(|error| format!("d3m: section {index} zstd window: {error}"))?;
    // The parse-time ratio bound caps this allocation, and the exact output
    // slice lets the decoder write straight into it without streaming copies.
    let mut out = vec![0u8; expected];
    let written = decoder
        .decompress_to_buffer(stored, &mut out)
        .map_err(|error| format!("d3m: section {index} does not decompress: {error}"))?;
    if written != expected {
        return Err(format!(
            "d3m: section {index} decompresses to {written} bytes, expected {expected}"
        ));
    }
    Ok(out)
}

/// A decoded section whose lane filter, if any, is applied lazily while
/// callers consume elements. This avoids materialising a second full-size
/// copy of every filtered mesh, skin and animation section.
pub(super) struct Section<'a> {
    data: Cow<'a, [u8]>,
    lane: usize,
    stride: usize,
}

impl<'a> Section<'a> {
    /// Stored bytes without filter decoding. Valid only for unfiltered
    /// sections; texture readers reject filtered texture sections first.
    pub fn into_data(self) -> Cow<'a, [u8]> {
        debug_assert_eq!(self.lane, 0);
        self.data
    }

    /// Visit every `chunk`-byte chunk of the unfiltered section in order.
    /// Filtered elements decode into one element buffer and flow through a
    /// chunk accumulator, so no section-sized temporary is ever allocated;
    /// even a hostile stride that differs from the chunk size stays bounded.
    /// `chunk` must divide the section length and be non-zero.
    pub fn for_each_chunk(&self, chunk: usize, mut f: impl FnMut(&[u8])) {
        debug_assert!(chunk > 0 && self.data.len().is_multiple_of(chunk));
        if self.lane == 0 {
            for bytes in self.data.chunks_exact(chunk) {
                f(bytes);
            }
            return;
        }
        if self.stride == chunk {
            for_each_filtered_element(&self.data, self.lane, self.stride, f);
            return;
        }
        let mut pending = Vec::with_capacity(chunk);
        for_each_filtered_element(&self.data, self.lane, self.stride, |elem| {
            let mut rest = elem;
            while !rest.is_empty() {
                let take = (chunk - pending.len()).min(rest.len());
                pending.extend_from_slice(&rest[..take]);
                rest = &rest[take..];
                if pending.len() == chunk {
                    f(&pending);
                    pending.clear();
                }
            }
        });
        debug_assert!(pending.is_empty());
    }
}

/// Call `f` with each unfiltered element of a filtered section, keeping only
/// one element and the running per-lane prefix sums in memory.
fn for_each_filtered_element(planes: &[u8], lane: usize, stride: usize, mut f: impl FnMut(&[u8])) {
    let n = planes.len() / stride;
    let lanes = stride / lane;
    if stride <= STACK_STRIDE {
        let mut acc = [0u32; STACK_STRIDE];
        let mut elem = [0u8; STACK_STRIDE];
        decode_filtered_elements(
            planes,
            lane,
            stride,
            n,
            &mut acc[..lanes],
            &mut elem[..stride],
            &mut f,
        );
    } else {
        let mut acc = vec![0u32; lanes];
        let mut elem = vec![0u8; stride];
        decode_filtered_elements(planes, lane, stride, n, &mut acc, &mut elem, &mut f);
    }
}

/// Shared decoder for one filtered element at a time.
fn decode_filtered_elements(
    planes: &[u8],
    lane: usize,
    stride: usize,
    n: usize,
    acc: &mut [u32],
    elem: &mut [u8],
    f: &mut impl FnMut(&[u8]),
) {
    for e in 0..n {
        for j in (0..stride).step_by(lane) {
            let g = j / lane;
            match lane {
                1 => {
                    let v = (acc[g] as u8).wrapping_add(planes[j * n + e]);
                    acc[g] = u32::from(v);
                    elem[j] = v;
                }
                2 => {
                    let d = u16::from_le_bytes([planes[j * n + e], planes[(j + 1) * n + e]]);
                    let v = (acc[g] as u16).wrapping_add(d);
                    acc[g] = u32::from(v);
                    elem[j..j + 2].copy_from_slice(&v.to_le_bytes());
                }
                _ => {
                    let d = u32::from_le_bytes([
                        planes[j * n + e],
                        planes[(j + 1) * n + e],
                        planes[(j + 2) * n + e],
                        planes[(j + 3) * n + e],
                    ]);
                    let v = acc[g].wrapping_add(d);
                    acc[g] = v;
                    elem[j..j + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        f(elem);
    }
}

/// Lane-delta filter: each `lane`-byte little-endian integer lane of every
/// `stride`-byte element becomes its difference from the same lane of the
/// previous element (wrapping), then the bytes are split into `stride`
/// planes (byte k of every element together). Neighbouring vertices and keys
/// are similar, so the planes hold long runs of small values that the
/// compressor packs far better than the interleaved values.
pub(super) fn filter(data: &[u8], lane: usize, stride: usize) -> Vec<u8> {
    debug_assert!(lane != 0 && stride.is_multiple_of(lane));
    let n = data.len() / stride;
    let mut out = vec![0u8; data.len()];
    for e in (0..n).rev() {
        for j in (0..stride).step_by(lane) {
            let cur = e * stride + j;
            let prev = cur.wrapping_sub(stride);
            match lane {
                1 => {
                    let prev_byte = if e == 0 { 0 } else { data[prev] };
                    out[j * n + e] = data[cur].wrapping_sub(prev_byte);
                }
                2 => {
                    let a = u16::from_le_bytes([data[cur], data[cur + 1]]);
                    let b = if e == 0 {
                        0
                    } else {
                        u16::from_le_bytes([data[prev], data[prev + 1]])
                    };
                    let d = a.wrapping_sub(b).to_le_bytes();
                    out[j * n + e] = d[0];
                    out[(j + 1) * n + e] = d[1];
                }
                _ => {
                    let a = u32::from_le_bytes(data[cur..cur + 4].try_into().expect("lane"));
                    let b = if e == 0 {
                        0
                    } else {
                        u32::from_le_bytes(data[prev..prev + 4].try_into().expect("lane"))
                    };
                    let d = a.wrapping_sub(b).to_le_bytes();
                    out[j * n + e] = d[0];
                    out[(j + 1) * n + e] = d[1];
                    out[(j + 2) * n + e] = d[2];
                    out[(j + 3) * n + e] = d[3];
                }
            }
        }
    }
    out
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
    /// Compress when it saves at least 5%.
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

/// Filter and compress one section when that pays.
fn pack(raw: &[u8], packing: Packing) -> Stored {
    let mut chosen: Option<(u8, u16, Vec<u8>)> = None;
    if packing.compress && raw.len() >= 64 {
        let filtered = (packing.lane != 0 && packing.stride != 0)
            .then(|| filter(raw, packing.lane as usize, packing.stride as usize));
        let source = filtered.as_deref().unwrap_or(raw);
        if let Ok(packed) = zstd::bulk::compress(source, ZSTD_LEVEL)
            && (packed.len() as f64) <= raw.len() as f64 * 0.95
        {
            let (lane, stride) = if filtered.is_some() {
                (packing.lane, packing.stride)
            } else {
                (0, 0)
            };
            chosen = Some((lane, stride, packed));
        }
    }
    let (codec, lane, stride, bytes) = match chosen {
        Some((lane, stride, packed)) => (CODEC_ZSTD, lane, stride, packed),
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
    pub fn finish(self, manifest: &[u8]) -> Result<Vec<u8>, String> {
        let count = self.pending.len();
        if count > MAX_SECTIONS
            || manifest.len() > MAX_MANIFEST
            || manifest.len() > u32::MAX as usize
        {
            return Err("d3m: model is too large for one file".into());
        }
        // Largest first so one big texture does not finish last alone.
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.pending[i].0.len()));
        let packed = super::par_map(&order, |&i| {
            let (raw, packing) = &self.pending[i];
            Ok(pack(raw, *packing))
        })
        .expect("packing cannot fail");
        let mut sections: Vec<Option<Stored>> = (0..count).map(|_| None).collect();
        for (i, stored) in order.into_iter().zip(packed) {
            sections[i] = Some(stored);
        }
        let mut sections: Vec<Stored> = sections.into_iter().map(|s| s.expect("packed")).collect();

        let table_end = HEADER_LEN + count * ENTRY_LEN;
        if table_end > u32::MAX as usize {
            return Err("d3m: too many sections for one file".into());
        }
        let mut cursor = (table_end + manifest.len()).next_multiple_of(ALIGN);
        for section in &mut sections {
            section.entry.offset = u64::try_from(cursor)
                .map_err(|_| "d3m: model is too large for this platform".to_string())?;
            cursor = cursor
                .checked_add(section.bytes.len())
                .and_then(|end| end.checked_next_multiple_of(ALIGN))
                .ok_or("d3m: model is too large for one file")?;
        }
        let total = match sections.last() {
            Some(last) => usize::try_from(last.entry.offset)
                .ok()
                .and_then(|offset| offset.checked_add(last.bytes.len()))
                .ok_or("d3m: model is too large for one file")?,
            None => table_end + manifest.len(),
        };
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
        Ok(out)
    }
}
