//! GPU-ready texture data: a complete mip chain in an upload format.
//!
//! A [`PreparedTexture`] is what a texture looks like once every per-load
//! cost has been paid offline: the image is decoded, its mip chain is built
//! (in linear light for colour, renormalised for normal maps) and, for
//! [`PreparedFormat::Bc7`], block-compressed. Uploading one is a single
//! buffer copy per level: no image decode, no GPU mip generation. A BC7
//! chain costs a quarter of the memory of the same chain in RGBA8, on the
//! CPU and on the GPU.
//!
//! [`DecodedTexture::prepared`](super::DecodedTexture::prepared) carries one
//! for textures loaded from `.d3m` files; [`GpuTexture::from_prepared`]
//! (super::GpuTexture::from_prepared) uploads it.

use super::{bc7, mip_levels_for};
use std::borrow::Cow;

/// Texel encoding of a [`PreparedTexture`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PreparedFormat {
    /// Four bytes per texel, RGBA order. Lossless.
    Rgba8,
    /// BC7 blocks: 16 bytes per 4x4 texels (one byte per texel). Sampled
    /// natively by the GPU; decoded on the CPU where the device lacks BC.
    Bc7,
}

impl PreparedFormat {
    /// Bytes of one level of `width` x `height` texels.
    pub fn level_bytes(self, width: u32, height: u32) -> usize {
        match self {
            PreparedFormat::Rgba8 => width as usize * height as usize * 4,
            PreparedFormat::Bc7 => bc7::level_bytes(width, height),
        }
    }
}

/// How [`PreparedTexture::from_rgba8`] builds a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrepareOptions {
    pub format: PreparedFormat,
    /// The texels are sRGB colour: mips average in linear light.
    pub srgb: bool,
    /// The texels are a tangent-space normal map: mips renormalise.
    pub normal_map: bool,
    /// Build the full mip chain (otherwise one level).
    pub mips: bool,
}

impl Default for PrepareOptions {
    fn default() -> Self {
        Self {
            format: PreparedFormat::Bc7,
            srgb: true,
            normal_map: false,
            mips: true,
        }
    }
}

/// A complete mip chain in an upload format, levels largest first and
/// stored back to back. See the module docs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedTexture {
    format: PreparedFormat,
    width: u32,
    height: u32,
    levels: u32,
    data: Vec<u8>,
}

/// Level `level`'s size for a base of `width` x `height`.
fn level_size(width: u32, height: u32, level: u32) -> (u32, u32) {
    ((width >> level).max(1), (height >> level).max(1))
}

impl PreparedTexture {
    /// Wrap an existing chain. `data` holds `levels` levels back to back,
    /// each exactly [`PreparedFormat::level_bytes`] long; `levels` is at most
    /// the full chain for the size.
    pub fn new(
        format: PreparedFormat,
        width: u32,
        height: u32,
        levels: u32,
        data: Vec<u8>,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err(format!("prepared texture: invalid size {width}x{height}"));
        }
        if levels == 0 || levels > mip_levels_for(width, height) {
            return Err(format!(
                "prepared texture: {levels} levels for {width}x{height}"
            ));
        }
        let expected: usize = (0..levels)
            .map(|l| {
                let (w, h) = level_size(width, height, l);
                format.level_bytes(w, h)
            })
            .sum();
        if data.len() != expected {
            return Err(format!(
                "prepared texture: {} bytes, expected {expected} for {levels} levels of {width}x{height} {format:?}",
                data.len()
            ));
        }
        Ok(Self {
            format,
            width,
            height,
            levels,
            data,
        })
    }

    /// Build from RGBA8 texels: the mip chain (see [`PrepareOptions`]), then
    /// the encoding.
    pub fn from_rgba8(rgba: &[u8], width: u32, height: u32, options: PrepareOptions) -> Self {
        assert_eq!(
            rgba.len(),
            width as usize * height as usize * 4,
            "prepared texture: RGBA8 size"
        );
        let levels = if options.mips {
            mip_levels_for(width, height)
        } else {
            1
        };
        let mut data = Vec::new();
        let mut current: Cow<[u8]> = Cow::Borrowed(rgba);
        for level in 0..levels {
            let (w, h) = level_size(width, height, level);
            if level > 0 {
                let (pw, ph) = level_size(width, height, level - 1);
                current = Cow::Owned(downsample(&current, pw, ph, options));
            }
            match options.format {
                PreparedFormat::Rgba8 => data.extend_from_slice(&current),
                PreparedFormat::Bc7 => data.extend_from_slice(&bc7::encode(&current, w, h)),
            }
        }
        Self {
            format: options.format,
            width,
            height,
            levels,
            data,
        }
    }

    pub fn format(&self) -> PreparedFormat {
        self.format
    }

    /// Width of level 0.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height of level 0.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Number of mip levels stored.
    pub fn level_count(&self) -> u32 {
        self.levels
    }

    /// Size of `level`.
    pub fn level_size(&self, level: u32) -> (u32, u32) {
        level_size(self.width, self.height, level)
    }

    /// Byte offset and length of `level` within [`Self::data`].
    pub fn level_range(&self, level: u32) -> std::ops::Range<usize> {
        let mut start = 0;
        for l in 0..level {
            let (w, h) = self.level_size(l);
            start += self.format.level_bytes(w, h);
        }
        let (w, h) = self.level_size(level);
        start..start + self.format.level_bytes(w, h)
    }

    /// The bytes of `level`.
    pub fn level(&self, level: u32) -> &[u8] {
        &self.data[self.level_range(level)]
    }

    /// Every level back to back.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// RGBA8 texels of `level`: borrowed for [`PreparedFormat::Rgba8`],
    /// decoded for block formats.
    pub fn level_rgba8(&self, level: u32) -> Cow<'_, [u8]> {
        let (w, h) = self.level_size(level);
        match self.format {
            PreparedFormat::Rgba8 => Cow::Borrowed(self.level(level)),
            PreparedFormat::Bc7 => Cow::Owned(bc7::decode(self.level(level), w, h)),
        }
    }

    /// The whole chain decoded to RGBA8 (the CPU fallback for devices
    /// without the block format).
    pub fn to_rgba8_chain(&self) -> PreparedTexture {
        if self.format == PreparedFormat::Rgba8 {
            return self.clone();
        }
        let mut data = Vec::new();
        for level in 0..self.levels {
            data.extend_from_slice(&self.level_rgba8(level));
        }
        PreparedTexture {
            format: PreparedFormat::Rgba8,
            width: self.width,
            height: self.height,
            levels: self.levels,
            data,
        }
    }
}

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// One 2x box-filtered mip level below `src` (`w` x `h`). Odd sizes fold the
/// last row or column into the edge texels so no source texel is dropped.
fn downsample(src: &[u8], w: u32, h: u32, options: PrepareOptions) -> Vec<u8> {
    let (dw, dh) = ((w / 2).max(1), (h / 2).max(1));
    let lut: Vec<f32> = (0..256)
        .map(|v| {
            if options.srgb {
                srgb_to_linear(v as f32 / 255.0)
            } else {
                v as f32 / 255.0
            }
        })
        .collect();
    let mut out = vec![0u8; dw as usize * dh as usize * 4];
    for y in 0..dh {
        // Source rows covering this output row (three at an odd edge).
        let y0 = (y * 2).min(h - 1);
        let y1 = if y + 1 == dh {
            h - 1
        } else {
            (y * 2 + 1).min(h - 1)
        };
        for x in 0..dw {
            let x0 = (x * 2).min(w - 1);
            let x1 = if x + 1 == dw {
                w - 1
            } else {
                (x * 2 + 1).min(w - 1)
            };
            let mut sum = [0f32; 4];
            let mut n = 0.0;
            for sy in y0..=y1 {
                for sx in x0..=x1 {
                    let i = (sy * w + sx) as usize * 4;
                    if options.normal_map {
                        for c in 0..3 {
                            sum[c] += src[i + c] as f32 / 255.0 * 2.0 - 1.0;
                        }
                    } else {
                        for c in 0..3 {
                            sum[c] += lut[src[i + c] as usize];
                        }
                    }
                    sum[3] += src[i + 3] as f32 / 255.0;
                    n += 1.0;
                }
            }
            let o = (y * dw + x) as usize * 4;
            if options.normal_map {
                let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
                let nrm = if len > 1e-6 {
                    [sum[0] / len, sum[1] / len, sum[2] / len]
                } else {
                    [0.0, 0.0, 1.0]
                };
                for c in 0..3 {
                    out[o + c] = ((nrm[c] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            } else {
                for c in 0..3 {
                    let v = sum[c] / n;
                    let v = if options.srgb { linear_to_srgb(v) } else { v };
                    out[o + c] = (v * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
            out[o + 3] = (sum[3] / n * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_texture_validates_and_slices_levels() {
        let rgba: Vec<u8> = (0..(13 * 7 * 4)).map(|i| (i * 7 % 251) as u8).collect();
        for format in [PreparedFormat::Rgba8, PreparedFormat::Bc7] {
            let prepared = PreparedTexture::from_rgba8(
                &rgba,
                13,
                7,
                PrepareOptions {
                    format,
                    ..Default::default()
                },
            );
            assert_eq!(prepared.level_count(), 4);
            assert_eq!(prepared.level_size(3), (1, 1));
            let total: usize = (0..4).map(|l| prepared.level(l).len()).sum();
            assert_eq!(total, prepared.data().len());
            let again = PreparedTexture::new(format, 13, 7, 4, prepared.data().to_vec())
                .expect("valid chain");
            assert_eq!(again, prepared);
            assert!(PreparedTexture::new(format, 13, 7, 5, prepared.data().to_vec()).is_err());
            assert_eq!(prepared.level_rgba8(1).len(), 6 * 3 * 4);
        }
        let rgba8 = PreparedTexture::from_rgba8(
            &rgba,
            13,
            7,
            PrepareOptions {
                format: PreparedFormat::Rgba8,
                ..Default::default()
            },
        );
        assert_eq!(&*rgba8.level_rgba8(0), &rgba[..], "level 0 is lossless");
    }

    #[test]
    fn prepared_mips_average_in_linear_light_and_renormalise_normals() {
        // Black and white texels average to linear 0.5, which is sRGB 188.
        let rgba = [0, 0, 0, 255, 255, 255, 255, 255];
        let srgb = PreparedTexture::from_rgba8(
            &rgba,
            2,
            1,
            PrepareOptions {
                format: PreparedFormat::Rgba8,
                ..Default::default()
            },
        );
        assert_eq!(srgb.level(1)[0], 188);
        // Two tilted normals average to straight up, renormalised.
        let normals = [204, 128, 230, 255, 51, 128, 230, 255];
        let n = PreparedTexture::from_rgba8(
            &normals,
            2,
            1,
            PrepareOptions {
                format: PreparedFormat::Rgba8,
                srgb: false,
                normal_map: true,
                mips: true,
            },
        );
        let level = n.level(1);
        assert!((i32::from(level[2]) - 255).abs() <= 1, "{level:?}");
    }
}
