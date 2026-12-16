use super::PreparedTexture;
#[cfg(doc)]
use super::TextureManager;
use std::borrow::Cow;
use std::sync::Arc;

/// Mip levels for a full chain: floor(log2(max(w, h))) + 1.
pub fn mip_levels_for(width: u32, height: u32) -> u32 {
    let max = width.max(height).max(1);
    32 - max.leading_zeros()
}

/// CPU-side image with its dimensions: RGBA8 texels, a GPU-ready mip chain
/// ([`PreparedTexture`], from `.d3m` files), or both.
///
/// When [`Self::prepared`] is set the renderer uploads it as is (no decode,
/// no mip generation) and `pixels` may be empty to save memory; read texels
/// through [`Self::rgba8`] or [`Self::with_pixels`], which decode on demand.
#[derive(Clone, Debug)]
pub struct DecodedTexture {
    /// RGBA8 texels of level 0, row order; empty when only `prepared` is set.
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// GPU-ready mip chain, shared between every material that uses it.
    pub prepared: Option<Arc<PreparedTexture>>,
}

impl DecodedTexture {
    /// An RGBA8 image (`pixels.len() == width * height * 4`).
    pub fn from_rgba8(pixels: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            pixels,
            width,
            height,
            prepared: None,
        }
    }

    /// An image held only as a GPU-ready mip chain.
    pub fn from_prepared(prepared: Arc<PreparedTexture>) -> Self {
        Self {
            pixels: Vec::new(),
            width: prepared.width(),
            height: prepared.height(),
            prepared: Some(prepared),
        }
    }

    /// RGBA8 texels of level 0: `pixels` when present, else decoded from the
    /// prepared chain.
    pub fn rgba8(&self) -> Cow<'_, [u8]> {
        if !self.pixels.is_empty() {
            return Cow::Borrowed(&self.pixels);
        }
        match &self.prepared {
            Some(prepared) => prepared.level_rgba8(0),
            None => Cow::Borrowed(&self.pixels),
        }
    }

    /// This image with `pixels` filled in (borrowed when already present),
    /// for code that indexes texels directly.
    pub fn with_pixels(&self) -> Cow<'_, DecodedTexture> {
        if !self.pixels.is_empty() || self.prepared.is_none() {
            return Cow::Borrowed(self);
        }
        Cow::Owned(DecodedTexture {
            pixels: self.rgba8().into_owned(),
            width: self.width,
            height: self.height,
            prepared: self.prepared.clone(),
        })
    }

    /// CPU bytes this image holds (texels plus the prepared chain).
    pub fn cpu_bytes(&self) -> usize {
        self.pixels.len() + self.prepared.as_ref().map_or(0, |p| p.data().len())
    }
}

/// Decode PNG or JPEG bytes to RGBA8. Purely CPU-side; see
/// [`TextureManager::from_pixels`] for the GPU upload.
pub fn decode_rgba8(bytes: &[u8]) -> Result<DecodedTexture, String> {
    let image = image::load_from_memory(bytes).map_err(|err| format!("decode image: {err}"))?;
    let rgba = image.into_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(DecodedTexture::from_rgba8(rgba.into_raw(), width, height))
}

#[cfg(test)]
mod tests {
    use super::decode_rgba8;

    fn encode_png(image: image::DynamicImage) -> Vec<u8> {
        let mut buf = Vec::new();
        image
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .expect("encode png");
        buf
    }

    #[test]
    fn texture_decode_rgba8_expands_rgb_with_opaque_alpha() {
        let source = image::RgbImage::from_fn(3, 2, |x, y| {
            image::Rgb([10 + x as u8 * 40, 20 + y as u8 * 90, 200 - x as u8 * 7])
        });
        let bytes = encode_png(image::DynamicImage::ImageRgb8(source.clone()));

        let decoded = decode_rgba8(&bytes).expect("decode rgb png");

        assert_eq!((decoded.width, decoded.height), (3, 2));
        assert_eq!(decoded.pixels.len(), 3 * 2 * 4);
        for (i, px) in decoded.pixels.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = ((i % 3) as u32, (i / 3) as u32);
            let expected = source.get_pixel(x, y).0;
            assert_eq!(&px[..3], &expected, "rgb at ({x}, {y})");
            assert_eq!(px[3], 255, "alpha at ({x}, {y})");
        }
    }

    #[test]
    fn texture_decode_rgba8_preserves_rgba_pixels() {
        let source = image::RgbaImage::from_fn(3, 2, |x, y| {
            image::Rgba([
                5 + x as u8 * 50,
                100 + y as u8 * 30,
                220 - x as u8 * 11,
                40 + x as u8 * 60 + y as u8 * 15,
            ])
        });
        let bytes = encode_png(image::DynamicImage::ImageRgba8(source.clone()));

        let decoded = decode_rgba8(&bytes).expect("decode rgba png");

        assert_eq!((decoded.width, decoded.height), (3, 2));
        assert_eq!(decoded.pixels.len(), 3 * 2 * 4);
        assert_eq!(decoded.pixels, source.into_raw());
    }
}
