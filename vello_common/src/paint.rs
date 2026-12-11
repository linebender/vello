// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Types for paints.

use crate::TextureId;
use crate::geometry::RectU16;
use crate::kurbo::Affine;
use crate::pixmap::{PixelMetadata, Pixmap};
use alloc::sync::Arc;
pub use peniko::Color;
use peniko::{
    BlendMode, Gradient,
    color::{AlphaColor, ColorSpace, DynamicColor, OpaqueColor, PremulRgba8, Srgb},
};

/// A paint that needs to be resolved via its index.
// In the future, we might add additional flags, that's why we have
// this thin wrapper around u32, so we can change the underlying
// representation without breaking the API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedPaint(u32);

impl IndexedPaint {
    /// Create a new indexed paint from an index.
    pub fn new(index: usize) -> Self {
        Self(u32::try_from(index).expect("exceeded the maximum number of paints"))
    }

    /// Return the index of the paint.
    pub fn index(&self) -> usize {
        usize::try_from(self.0).unwrap()
    }
}

/// A paint used internally by a rendering frontend to store how a draw should be painted.
/// There are only two types of paint:
///
/// 1) Simple solid colors, which are stored in premultiplied representation so that
///    the renderer doesn't have to recompute it.
/// 2) Indexed paints, which can represent any arbitrary, more complex paint that is
///    determined by the frontend. The intended way of using this is to store a vector
///    of paints and store its index inside `IndexedPaint`.
#[derive(Debug, Clone, PartialEq)]
pub enum PaintHandle {
    /// A premultiplied RGBA8 color.
    Solid(PremulColor),
    /// A paint that needs to be resolved via an index.
    Indexed(IndexedPaint),
}

impl From<AlphaColor<Srgb>> for PaintHandle {
    fn from(value: AlphaColor<Srgb>) -> Self {
        Self::Solid(PremulColor::from_alpha_color(value))
    }
}

/// Opaque image handle
#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
pub struct ImageId(u32);

impl ImageId {
    // TODO: make this private in future
    /// Create a new image id from a u32.
    pub fn new(value: u32) -> Self {
        Self(value)
    }

    /// Return the image id as a u32.
    pub fn as_u32(&self) -> u32 {
        self.0
    }
}

/// Region of an externally owned texture used by an image paint.
///
/// Whenever sampling the whole texture instead of a subregion from an atlas, you should **always**
/// prefer using [`TextureRegion::Full`] over [`TextureRegion::Rect`], as it will
/// have better performance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureRegion {
    /// The entire texture view.
    Full,
    /// A subrectangle in texel coordinates.
    Rect(RectU16),
}

/// Bitmap source used by `Image`.
#[derive(Debug, Clone)]
pub enum ImageSource {
    /// Pixmap pixels travel with the scene packet.
    Pixmap(Arc<Pixmap>),
    /// An entry in a renderer's internal glyph atlas.
    ///
    /// This is used by the glyph caching backends and should not be constructed manually.
    #[doc(hidden)]
    Atlas(ImageId),
    /// An externally owned texture supplied to the renderer at render time.
    ExternalTexture {
        /// Opaque external texture handle.
        id: TextureId,
        /// Source region to sample from.
        source_region: TextureRegion,
        /// Whether the source region may contain non-opaque pixels.
        may_have_transparency: bool,
    },
}

impl ImageSource {
    /// Create an image source backed by a texture supplied to the renderer at render time.
    ///
    /// # Panics
    ///
    /// Panics if `source_region` is an empty [`TextureRegion::Rect`].
    pub fn external_texture(
        texture_id: TextureId,
        source_region: TextureRegion,
        may_have_transparency: bool,
    ) -> Self {
        assert!(
            !matches!(source_region, TextureRegion::Rect(rect) if rect.is_empty()),
            "external texture source regions must not be empty"
        );

        Self::ExternalTexture {
            id: texture_id,
            source_region,
            may_have_transparency,
        }
    }

    /// Returns whether this image source may contain non-opaque pixels.
    pub fn may_have_transparency(&self) -> bool {
        match self {
            Self::Pixmap(p) => p.may_have_transparency(),
            Self::Atlas(_) => true,
            Self::ExternalTexture {
                may_have_transparency,
                ..
            } => *may_have_transparency,
        }
    }

    /// Convert a [`peniko::ImageData`] to an [`ImageSource`].
    ///
    /// This is a somewhat lossy conversion, as the image data data is transformed to
    /// [premultiplied RGBA8](`PremulRgba8`).
    ///
    /// # Panics
    ///
    /// This panics if `image` has a `width` or `height` greater than `u16::MAX`.
    pub fn from_peniko_image_data(image: &peniko::ImageData) -> Self {
        // TODO: how do we deal with `peniko::ImageFormat` growing? See also
        // <https://github.com/linebender/vello/pull/996#discussion_r2080510863>.
        assert!(
            image.width <= u16::MAX as u32 && image.height <= u16::MAX as u32,
            "The image is too big. Its width and height can be no larger than {} pixels.",
            u16::MAX,
        );
        let width = image.width.try_into().unwrap();
        let height = image.height.try_into().unwrap();

        // Unfortunately, we have to create a new allocation, because pixmap requires
        // a real vector.
        // TODO: Figure out a better story for this.
        let mut rgba = image.data.data().to_vec();
        match image.format {
            peniko::ImageFormat::Rgba8 => {}
            peniko::ImageFormat::Bgra8 => {
                // TODO: SIMDify
                for pixel in rgba.as_chunks_mut::<4>().0 {
                    pixel.swap(0, 2);
                }
            }
            format => unimplemented!("Unsupported image format: {format:?}"),
        }

        let pixmap = Pixmap::from_parts(
            rgba,
            width,
            height,
            PixelMetadata::new(image.alpha_type, true),
        );

        Self::Pixmap(Arc::new(pixmap))
    }
}

/// An image.
pub type Image = peniko::ImageBrush<ImageSource>;

/// Trait for resolving atlas image IDs to pixmaps at rasterization time.
///
/// This allows delaying the resolution of `ImageSource::Atlas` until the
/// image is actually needed during rasterization, so that the atlas may be
/// updated between encoding and rendering.
#[doc(hidden)]
pub trait ImageResolver: Send + Sync {
    /// Resolve an `ImageId` to its pixmap data.
    ///
    /// This method may be called repeatedly (dozens or even hundreds of times
    /// per frame) and should therefore be very fast.
    ///
    /// Returns `None` if the image ID is not found in the registry.
    fn resolve(&self, id: ImageId) -> Option<Arc<Pixmap>>;
}

/// A premultiplied color.
#[derive(Debug, Clone, PartialEq, Copy)]
pub struct PremulColor {
    premul_u8: PremulRgba8,
    premul_f32: peniko::color::PremulColor<Srgb>,
}

impl PremulColor {
    /// Create a new premultiplied color.
    pub fn from_alpha_color(color: AlphaColor<Srgb>) -> Self {
        Self::from_premul_color(color.premultiply())
    }

    /// Create a new premultiplied color from `peniko::PremulColor`.
    pub fn from_premul_color(color: peniko::color::PremulColor<Srgb>) -> Self {
        Self {
            premul_u8: color.to_rgba8(),
            premul_f32: color,
        }
    }

    /// Return the color as a premultiplied RGBA8 color.
    pub fn as_premul_rgba8(&self) -> PremulRgba8 {
        self.premul_u8
    }

    /// Return the color as a premultiplied RGBAF32 color.
    pub fn as_premul_f32(&self) -> peniko::color::PremulColor<Srgb> {
        self.premul_f32
    }

    /// Return whether the color is opaque (i.e. doesn't have transparency).
    pub fn is_opaque(&self) -> bool {
        self.premul_f32.components[3] == 1.0
    }

    /// Return whether the color is fully transparent.
    pub fn is_transparent(&self) -> bool {
        self.premul_f32.components[3] == 0.0
    }
}

/// How tint color is applied to an image.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TintMode {
    /// Alpha-mask tinting: `tint_premul * source.alpha`.
    ///
    /// The source image's alpha channel is used as a coverage mask,
    /// and the result is filled with the premultiplied tint color.
    /// This is the standard approach for glyph / monochrome image tinting.
    AlphaMask = 0,
    /// Component-wise multiply: `source * tint`.
    ///
    /// Each channel of the source pixel is multiplied by the corresponding
    /// channel of the tint color. This works well for full-color images.
    Multiply = 1,
}

impl TintMode {
    /// Return the discriminant as a `u32`.
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

/// A tint applied to image paints.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Tint {
    /// The tint color.
    pub color: Color,
    /// How the tint is applied.
    pub mode: TintMode,
}

/// An image brush with an optional tint.
#[derive(Debug, Clone)]
pub struct ImageBrush {
    /// The image to paint with.
    pub image: Image,
    /// The tint to apply to the image.
    pub tint: Option<Tint>,
}

impl From<Image> for ImageBrush {
    fn from(image: Image) -> Self {
        Self { image, tint: None }
    }
}

impl From<ImageBrush> for Brush {
    fn from(image: ImageBrush) -> Self {
        Self::Image(image)
    }
}

/// A kind of paint that can be used for filling and stroking shapes.
pub type Brush = peniko::Brush<ImageBrush, Gradient>;

/// How to paint a filled or stroked shape.
#[derive(Debug, Clone)]
pub struct Paint {
    /// The color, gradient or image to paint with.
    pub brush: Brush,
    /// The transform of the brush relative to the shape, applied before the transform of the shape.
    pub transform: Affine,
    /// The blend mode used to composite the shape.
    pub blend_mode: BlendMode,
}

impl Paint {
    /// Create a paint from a brush.
    pub fn new(brush: impl Into<Brush>) -> Self {
        Self {
            brush: brush.into(),
            transform: Affine::IDENTITY,
            blend_mode: BlendMode::default(),
        }
    }

    /// Create a solid color paint.
    pub fn new_color(color: Color) -> Self {
        Self::new(color)
    }

    /// Create a gradient paint.
    pub fn new_gradient(gradient: Gradient) -> Self {
        Self::new(gradient)
    }

    /// Create an image paint.
    pub fn new_image(image: impl Into<ImageBrush>) -> Self {
        Self::new(Brush::Image(image.into()))
    }

    /// Set the transform of the brush.
    #[must_use]
    pub fn with_transform(mut self, transform: Affine) -> Self {
        self.transform = transform;
        self
    }

    /// Set the blend mode.
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }
}

impl Default for Paint {
    fn default() -> Self {
        Self::new_color(peniko::color::palette::css::BLACK)
    }
}

impl<CS: ColorSpace> From<AlphaColor<CS>> for Paint {
    fn from(color: AlphaColor<CS>) -> Self {
        Self::new(color)
    }
}

impl<CS: ColorSpace> From<OpaqueColor<CS>> for Paint {
    fn from(color: OpaqueColor<CS>) -> Self {
        Self::new(color)
    }
}

impl From<DynamicColor> for Paint {
    fn from(color: DynamicColor) -> Self {
        Self::new(color)
    }
}

impl From<Gradient> for Paint {
    fn from(gradient: Gradient) -> Self {
        Self::new_gradient(gradient)
    }
}

impl From<Image> for Paint {
    fn from(image: Image) -> Self {
        Self::new_image(image)
    }
}

impl From<ImageBrush> for Paint {
    fn from(image: ImageBrush) -> Self {
        Self::new_image(image)
    }
}

impl From<Brush> for Paint {
    fn from(brush: Brush) -> Self {
        Self::new(brush)
    }
}

/// A borrowed [`ImageBrush`].
#[derive(Debug, Clone, Copy)]
pub struct ImageBrushRef<'a> {
    /// The image to paint with.
    pub image: &'a Image,
    /// The tint to apply to the image.
    pub tint: Option<Tint>,
}

impl<'a> From<&'a Image> for ImageBrushRef<'a> {
    fn from(image: &'a Image) -> Self {
        Self { image, tint: None }
    }
}

impl<'a> From<&'a ImageBrush> for ImageBrushRef<'a> {
    fn from(image: &'a ImageBrush) -> Self {
        Self {
            image: &image.image,
            tint: image.tint,
        }
    }
}

/// A borrowed [`Brush`].
pub type BrushRef<'a> = peniko::Brush<ImageBrushRef<'a>, &'a Gradient>;

/// A borrowed [`Paint`], so that a draw can use a gradient or image without cloning it.
#[derive(Debug, Clone, Copy)]
pub struct PaintRef<'a> {
    /// The color, gradient or image to paint with.
    pub brush: BrushRef<'a>,
    /// The transform of the brush relative to the shape, applied before the transform of the shape.
    pub transform: Affine,
    /// The blend mode used to composite the shape.
    pub blend_mode: BlendMode,
}

impl<'a> PaintRef<'a> {
    /// Create a paint from a brush.
    pub fn new(brush: BrushRef<'a>) -> Self {
        Self {
            brush,
            transform: Affine::IDENTITY,
            blend_mode: BlendMode::default(),
        }
    }

    /// Set the transform of the brush.
    #[must_use]
    pub fn with_transform(mut self, transform: Affine) -> Self {
        self.transform = transform;
        self
    }

    /// Set the blend mode.
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }
}

impl Default for PaintRef<'_> {
    fn default() -> Self {
        Self::from(peniko::color::palette::css::BLACK)
    }
}

impl<CS: ColorSpace> From<AlphaColor<CS>> for PaintRef<'_> {
    fn from(color: AlphaColor<CS>) -> Self {
        Self::new(color.into())
    }
}

impl<CS: ColorSpace> From<OpaqueColor<CS>> for PaintRef<'_> {
    fn from(color: OpaqueColor<CS>) -> Self {
        Self::new(color.into())
    }
}

impl From<DynamicColor> for PaintRef<'_> {
    fn from(color: DynamicColor) -> Self {
        Self::new(color.into())
    }
}

impl<CS: ColorSpace> From<&AlphaColor<CS>> for PaintRef<'_> {
    fn from(color: &AlphaColor<CS>) -> Self {
        Self::new(color.into())
    }
}

impl<CS: ColorSpace> From<&OpaqueColor<CS>> for PaintRef<'_> {
    fn from(color: &OpaqueColor<CS>) -> Self {
        Self::new(color.into())
    }
}

impl From<&DynamicColor> for PaintRef<'_> {
    fn from(color: &DynamicColor) -> Self {
        Self::new(color.into())
    }
}

impl<'a> From<&'a Gradient> for PaintRef<'a> {
    fn from(gradient: &'a Gradient) -> Self {
        Self::new(BrushRef::Gradient(gradient))
    }
}

impl<'a> From<&'a Image> for PaintRef<'a> {
    fn from(image: &'a Image) -> Self {
        Self::new(BrushRef::Image(image.into()))
    }
}

impl<'a> From<&'a ImageBrush> for PaintRef<'a> {
    fn from(image: &'a ImageBrush) -> Self {
        Self::new(BrushRef::Image(image.into()))
    }
}

impl<'a> From<&'a Brush> for PaintRef<'a> {
    fn from(brush: &'a Brush) -> Self {
        Self::new(match brush {
            Brush::Solid(color) => BrushRef::Solid(*color),
            Brush::Gradient(gradient) => BrushRef::Gradient(gradient),
            Brush::Image(image) => BrushRef::Image(image.into()),
        })
    }
}

impl<'a> From<&'a Paint> for PaintRef<'a> {
    fn from(paint: &'a Paint) -> Self {
        Self::from(&paint.brush)
            .with_transform(paint.transform)
            .with_blend_mode(paint.blend_mode)
    }
}

impl From<PaintRef<'_>> for Paint {
    /// Clones the gradient or image of `paint`.
    fn from(paint: PaintRef<'_>) -> Self {
        let brush = match paint.brush {
            BrushRef::Solid(color) => Brush::Solid(color),
            BrushRef::Gradient(gradient) => Brush::Gradient(gradient.clone()),
            BrushRef::Image(image) => Brush::Image(ImageBrush {
                image: image.image.clone(),
                tint: image.tint,
            }),
        };
        Self::new(brush)
            .with_transform(paint.transform)
            .with_blend_mode(paint.blend_mode)
    }
}

#[cfg(test)]
mod tests {
    use super::ImageSource;
    use alloc::sync::Arc;

    fn image_data(pixels: &[u8], alpha_type: peniko::ImageAlphaType) -> peniko::ImageData {
        peniko::ImageData {
            data: peniko::Blob::new(Arc::new(pixels.to_vec())),
            format: peniko::ImageFormat::Rgba8,
            alpha_type,
            width: (pixels.len() / 4) as u32,
            height: 1,
        }
    }

    #[test]
    fn from_peniko_image_data_computes_transparency_hint() {
        let opaque = image_data(
            &[10, 20, 30, 255, 40, 50, 60, 255],
            peniko::ImageAlphaType::Alpha,
        );
        assert!(!ImageSource::from_peniko_image_data(&opaque).may_have_transparency());

        let translucent = image_data(
            &[10, 20, 30, 255, 40, 50, 60, 128],
            peniko::ImageAlphaType::Alpha,
        );
        assert!(ImageSource::from_peniko_image_data(&translucent).may_have_transparency());

        let premultiplied = image_data(
            &[10, 20, 30, 255, 40, 50, 60, 255],
            peniko::ImageAlphaType::AlphaPremultiplied,
        );
        assert!(ImageSource::from_peniko_image_data(&premultiplied).may_have_transparency());
    }
}
