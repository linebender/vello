// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Runtime bindings for externally owned textures.

use crate::RenderError;
#[cfg(feature = "wgpu_external_texture")]
use crate::render::common::encode_wgpu_external_texture_paint;
use crate::render::common::{GpuEncodedPaint, encode_external_texture_paint};
use core::fmt::Debug;
use hashbrown::HashMap;
use vello_common::TextureId;
use vello_common::encode::EncodedImage;
use vello_common::paint::TextureRegion;
use wgpu::{Texture, TextureView};

/// A runtime binding for a [`TextureId`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum TextureBinding {
    /// A premultiplied RGBA texture view; see [`TextureBindings::insert`].
    TextureView(TextureView),
    /// A wgpu external texture; see [`TextureBindings::insert_wgpu_external_texture`].
    #[cfg(feature = "wgpu_external_texture")]
    WgpuExternalTexture {
        /// The external texture.
        texture: wgpu::ExternalTexture,
        /// The external texture's width, as passed to [`wgpu::ExternalTextureDescriptor`].
        width: u32,
        /// The external texture's height, as passed to [`wgpu::ExternalTextureDescriptor`].
        height: u32,
    },
}

impl TextureBinding {
    /// Width and height of the texture space that image paints sample from.
    pub(crate) fn size(&self) -> (u32, u32) {
        match self {
            Self::TextureView(view) => {
                let texture = view.texture();
                (texture.width(), texture.height())
            }
            #[cfg(feature = "wgpu_external_texture")]
            Self::WgpuExternalTexture { width, height, .. } => (*width, *height),
        }
    }

    /// Whether both bind the same texture view or external texture, by wgpu's handle equality: a
    /// clone is the same, another view of the same texture is not. That equality tells handles
    /// apart within one wgpu instance (some backends compare IDs, which can repeat across
    /// instances), which holds here: every binding belongs to the renderer's device.
    pub(crate) fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::TextureView(view), Self::TextureView(other)) => view == other,
            #[cfg(feature = "wgpu_external_texture")]
            (
                Self::WgpuExternalTexture { texture, .. },
                Self::WgpuExternalTexture { texture: other, .. },
            ) => texture == other,
            #[cfg(feature = "wgpu_external_texture")]
            _ => false,
        }
    }
}

/// Runtime bindings for [externally owned textures](`TextureId`) sampled by image paints.
///
/// A [`Renderer`](crate::Renderer) keeps the bind groups it makes for bound textures across
/// renders, for the textures that the bindings passed to its latest render bind, under the same
/// [`TextureId`]s. Bindings rebuilt for every render keep them as long as they bind the same
/// texture views or external textures. A bind group holds on to its texture, and a render lets go,
/// at its start, of the bind groups of every texture its bindings do not bind under the same ID:
/// those replaced or removed, and those bound only by another `TextureBindings` that an earlier
/// render was given. [`reset_and_shrink`](crate::Renderer::reset_and_shrink) lets go of all of
/// them.
///
/// Every binding must belong to the device of the renderer that renders with it, as wgpu requires
/// of anything a render samples. Telling a kept bind group's texture from a newly bound one relies
/// on it: wgpu's handle equality only holds within one instance.
#[derive(Debug, Default, Clone)]
pub struct TextureBindings {
    bindings: HashMap<TextureId, TextureBinding>,
}

impl TextureBindings {
    /// Create an empty binding map.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a texture binding.
    ///
    /// The [`TextureView`] must fit the following binding type.
    ///
    /// ```ignore
    /// wgpu::BindGroupLayoutEntry {
    ///     binding: 0,
    ///     visibility: wgpu::ShaderStages::FRAGMENT,
    ///     ty: wgpu::BindingType::Texture {
    ///         sample_type: wgpu::TextureSampleType::Float { filterable: true },
    ///         view_dimension: wgpu::TextureViewDimension::D2,
    ///         multisampled: false,
    ///     },
    ///     count: None,
    /// }
    /// ```
    ///
    /// This means the view must be a non-array 2D view of a filterable float texture (e.g.
    /// `Rgba8Unorm`; integer and unfilterable float formats are rejected by wgpu at bind time).
    /// The underlying texture must include [`wgpu::TextureUsages::TEXTURE_BINDING`], and only
    /// mip level 0 is read. The view must start at mip level 0 of its texture.
    #[inline]
    pub fn insert(&mut self, texture_id: TextureId, view: TextureView) {
        self.bindings
            .insert(texture_id, TextureBinding::TextureView(view));
    }

    /// Insert or replace a [`wgpu::ExternalTexture`] binding.
    ///
    /// The renderer's device must have [`wgpu::Features::EXTERNAL_TEXTURE`] enabled. When Vello
    /// samples the texture, wgpu applies its sample transform and, for multi-planar formats, the
    /// YCbCr → RGB and color space conversion. Multi-planar formats always produce opaque colors,
    /// while an `Rgba` external texture is read as-is and must contain premultiplied RGBA.
    ///
    /// Image paints must sample the full texture ([`TextureRegion::Full`]) with
    /// [`Extend::Pad`](vello_common::peniko::Extend::Pad), low or medium quality, and no tint
    /// other than opacity. Other paints fail with
    /// [`RenderError::UnsupportedExternalTextureSampling`]. To crop or rotate, use the paint
    /// transform and limit the drawn geometry.
    ///
    /// `width` and `height` are the texture's size in texels, which wgpu does not expose. Pass
    /// the [`wgpu::ExternalTextureDescriptor`]'s size, or the first plane's size if the
    /// descriptor uses `(0, 0)`.
    ///
    /// # Panics
    ///
    /// Panics if `width` or `height` is zero.
    #[cfg(feature = "wgpu_external_texture")]
    #[inline]
    pub fn insert_wgpu_external_texture(
        &mut self,
        texture_id: TextureId,
        external_texture: wgpu::ExternalTexture,
        width: u32,
        height: u32,
    ) {
        assert!(
            width > 0 && height > 0,
            "wgpu external texture size must be non-zero, got {width}x{height}"
        );
        self.bindings.insert(
            texture_id,
            TextureBinding::WgpuExternalTexture {
                texture: external_texture,
                width,
                height,
            },
        );
    }

    /// Encodes an image paint that samples the binding of `texture_id`.
    pub(crate) fn encode_paint(
        &self,
        texture_id: TextureId,
        image: &EncodedImage,
        source_region: TextureRegion,
        render_target: &Texture,
    ) -> Result<GpuEncodedPaint, RenderError> {
        let texture_binding = self
            .get(texture_id)
            .ok_or(RenderError::MissingTextureBinding(texture_id))?;

        let (texture_width, texture_height) = texture_binding.size();
        let texture_width = u16::try_from(texture_width).unwrap();
        let texture_height = u16::try_from(texture_height).unwrap();
        match texture_binding {
            TextureBinding::TextureView(view) => {
                if view.texture() == render_target {
                    return Err(RenderError::TextureFeedbackLoop(texture_id));
                }
                Ok(encode_external_texture_paint(
                    image,
                    source_region,
                    texture_width,
                    texture_height,
                ))
            }
            #[cfg(feature = "wgpu_external_texture")]
            TextureBinding::WgpuExternalTexture { .. } => {
                encode_wgpu_external_texture_paint(image, texture_width, texture_height)
                    .ok_or(RenderError::UnsupportedExternalTextureSampling(texture_id))
            }
        }
    }

    /// Get a texture binding.
    #[inline]
    pub fn get(&self, texture_id: TextureId) -> Option<&TextureBinding> {
        self.bindings.get(&texture_id)
    }

    /// Returns `true` if a texture is bound to `texture_id`.
    #[inline]
    pub fn contains(&self, texture_id: TextureId) -> bool {
        self.bindings.contains_key(&texture_id)
    }

    /// Remove a texture binding.
    ///
    /// This returns the removed binding if it existed.
    #[inline]
    pub fn remove(&mut self, texture_id: TextureId) -> Option<TextureBinding> {
        self.bindings.remove(&texture_id)
    }
}

/// The tests need a device; see `test_device` for why they need `wgpu_default`.
#[cfg(all(test, feature = "wgpu_default"))]
mod tests {
    use super::TextureBindings;
    use crate::paint::TextureSourceId;
    use crate::render::wgpu::test_device::{InUse, device};
    use crate::{
        RenderError, RenderOptions, RenderTarget, RenderTargetConfig, Renderer, Resources, Scene,
    };
    use vello_common::TextureId;
    use vello_common::draw::FillDraw;
    use vello_common::kurbo::Rect;
    use vello_common::paint::{Image, ImageSource, TextureRegion};
    use vello_common::peniko::ImageSampler;
    use wgpu::{BindGroup, Device, Queue, TextureView};

    /// A renderer with a 2x1 target, on the test device.
    struct Fixture {
        device: Device,
        queue: Queue,
        renderer: Renderer,
        resources: Resources,
        target: TextureView,
        /// Last: other tests wait until everything this test made is dropped.
        _gpu: InUse,
    }

    impl Fixture {
        fn new() -> Self {
            let (device, queue, gpu) = device();
            let config = RenderTargetConfig {
                format: wgpu::TextureFormat::Rgba8Unorm,
                width: 2,
                height: 1,
            };
            let (renderer, resources) = Renderer::new(&device, &queue, &config);
            let target = Self::texture(&device, 2, wgpu::TextureUsages::RENDER_ATTACHMENT);
            Self {
                device,
                queue,
                renderer,
                resources,
                target,
                _gpu: gpu,
            }
        }

        fn texture(device: &Device, width: u32, usage: wgpu::TextureUsages) -> TextureView {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        }

        /// A texture that image paints can sample.
        fn image(&self) -> TextureView {
            Self::texture(&self.device, 1, wgpu::TextureUsages::TEXTURE_BINDING)
        }

        /// Renders a scene whose pixel `x` samples the texture bound to `TextureId(x)`, for each
        /// `x` in `ids`.
        fn render(&mut self, ids: &[u32], bindings: &TextureBindings) -> Result<(), RenderError> {
            let mut scene = Scene::new(2, 1);
            for &id in ids {
                let image = Image {
                    image: ImageSource::external_texture(
                        TextureId(u64::from(id)),
                        TextureRegion::Full,
                        false,
                    ),
                    sampler: ImageSampler::default(),
                };
                let x = f64::from(id);
                scene.fill(FillDraw::new(Rect::new(x, 0.0, x + 1.0, 1.0), &image));
            }
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let result = self.renderer.render(
                &scene,
                &mut self.resources,
                &mut encoder,
                RenderTarget {
                    view: &self.target,
                    depth_view: None,
                },
                bindings,
                RenderOptions::default(),
            );
            self.queue.submit([encoder.finish()]);
            result
        }

        /// The cached bind group that samples the texture bound to `TextureId(id)`.
        fn group(&self, id: u32) -> Option<BindGroup> {
            self.renderer
                .resources
                .external_texture_bind_groups
                .iter()
                .find(|(key, _)| {
                    matches!(
                        key.as_array()[0],
                        Some(TextureSourceId::External(texture_id, _))
                            if texture_id == TextureId(u64::from(id))
                    )
                })
                .map(|(_, group)| group.bind_group.clone())
        }
    }

    #[test]
    fn a_map_rebuilt_with_the_same_textures_keeps_their_groups() {
        let mut fixture = Fixture::new();
        let image = fixture.image();
        let mut bindings = TextureBindings::new();
        bindings.insert(TextureId(0), image.clone());
        fixture.render(&[0], &bindings).unwrap();
        let group = fixture.group(0).unwrap();
        let mut rebuilt = TextureBindings::new();
        rebuilt.insert(TextureId(0), image);
        fixture.render(&[0], &rebuilt).unwrap();
        assert_eq!(fixture.group(0), Some(group));
    }

    #[test]
    fn a_texture_replaced_under_its_id_gets_a_new_group() {
        let mut fixture = Fixture::new();
        let mut bindings = TextureBindings::new();
        bindings.insert(TextureId(0), fixture.image());
        fixture.render(&[0], &bindings).unwrap();
        let group = fixture.group(0).unwrap();
        bindings.insert(TextureId(0), fixture.image());
        fixture.render(&[0], &bindings).unwrap();
        assert_ne!(fixture.group(0).unwrap(), group);
    }

    #[test]
    fn a_removed_texture_loses_its_group_even_if_the_render_fails() {
        let mut fixture = Fixture::new();
        let mut bindings = TextureBindings::new();
        bindings.insert(TextureId(0), fixture.image());
        fixture.render(&[0], &bindings).unwrap();
        assert!(fixture.group(0).is_some());
        bindings.remove(TextureId(0));
        assert!(matches!(
            fixture.render(&[0], &bindings),
            Err(RenderError::MissingTextureBinding(TextureId(0)))
        ));
        assert_eq!(fixture.group(0), None);
    }

    #[test]
    fn a_frame_local_texture_rebound_each_frame_keeps_the_other_groups() {
        let mut fixture = Fixture::new();
        let mut bindings = TextureBindings::new();
        bindings.insert(TextureId(0), fixture.image());
        bindings.insert(TextureId(1), fixture.image());
        fixture.render(&[0, 1], &bindings).unwrap();
        let (stored, frame_local) = (fixture.group(0).unwrap(), fixture.group(1).unwrap());
        // The next frame binds a new texture under the frame-local ID.
        bindings.remove(TextureId(1));
        bindings.insert(TextureId(1), fixture.image());
        fixture.render(&[0, 1], &bindings).unwrap();
        assert_eq!(fixture.group(0).unwrap(), stored);
        assert_ne!(fixture.group(1).unwrap(), frame_local);
    }
}
