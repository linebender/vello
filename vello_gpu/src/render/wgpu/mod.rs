// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! `wgpu` backend for Vello GPU.

#![expect(
    clippy::cast_possible_truncation,
    reason = "We temporarily ignore those because the casts\
only break in edge cases, and some of them are also only related to conversions from f64 to f32."
)]

mod atlas;
mod bindings;
mod passes;
#[cfg(feature = "probe")]
mod probe;
mod resources;

pub use bindings::{TextureBinding, TextureBindings};
#[cfg(feature = "probe")]
pub use probe::{WgpuPendingProbe, WgpuProbeError, WgpuProbeStatus};

use crate::render::common::ScenePreparer;
use crate::resources::PixmapImages;
use crate::{
    ClearSettings, GpuStrip, RenderError, RenderSettings, RenderSize, Resources, TargetInit,
    render::common::DeviceLimits, scene::Scene, schedule::IntermediateTextureAllocations,
    target::RootTarget,
};
use alloc::vec::Vec;
use atlas::write_pixmap_to_atlas;
use core::fmt::Debug;
#[cfg(feature = "text")]
use glifo::PendingClearRect;
use hashbrown::HashMap;
use passes::{Programs, RendererContext};
use resources::GpuResources;
use vello_common::geometry::{RectU16, SizeU16};
use vello_common::image_cache::ImageCache;
use vello_common::multi_atlas::{AtlasConfig, AtlasId};
use vello_common::paint::ImageId;
use vello_common::pixmap::Pixmap;
use wgpu::Texture;
use wgpu::{CommandEncoder, Device, Extent3d, Queue, TextureView, TextureViewDescriptor};

/// Options for the renderer
#[derive(Debug)]
pub struct RenderTargetConfig {
    /// Format of the rendering target
    pub format: wgpu::TextureFormat,
    /// Width of the rendering target
    pub width: u16,
    /// Height of the rendering target
    pub height: u16,
}

/// The target that a scene is rendered into.
#[derive(Debug, Clone, Copy)]
pub struct RenderTarget<'a> {
    /// The color attachment to render into.
    ///
    /// The view must cover mip level 0 of its texture.
    pub view: &'a TextureView,
    /// The optional depth attachment.
    ///
    /// Passing `Some(depth_view)` enables depth buffering to reduce overdraw. The depth view must
    /// use [`TextureFormat::Depth24Plus`](wgpu::TextureFormat::Depth24Plus), have the same
    /// dimensions as `view`, have a sample count of one, and support
    /// [`TextureUsages::RENDER_ATTACHMENT`](wgpu::TextureUsages::RENDER_ATTACHMENT). Pass `None`
    /// to render without a depth buffer.
    ///
    /// The [WebGPU render pass validation rules] require every color and depth attachment view in
    /// a render pass to have matching render extents.
    ///
    /// [WebGPU render pass validation rules]: https://gpuweb.github.io/gpuweb/#abstract-opdef-gpurenderpassdescriptor-valid-usage
    pub depth_view: Option<&'a TextureView>,
}

impl RenderTarget<'_> {
    fn size(&self) -> RenderSize {
        let texture = self.view.texture();
        RenderSize {
            width: texture.width().try_into().unwrap(),
            height: texture.height().try_into().unwrap(),
        }
    }
}

/// Options for [`Renderer::render`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RenderOptions<'a> {
    /// How existing target contents are handled before drawing.
    pub target_init: TargetInit<'a>,
    /// The position of the scene's origin in the target.
    ///
    /// Clear rectangles and the region are not offset.
    pub offset: (i32, i32),
    /// The rectangles of the target to draw into, or `None` for the whole target.
    ///
    /// Pixels outside of them are left untouched, also by `target_init`. Draws into the target are
    /// repeated for each rectangle, after overlapping rectangles are split.
    pub region: Option<&'a [RectU16]>,
}

impl Default for RenderOptions<'_> {
    fn default() -> Self {
        Self {
            target_init: TargetInit::Clear(ClearSettings::default()),
            offset: (0, 0),
            region: None,
        }
    }
}

/// Write the pixels that `rects` cover within `bounds` to `out`, as disjoint rectangles.
///
/// Rectangles that are already disjoint are kept as they are.
fn disjoint_rects(rects: &[RectU16], bounds: RectU16, out: &mut Vec<RectU16>) {
    out.clear();
    for rect in rects {
        let rect = rect.intersect(bounds);
        if rect.is_empty() {
            continue;
        }

        // Drop accepted rectangles that `rect` contains instead of splitting `rect` around them.
        out.retain(|accepted| accepted.intersect(rect) != *accepted);
        // Subtract each accepted rectangle from the pieces of `rect`, which follow them in `out`.
        let accepted = out.len();
        out.push(rect);
        for i in 0..accepted {
            let cover = out[i];
            let mut j = accepted;
            while j < out.len() {
                let piece = out[j];
                if piece.intersect(cover).is_empty() {
                    j += 1;
                } else {
                    out.swap_remove(j);
                    push_difference(piece, cover, out);
                }
            }
        }
    }
}

/// Push the parts of `rect` outside of `cover`, which must overlap it.
fn push_difference(rect: RectU16, cover: RectU16, out: &mut Vec<RectU16>) {
    if rect.y0 < cover.y0 {
        out.push(RectU16::new(rect.x0, rect.y0, rect.x1, cover.y0));
    }
    if cover.y1 < rect.y1 {
        out.push(RectU16::new(rect.x0, cover.y1, rect.x1, rect.y1));
    }
    let y0 = rect.y0.max(cover.y0);
    let y1 = rect.y1.min(cover.y1);
    if rect.x0 < cover.x0 {
        out.push(RectU16::new(rect.x0, y0, cover.x0, y1));
    }
    if cover.x1 < rect.x1 {
        out.push(RectU16::new(cover.x1, y0, rect.x1, y1));
    }
}

/// Vello GPU's renderer.
#[derive(Debug)]
pub struct Renderer {
    /// The device that all GPU resources of the renderer are created on.
    device: Device,
    /// The queue of `device`.
    queue: Queue,
    /// Pipelines and bind group layouts of the render passes.
    programs: Programs,
    /// GPU resources for rendering.
    resources: GpuResources,
    /// Encodes scenes and schedules their rendering.
    scene_preparer: ScenePreparer,
    /// Format of the render target that the pipelines are created for.
    #[cfg_attr(
        not(feature = "probe"),
        expect(dead_code, reason = "only read when probing")
    )]
    target_format: wgpu::TextureFormat,
    /// The disjoint rectangles of the current render's region.
    region_rects: Vec<RectU16>,
    atlas_clear_scratch: Vec<u8>,
}

impl Renderer {
    /// Creates a new renderer and its persistent resources.
    pub fn new(
        device: &Device,
        queue: &Queue,
        render_target_config: &RenderTargetConfig,
    ) -> (Self, Resources) {
        Self::new_with(
            device,
            queue,
            render_target_config,
            RenderSettings::default(),
        )
    }

    /// Creates a new renderer and its persistent resources with specific settings.
    pub fn new_with(
        device: &Device,
        queue: &Queue,
        render_target_config: &RenderTargetConfig,
        settings: RenderSettings,
    ) -> (Self, Resources) {
        super::common::maybe_warn_about_webgl_feature_conflict();

        let mut settings = settings;
        let limits = device.limits();
        let device_limits = DeviceLimits {
            max_texture_dimension_2d: u16::try_from(limits.max_texture_dimension_2d)
                .unwrap_or(u16::MAX),
        };
        let (scene_preparer, resources) = ScenePreparer::new(&mut settings, &device_limits);
        let resource_texture_dimension_2d = device_limits.resource_texture_dimension_2d();

        let programs = Programs::new(
            device,
            render_target_config,
            settings.pipeline_cache.as_ref(),
        );
        let gpu_resources = GpuResources::new(
            device,
            &programs,
            &resources.image_cache,
            RenderSize {
                width: render_target_config.width,
                height: render_target_config.height,
            },
            scene_preparer.layers_config,
            resource_texture_dimension_2d,
        );
        let renderer = Self {
            device: device.clone(),
            queue: queue.clone(),
            programs,
            resources: gpu_resources,
            scene_preparer,
            target_format: render_target_config.format,
            region_rects: Vec::new(),
            atlas_clear_scratch: Vec::new(),
        };

        (renderer, resources)
    }

    /// Creates a depth texture view compatible with [`render`](Self::render).
    ///
    /// The returned view has the same dimensions as `render_size`, uses
    /// [`TextureFormat::Depth24Plus`](wgpu::TextureFormat::Depth24Plus), and can be used as a
    /// render attachment.
    pub fn create_depth_texture_view(&self, render_size: &RenderSize) -> TextureView {
        self.device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Vello GPU Depth Texture"),
                size: Extent3d {
                    width: u32::from(render_size.width.max(1)),
                    height: u32::from(render_size.height.max(1)),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth24Plus,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor::default())
    }

    /// Reset the renderer and `resources` and free the memory they grew for earlier scenes.
    ///
    /// Unlike [`Scene::reset`](crate::Scene::reset), this is not meant to be called every
    /// frame. Scenes recorded before this call, including ones not yet rendered, must be recorded
    /// again; rendering them afterwards may draw the wrong glyphs.
    pub fn reset_and_shrink(&mut self, resources: &mut Resources) {
        resources.clear();
        self.scene_preparer.reset_and_shrink();
        self.resources = GpuResources::new(
            &self.device,
            &self.programs,
            &resources.image_cache,
            self.resources.render_size,
            self.scene_preparer.layers_config,
            self.resources.resource_texture_dimension_2d,
        );
        self.region_rects = Vec::new();
        self.atlas_clear_scratch = Vec::new();
    }

    /// Render `scene` into `target`, recording the GPU commands into `encoder`.
    ///
    /// Every [`TextureId`] referenced by the scene must have a binding; this returns
    /// [`RenderError::MissingTextureBinding`] otherwise. See [`TextureBindings::insert`] for the
    /// requirements on the bound texture views.
    ///
    /// To render without any texture bindings, you can pass an empty [`TextureBindings`].
    ///
    /// Pixmap images drawn by the scene are uploaded into the renderer's image atlas, and stay
    /// there until they haven't been drawn for a number of renders, or the atlas is full and the
    /// scene doesn't draw them. This returns [`RenderError::PixmapAtlasAllocation`] if one doesn't
    /// fit. Prefer external textures where possible: pixmaps are uploaded again for every new
    /// `Arc<Pixmap>`, must each fit into a single atlas page, and are only sampled by the texture
    /// hardware when they use pad extend. With other extend modes, they are sampled in the shader
    /// and require the `full_image_support` feature.
    ///
    /// The commands are recorded into `encoder`, which must be submitted to the renderer's queue.
    /// If this is not done, subsequent calls to `render` might produce invalid rendering.
    ///
    /// [`TextureId`]: vello_common::TextureId
    pub fn render(
        &mut self,
        scene: &Scene,
        resources: &mut Resources,
        encoder: &mut CommandEncoder,
        target: RenderTarget<'_>,
        texture_bindings: &TextureBindings,
        options: RenderOptions<'_>,
    ) -> Result<(), RenderError> {
        #[cfg(feature = "text")]
        {
            resources.before_render(
                self,
                |renderer, glyph_renderer, atlas_count, atlas_config, atlas_id| {
                    renderer.render_to_atlas(
                        glyph_renderer,
                        atlas_count,
                        atlas_config,
                        atlas_id,
                        texture_bindings,
                    )
                },
                |renderer, image_cache, upload, dst_x, dst_y| {
                    renderer.write_to_atlas(
                        image_cache,
                        upload.image_id,
                        &upload.pixmap,
                        [dst_x, dst_y],
                    );

                    Ok(())
                },
            )?;
        }

        resources.upload_pixmaps(
            self,
            &scene.encoded_paints,
            |renderer, atlas_id, offset, width, height| {
                renderer.clear_atlas_region(atlas_id, offset, width, height);

                Ok::<(), RenderError>(())
            },
            |renderer, image_cache, image_id, pixmap| {
                let offset = image_cache.get(image_id).unwrap().offset;
                renderer.write_to_atlas(image_cache, image_id, pixmap, offset);

                Ok(())
            },
        )?;

        let result = self.render_scene(
            scene,
            encoder,
            &target.size(),
            target.view,
            target.depth_view,
            &resources.image_cache,
            Some(&resources.pixmap_images),
            options.target_init,
            RootTarget::UserSurface,
            texture_bindings,
            options.offset,
            options.region,
        );

        #[cfg(feature = "text")]
        resources.after_render(self, |renderer, rect| {
            clear_atlas_region(renderer, rect);

            Ok::<(), RenderError>(())
        })?;
        result
    }

    /// Render a `scene` directly into an atlas layer.
    ///
    /// This renders the scene's content into the specified atlas layer, which can then
    /// be sampled as an image in subsequent render passes. This is useful for rendering
    /// vector content (e.g., glyphs) into the atlas for later use as cached images.
    ///
    /// The scene should be sized to the atlas layer dimensions
    /// ([`AtlasConfig::atlas_size`]), with content positioned at the allocated offset
    /// coordinates from `ImageCache::allocate`.
    ///
    /// This method creates its own command encoder and submits immediately,
    /// ensuring atlas content is committed before any subsequent
    /// [`render`](Self::render) call, since the two methods share GPU resources.
    ///
    /// `texture_bindings` provides [externally bound textures](`TextureBindings`)
    /// referenced by the scene. Pass `&TextureBindings::new()` if the scene does
    /// not use any.
    #[cfg_attr(
        not(feature = "text"),
        expect(dead_code, reason = "only glyph caching renders into the atlas")
    )]
    pub(crate) fn render_to_atlas(
        &mut self,
        scene: &Scene,
        atlas_count: u32,
        atlas_config: AtlasConfig,
        atlas_id: AtlasId,
        texture_bindings: &TextureBindings,
    ) -> Result<(), RenderError> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render to Atlas Encoder"),
            });

        self.resources
            .maybe_create_atlas_textures(&self.device, atlas_count);

        let (atlas_width, atlas_height) = atlas_config.atlas_size;
        let atlas_render_size = RenderSize {
            width: atlas_width,
            height: atlas_height,
        };

        let layer_view = self.resources.atlas_texture_views[atlas_id.as_u32() as usize].clone();

        let dummy_image_cache = self
            .scene_preparer
            .dummy_image_cache
            .take()
            .expect("dummy image cache must exist");
        let result = self.render_scene(
            scene,
            &mut encoder,
            &atlas_render_size,
            &layer_view,
            None,
            &dummy_image_cache,
            None,
            TargetInit::SrcOver,
            RootTarget::AtlasLayer,
            texture_bindings,
            (0, 0),
            None,
        );
        self.scene_preparer.dummy_image_cache = Some(dummy_image_cache);

        // Submit immediately so the atlas content is committed before subsequent
        // render() calls overwrite the shared alpha/config/paint resources.
        self.queue.submit(Some(encoder.finish()));

        result
    }

    fn current_allocations(&self) -> IntermediateTextureAllocations {
        IntermediateTextureAllocations {
            layer_pages: self.resources.layer_textures.each_ref().map(Vec::len),
            scratch: self.resources.scratch_texture.is_some(),
        }
    }

    /// Shared render pipeline: prepares GPU resources, runs the scheduler against
    /// the provided `view` at `render_size`, and maintains caches.
    fn render_scene(
        &mut self,
        scene: &Scene,
        encoder: &mut CommandEncoder,
        render_size: &RenderSize,
        view: &TextureView,
        depth_view: Option<&TextureView>,
        image_cache: &ImageCache,
        pixmap_images: Option<&PixmapImages>,
        target_init: TargetInit<'_>,
        root_output_target: RootTarget,
        texture_bindings: &TextureBindings,
        scene_offset: (i32, i32),
        region: Option<&[RectU16]>,
    ) -> Result<(), RenderError> {
        self.resources.depth_cleared_this_frame = false;
        self.scene_preparer.gradient_cache.maintain();
        let current_allocations = self.current_allocations();
        let root_scissors = region.map(|rects| {
            let bounds = RectU16::new(0, 0, render_size.width, render_size.height);
            disjoint_rects(rects, bounds, &mut self.region_rects);
            self.region_rects.as_slice()
        });
        // A region that covers no pixel of the target draws nothing.
        let visible_scene = if root_scissors.is_some_and(<[RectU16]>::is_empty) {
            None
        } else {
            RectU16::visible_scene_bounds(
                scene.recorder.scene_size,
                SizeU16::from_wh(render_size.width, render_size.height),
                scene_offset,
            )
        };
        let schedule = self.scene_preparer.prepare(
            scene,
            image_cache,
            pixmap_images,
            root_output_target,
            visible_scene,
            depth_view.is_some(),
            self.resources.texture_size,
            current_allocations,
            |id, image, region| texture_bindings.encode_paint(id, image, region, view.texture()),
        )?;
        self.resources
            .prepare_intermediate_textures(&self.device, &self.programs, &schedule);
        // TODO: For the time being, we upload the entire alpha buffer as one big chunk. As a future
        // refinement, we could have a bounded alpha buffer, and break draws when the alpha
        // buffer fills.
        let draw_buffers = &self.scene_preparer.schedule_storage.buffers.draw_buffers;
        let strip_count = draw_buffers.opaque.strips().len() + draw_buffers.strips.len();
        let strip_bytes = (strip_count * size_of::<GpuStrip>()) as u64;
        self.resources.prepare(
            &self.device,
            &self.programs,
            encoder,
            &mut self.scene_preparer.gradient_cache,
            &self.scene_preparer.encoded_paints,
            &scene.strip_storage.borrow().alphas,
            render_size,
            scene_offset,
            &self.scene_preparer.paint_idxs,
            &self.scene_preparer.schedule_storage.filter_context,
        )?;

        self.resources
            .strips_arena
            .begin_frame(&self.device, strip_bytes);

        let mut ctx = RendererContext {
            programs: &self.programs,
            resources: &mut self.resources,
            device: &self.device,
            encoder,
            view,
            depth_view,
            texture_bindings,
            external_texture_bind_groups: HashMap::new(),
            scratch_buffers: &mut self.scene_preparer.scratch_buffers,
            root_load_op: wgpu::LoadOp::Load,
            root_scissors,
        };

        ctx.init_root_clear(target_init, root_output_target);

        crate::schedule::execute(
            &mut ctx,
            &mut self.scene_preparer.schedule_storage,
            schedule,
            root_output_target,
        )
        .unwrap_or_else(|error| match error {});

        ctx.finish_root_clear();

        self.resources
            .staging_belt
            .belt
            .finish_and_recall_on_submit(encoder);

        Ok(())
    }

    fn write_to_atlas(
        &mut self,
        image_cache: &ImageCache,
        image_id: ImageId,
        pixmap: &Pixmap,
        offset: [u16; 2],
    ) {
        let image_resource = image_cache.get(image_id).expect("Image resource not found");

        self.resources
            .maybe_create_atlas_textures(&self.device, image_cache.atlas_count() as u32);
        write_pixmap_to_atlas(
            &self.queue,
            pixmap,
            self.atlas_texture(image_resource.atlas_id),
            offset,
        );
    }

    fn atlas_texture(&self, atlas_id: AtlasId) -> &Texture {
        self.resources
            .atlas_textures
            .get(atlas_id.as_u32() as usize)
            .unwrap()
    }

    /// Clear a region of an atlas texture to transparent.
    ///
    /// The clear is written to the queue, so it happens before the commands of the next
    /// submission, including any already recorded into the encoder passed to
    /// [`render`](Self::render).
    fn clear_atlas_region(&mut self, atlas_id: AtlasId, offset: [u16; 2], width: u16, height: u16) {
        // TODO: Can we optimize this more?
        let byte_count = width as usize * height as usize * 4;
        self.atlas_clear_scratch.resize(byte_count, 0);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: self.atlas_texture(atlas_id),
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: u32::from(offset[0]),
                    y: u32::from(offset[1]),
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &self.atlas_clear_scratch[..byte_count],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(u32::from(width) * 4),
                rows_per_image: None,
            },
            Extent3d {
                width: u32::from(width),
                height: u32::from(height),
                depth_or_array_layers: 1,
            },
        );
    }
}

#[cfg(feature = "text")]
fn clear_atlas_region(renderer: &mut Renderer, rect: &PendingClearRect) {
    renderer.clear_atlas_region(
        AtlasId::new(rect.page_index),
        [rect.x, rect.y],
        rect.width,
        rect.height,
    );
}

#[cfg(test)]
mod tests {
    use super::disjoint_rects;
    use alloc::vec::Vec;
    use vello_common::geometry::RectU16;

    const BOUNDS: RectU16 = RectU16::new(0, 0, 40, 40);

    fn normalize(rects: &[RectU16], bounds: RectU16) -> Vec<RectU16> {
        let mut out = Vec::new();
        disjoint_rects(rects, bounds, &mut out);
        out
    }

    /// Assert that `output` covers the pixels of `input` within `bounds`, each exactly once.
    fn assert_disjoint_cover(input: &[RectU16], bounds: RectU16, output: &[RectU16]) {
        assert!(
            output
                .iter()
                .all(|rect| !rect.is_empty() && rect.intersect(bounds) == *rect)
        );

        // Every edge is a grid line, so each grid cell is covered by a rectangle either fully or
        // not at all and it's enough to check its top-left pixel.
        let grid = |edges: fn(&RectU16) -> [u16; 2]| {
            let mut lines: Vec<u16> = input
                .iter()
                .chain(output)
                .chain([&bounds])
                .flat_map(edges)
                .collect();
            lines.sort_unstable();
            lines.dedup();
            lines
        };
        let xs = grid(|rect| [rect.x0, rect.x1]);
        let ys = grid(|rect| [rect.y0, rect.y1]);
        for &y in &ys[..ys.len() - 1] {
            for &x in &xs[..xs.len() - 1] {
                let expected =
                    bounds.contains(x, y) && input.iter().any(|rect| rect.contains(x, y));
                let covered = output.iter().filter(|rect| rect.contains(x, y)).count();
                assert_eq!(covered, usize::from(expected), "cell at ({x}, {y})");
            }
        }
    }

    #[test]
    fn disjoint_rects_are_unchanged() {
        // Sharing an edge is not overlapping.
        let rects = [
            RectU16::new(0, 0, 10, 10),
            RectU16::new(10, 0, 20, 10),
            RectU16::new(0, 10, 20, 20),
        ];

        assert_eq!(normalize(&rects, BOUNDS), rects);
    }

    #[test]
    fn disjoint_rects_are_clamped() {
        let rects = [
            RectU16::new(10, 20, 30, 35),
            RectU16::new(30, 30, 60, 60),
            RectU16::new(50, 50, 60, 60),
            RectU16::new(5, 5, 5, 12),
            RectU16::new(30, 10, 20, 15),
        ];

        assert_eq!(
            normalize(&rects, BOUNDS),
            [RectU16::new(10, 20, 30, 35), RectU16::new(30, 30, 40, 40)]
        );
        assert!(normalize(&[], BOUNDS).is_empty());
    }

    #[test]
    fn disjoint_rects_split_overlaps() {
        let cases: &[&[RectU16]] = &[
            &[RectU16::new(0, 0, 20, 20), RectU16::new(10, 10, 30, 30)],
            &[RectU16::new(0, 0, 30, 30), RectU16::new(5, 5, 10, 10)],
            &[RectU16::new(5, 5, 10, 10), RectU16::new(0, 0, 30, 30)],
            &[RectU16::new(4, 4, 12, 12), RectU16::new(4, 4, 12, 12)],
            &[
                RectU16::new(10, 0, 20, 30),
                RectU16::new(0, 10, 30, 20),
                RectU16::new(5, 5, 25, 25),
            ],
            &[
                RectU16::new(0, 0, 40, 8),
                RectU16::new(0, 0, 8, 40),
                RectU16::new(4, 4, 36, 36),
                RectU16::new(30, 2, 45, 45),
            ],
        ];

        for rects in cases {
            assert_disjoint_cover(rects, BOUNDS, &normalize(rects, BOUNDS));
        }
    }

    #[test]
    fn disjoint_rects_contained_in_either_order() {
        let inner = RectU16::new(5, 5, 10, 10);
        let outer = RectU16::new(0, 0, 30, 30);

        assert_eq!(normalize(&[outer, inner], BOUNDS), [outer]);
        assert_eq!(normalize(&[inner, outer], BOUNDS), [outer]);
    }

    #[test]
    fn disjoint_rects_split_crossing_bars() {
        let vertical = (0..4).map(|i| RectU16::new(2 + 10 * i, 0, 6 + 10 * i, 40));
        let horizontal = (0..4).map(|i| RectU16::new(0, 2 + 10 * i, 40, 6 + 10 * i));
        let bars: Vec<RectU16> = vertical.chain(horizontal).collect();
        let disjoint = normalize(&bars, BOUNDS);

        assert_disjoint_cover(&bars, BOUNDS, &disjoint);
        // Each horizontal bar is cut into five pieces by the vertical ones.
        assert_eq!(disjoint.len(), 4 + 4 * 5);
    }

    #[test]
    fn disjoint_rects_at_the_largest_coordinates() {
        let bounds = RectU16::new(0, 0, u16::MAX, u16::MAX);
        let rects = [
            RectU16::new(u16::MAX - 20, u16::MAX - 20, u16::MAX, u16::MAX),
            RectU16::new(u16::MAX - 30, u16::MAX - 10, u16::MAX, u16::MAX),
        ];
        let disjoint = normalize(&rects, bounds);

        assert_eq!(disjoint.len(), 2);
        assert_eq!(disjoint[0], rects[0]);
        assert_eq!(
            disjoint[1],
            RectU16::new(u16::MAX - 30, u16::MAX - 10, u16::MAX - 20, u16::MAX)
        );
    }
}
