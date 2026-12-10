// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Persistent renderer resources shared across frames.

use crate::RenderError;
#[cfg(feature = "text")]
use crate::text::GlyphAtlasResources;
use alloc::sync::Arc;
use alloc::vec::Vec;
#[cfg(feature = "text")]
use glifo::{GlyphPrepCache, HintCacheConfig};
use hashbrown::HashMap;
use vello_common::encode::EncodedPaint;
use vello_common::image_cache::ImageCache;
use vello_common::multi_atlas::{AtlasConfig, AtlasError, AtlasId};
use vello_common::paint::{ImageId, ImageSource};
use vello_common::pixmap::Pixmap;

/// Persistent resources required by Vello GPU for rendering.
///
/// A set of resources must only be used with the renderer instance associated with it.
#[derive(Debug)]
pub struct Resources {
    pub(crate) image_cache: ImageCache,
    pub(crate) pixmap_images: PixmapImages,
    #[cfg(feature = "text")]
    pub(crate) glyph_prep_cache: GlyphPrepCache,
    #[cfg(feature = "text")]
    pub(crate) glyph_resources: Option<GlyphAtlasResources>,
}

impl Resources {
    pub(crate) fn new(
        glyph_atlas_config: AtlasConfig,
        #[cfg(feature = "text")] hint_cache_config: HintCacheConfig,
    ) -> Self {
        Self {
            image_cache: ImageCache::new_with_config(glyph_atlas_config),
            pixmap_images: PixmapImages::default(),
            #[cfg(feature = "text")]
            glyph_prep_cache: GlyphPrepCache::with_hint_cache_config(hint_cache_config),
            // Will be initialized lazily.
            #[cfg(feature = "text")]
            glyph_resources: None,
        }
    }

    /// Drop all cached glyphs and their atlas allocations, keeping the cache configuration.
    pub(crate) fn clear(&mut self) {
        *self = Self::new(
            *self.image_cache.atlas_manager().config(),
            #[cfg(feature = "text")]
            *self.glyph_prep_cache.hint_cache_config(),
        );
    }

    /// Make the pixmaps drawn with `encoded_paints` available in the image atlas, and mark the
    /// cached glyphs they draw as used.
    ///
    /// Pixmaps that are already in the atlas are not uploaded again, so scenes rendered in
    /// between, such as thumbnails, don't force a re-upload. The atlas slots of pixmaps that
    /// haven't been drawn for more than [`MAX_PIXMAP_AGE`] renders, or that aren't drawn by this
    /// scene when the atlas is full, are cleared with `clear` and freed, and so are those of cached
    /// glyphs that the current glyph cache frame didn't use if that doesn't make enough room. The
    /// commands of the previous render must have been submitted already, and the glyphs encoded
    /// since then written into the atlas.
    ///
    /// Returns [`RenderError::MissingAtlasEntry`] if a cached glyph is no longer in the atlas
    /// (another image may have taken its slot), and [`RenderError::PixmapAtlasAllocation`] if a
    /// pixmap is larger than an atlas page, before anything is evicted to make room or uploaded.
    pub(crate) fn upload_pixmaps<T, E: From<RenderError>>(
        &mut self,
        backend: &mut T,
        encoded_paints: &[EncodedPaint],
        mut clear: impl FnMut(&mut T, AtlasId, [u16; 2], u16, u16) -> Result<(), E>,
        mut write: impl FnMut(&mut T, &ImageCache, ImageId, &Pixmap) -> Result<(), E>,
    ) -> Result<(), E> {
        let drawn_pixmaps = encoded_paints.iter().filter_map(|paint| match paint {
            EncodedPaint::Image(image) => match &image.source {
                ImageSource::Pixmap(pixmap) => Some(pixmap),
                _ => None,
            },
            _ => None,
        });

        let pixmap_images = &mut self.pixmap_images;
        pixmap_images.serial += 1;
        let serial = pixmap_images.serial;
        #[cfg(feature = "text")]
        let mut glyph_atlas = self
            .glyph_resources
            .as_mut()
            .map(|glyph_resources| &mut glyph_resources.glyph_atlas);
        let (max_width, max_height) = self.image_cache.atlas_manager().config().atlas_size;
        let mut missing_pixmaps = false;
        let mut too_large_pixmap = None;
        #[cfg(feature = "text")]
        let mut missing_glyph = None;
        for paint in encoded_paints {
            let EncodedPaint::Image(image) = paint else {
                continue;
            };
            match &image.source {
                ImageSource::Pixmap(pixmap) => {
                    match pixmap_images.entries.get_mut(&PixmapImages::key(pixmap)) {
                        Some(entry) => entry.last_drawn = serial,
                        None => {
                            missing_pixmaps = true;
                            // It fits into no page, so evicting can't help.
                            let padding = 2 * u32::from(PIXMAP_PADDING);
                            let width = u32::from(pixmap.width()) + padding;
                            let height = u32::from(pixmap.height()) + padding;
                            if width > u32::from(max_width) || height > u32::from(max_height) {
                                too_large_pixmap.get_or_insert(AtlasError::TextureTooLarge {
                                    width,
                                    height,
                                    max_width,
                                    max_height,
                                });
                            }
                        }
                    }
                }
                #[cfg(feature = "text")]
                ImageSource::Atlas(image_id) => {
                    let cached = glyph_atlas
                        .as_deref_mut()
                        .is_some_and(|glyph_atlas| glyph_atlas.mark_used(*image_id));
                    if !cached {
                        missing_glyph.get_or_insert(*image_id);
                    }
                }
                _ => {}
            }
        }
        if !pixmap_images.entries.is_empty() {
            pixmap_images.evict(&mut self.image_cache, backend, &mut clear, |entry| {
                serial - entry.last_drawn > MAX_PIXMAP_AGE
            })?;
        }
        #[cfg(feature = "text")]
        if let Some(image_id) = missing_glyph {
            return Err(RenderError::MissingAtlasEntry(image_id).into());
        }
        if let Some(error) = too_large_pixmap {
            return Err(RenderError::PixmapAtlasAllocation(error).into());
        }
        if !missing_pixmaps {
            return Ok(());
        }

        for pixmap in drawn_pixmaps {
            let key = PixmapImages::key(pixmap);
            if pixmap_images.entries.contains_key(&key) {
                continue;
            }
            let (width, height) = (pixmap.width(), pixmap.height());
            let image_id = match self.image_cache.allocate(width, height, PIXMAP_PADDING) {
                Ok(image_id) => image_id,
                Err(_) => {
                    pixmap_images.evict(&mut self.image_cache, backend, &mut clear, |entry| {
                        entry.last_drawn != serial
                    })?;
                    let allocation = self.image_cache.allocate(width, height, PIXMAP_PADDING);
                    // Cached glyphs go after pixmaps: a scene that draws an evicted pixmap uploads
                    // it again, but one that draws an evicted glyph must be encoded again. The
                    // least recently used go first: those that age eviction is due to free, then
                    // those that neither this nor the previous frame used, then all that this
                    // frame didn't use, which still keeps the glyphs of the scene being rendered
                    // and of the scenes encoded since the last frame.
                    #[cfg(feature = "text")]
                    let allocation = {
                        let mut allocation = allocation;
                        if let Some(glyph_resources) = &mut self.glyph_resources {
                            let glyph_atlas = &mut glyph_resources.glyph_atlas;
                            for frames in [glyph_atlas.config().max_entry_age, 1, 0] {
                                if allocation.is_ok() {
                                    break;
                                }
                                let mut evicted = false;
                                let image_cache = &mut self.image_cache;
                                for region in glyph_atlas.evict_unused(image_cache, frames) {
                                    evicted = true;
                                    clear(
                                        backend,
                                        AtlasId::new(region.page_index),
                                        [region.x, region.y],
                                        region.width,
                                        region.height,
                                    )?;
                                }
                                if evicted {
                                    allocation =
                                        self.image_cache.allocate(width, height, PIXMAP_PADDING);
                                }
                            }
                        }
                        allocation
                    };
                    allocation.map_err(RenderError::PixmapAtlasAllocation)?
                }
            };
            pixmap_images.entries.insert(
                key,
                PixmapImage {
                    pixmap: Arc::clone(pixmap),
                    image_id,
                    last_drawn: serial,
                },
            );
            write(backend, &self.image_cache, image_id, pixmap)?;
        }

        Ok(())
    }
}

/// The number of renders that a pixmap can go undrawn before its atlas slot is freed.
const MAX_PIXMAP_AGE: u64 = 64;

/// Transparent padding around each pixmap in the atlas, so that bilinear sampling at its edges
/// doesn't read neighboring images.
///
/// The padding is never written, so `clear` and `write` only need to cover the pixmap itself
/// to keep it transparent.
const PIXMAP_PADDING: u16 = 1;

/// The image atlas slots of the pixmaps drawn by rendered scenes.
#[derive(Debug, Default)]
pub(crate) struct PixmapImages {
    /// Entries keyed by the address of their pixmap.
    entries: HashMap<usize, PixmapImage>,
    /// The number of scenes whose pixmaps were uploaded.
    serial: u64,
}

impl PixmapImages {
    fn key(pixmap: &Arc<Pixmap>) -> usize {
        Arc::as_ptr(pixmap) as usize
    }

    pub(crate) fn image_id(&self, pixmap: &Arc<Pixmap>) -> Option<ImageId> {
        self.entries
            .get(&Self::key(pixmap))
            .map(|entry| entry.image_id)
    }

    /// Clear and free the atlas slots of the entries matching `predicate`.
    fn evict<T, E>(
        &mut self,
        image_cache: &mut ImageCache,
        backend: &mut T,
        clear: &mut impl FnMut(&mut T, AtlasId, [u16; 2], u16, u16) -> Result<(), E>,
        mut predicate: impl FnMut(&PixmapImage) -> bool,
    ) -> Result<(), E> {
        let evicted = self
            .entries
            .extract_if(|_, entry| predicate(entry))
            .map(|(_, entry)| entry.image_id)
            .collect::<Vec<_>>();
        for image_id in evicted {
            let image_resource = image_cache
                .deallocate(image_id)
                .expect("pixmap atlas slots are only freed here");
            clear(
                backend,
                image_resource.atlas_id,
                image_resource.offset,
                image_resource.width,
                image_resource.height,
            )?;
        }

        Ok(())
    }
}

#[derive(Debug)]
struct PixmapImage {
    /// Keeps the address of the pixmap from being reused by another one, and its pixels from
    /// changing, while it is in the atlas.
    #[expect(dead_code, reason = "only held to keep the pixmap alive")]
    pixmap: Arc<Pixmap>,
    image_id: ImageId,
    /// The serial of the last scene that drew the pixmap.
    last_drawn: u64,
}

#[cfg(all(test, feature = "full_image_support"))]
mod tests {
    use super::{MAX_PIXMAP_AGE, PIXMAP_PADDING, Resources};
    use crate::{RenderError, Scene};
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use vello_common::draw::FillDraw;
    use vello_common::kurbo::Rect;
    use vello_common::multi_atlas::{AtlasConfig, AtlasError, AtlasId};
    use vello_common::paint::{Image, ImageId, ImageSource};
    use vello_common::peniko::ImageSampler;
    use vello_common::pixmap::Pixmap;

    #[derive(Debug, Default)]
    struct Uploads {
        writes: Vec<ImageId>,
        clears: Vec<(AtlasId, [u16; 2], u16, u16)>,
    }

    fn resources(atlas_size: (u16, u16)) -> Resources {
        Resources::new(
            AtlasConfig {
                atlas_size,
                max_atlases: 1,
                ..AtlasConfig::default()
            },
            #[cfg(feature = "text")]
            crate::HintCacheConfig::default(),
        )
    }

    fn scene_drawing(pixmaps: &[&Arc<Pixmap>]) -> Scene {
        let mut scene = Scene::new(10, 10);
        for pixmap in pixmaps {
            let image = Image {
                image: ImageSource::Pixmap(Arc::clone(pixmap)),
                sampler: ImageSampler::default(),
            };
            scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 10.0, 10.0), &image));
        }
        scene
    }

    fn upload(
        resources: &mut Resources,
        scene: &Scene,
        uploads: &mut Uploads,
    ) -> Result<(), RenderError> {
        resources.upload_pixmaps(
            uploads,
            &scene.encoded_paints,
            |uploads, atlas_id, offset, width, height| {
                uploads.clears.push((atlas_id, offset, width, height));
                Ok(())
            },
            |uploads, _, image_id, _| {
                uploads.writes.push(image_id);
                Ok(())
            },
        )
    }

    /// Encode a scene that draws a cached glyph, and write the glyph into the atlas as a render
    /// does before it uploads the scene's pixmaps. Returns the scene and the glyph's image id.
    #[cfg(feature = "text")]
    fn scene_drawing_a_glyph(resources: &mut Resources, font_size: f32) -> (Scene, ImageId) {
        use core::convert::Infallible;
        use glifo::Glyph;
        use vello_common::encode::EncodedPaint;
        use vello_common::kurbo::Affine;
        use vello_common::peniko::color::palette::css::BLACK;
        use vello_common::peniko::{Blob, FontData};

        const ROBOTO_FONT: &[u8] = include_bytes!("../../assets/roboto/Roboto-Regular.ttf");

        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let glyph = Glyph {
            id: 44,
            x: 0.0,
            y: 10.0,
        };
        let mut scene = Scene::new(10, 10);
        scene
            .glyph_run(resources, &font, BLACK, Affine::IDENTITY)
            .font_size(font_size)
            .atlas_cache(true)
            .fill_glyphs(core::iter::once(glyph))
            .unwrap();
        resources
            .before_render(
                &mut (),
                |_, _, _, _, _| Ok::<_, Infallible>(()),
                |_, _, _, _, _| Ok(()),
            )
            .unwrap();
        let image_id = scene
            .encoded_paints
            .iter()
            .find_map(|paint| match paint {
                EncodedPaint::Image(image) => match image.source {
                    ImageSource::Atlas(image_id) => Some(image_id),
                    _ => None,
                },
                _ => None,
            })
            .unwrap();
        (scene, image_id)
    }

    /// Run the glyph cache maintenance that ends a render.
    #[cfg(feature = "text")]
    fn age_glyphs(resources: &mut Resources) {
        let glyph_resources = resources.glyph_resources.as_mut().unwrap();
        glyph_resources.maintain(&mut resources.image_cache);
    }

    #[cfg(feature = "text")]
    #[test]
    fn scene_drawing_a_glyph_whose_slot_now_holds_a_pixmap_fails() {
        let mut resources = resources((64, 64));
        let (glyph_scene, glyph_id) = scene_drawing_a_glyph(&mut resources, 10.0);
        let mut uploads = Uploads::default();
        upload(&mut resources, &glyph_scene, &mut uploads).unwrap();
        // Renders that don't draw the glyph, until it is evicted.
        let config = glifo::GlyphCacheConfig::default();
        for _ in 0..2 * (config.max_entry_age + config.eviction_frequency) {
            age_glyphs(&mut resources);
        }
        let pixmap = Arc::new(Pixmap::new(4, 4));
        upload(&mut resources, &scene_drawing(&[&pixmap]), &mut uploads).unwrap();
        assert_eq!(resources.pixmap_images.image_id(&pixmap), Some(glyph_id));

        let result = upload(&mut resources, &glyph_scene, &mut uploads);

        assert!(matches!(result, Err(RenderError::MissingAtlasEntry(id)) if id == glyph_id));
    }

    #[cfg(feature = "text")]
    #[test]
    fn pixmaps_age_in_renders_that_fail_on_a_glyph_that_is_no_longer_cached() {
        let mut resources = resources((64, 64));
        let (glyph_scene, _) = scene_drawing_a_glyph(&mut resources, 10.0);
        let mut uploads = Uploads::default();
        upload(&mut resources, &glyph_scene, &mut uploads).unwrap();
        let config = glifo::GlyphCacheConfig::default();
        for _ in 0..2 * (config.max_entry_age + config.eviction_frequency) {
            age_glyphs(&mut resources);
        }
        let pixmap = Arc::new(Pixmap::new(4, 4));
        upload(&mut resources, &scene_drawing(&[&pixmap]), &mut uploads).unwrap();
        let slot = resources
            .image_cache
            .get(resources.pixmap_images.image_id(&pixmap).unwrap())
            .unwrap();
        let pixmap_region = (slot.atlas_id, slot.offset, 4, 4);

        for _ in 0..=MAX_PIXMAP_AGE {
            let result = upload(&mut resources, &glyph_scene, &mut uploads);
            assert!(matches!(result, Err(RenderError::MissingAtlasEntry(_))));
        }

        assert_eq!(uploads.clears, [pixmap_region]);
        assert!(resources.pixmap_images.image_id(&pixmap).is_none());
    }

    #[test]
    fn pixmap_is_uploaded_once_while_it_is_drawn() {
        let mut resources = resources((64, 64));
        let pixmap = Arc::new(Pixmap::new(4, 4));
        let scene = scene_drawing(&[&pixmap, &pixmap]);
        let mut uploads = Uploads::default();

        upload(&mut resources, &scene, &mut uploads).unwrap();
        upload(&mut resources, &scene, &mut uploads).unwrap();

        let image_id = resources.pixmap_images.image_id(&pixmap).unwrap();
        assert_eq!(uploads.writes, [image_id]);
        assert!(uploads.clears.is_empty());
    }

    #[test]
    fn pixmap_is_surrounded_by_padding() {
        let mut resources = resources((64, 64));
        let pixmap = Arc::new(Pixmap::new(4, 4));

        upload(
            &mut resources,
            &scene_drawing(&[&pixmap]),
            &mut Uploads::default(),
        )
        .unwrap();

        let image_id = resources.pixmap_images.image_id(&pixmap).unwrap();
        let slot = resources.image_cache.get(image_id).unwrap();
        assert_eq!(slot.padding, PIXMAP_PADDING);
        assert!(slot.offset.iter().all(|&offset| offset >= PIXMAP_PADDING));
    }

    #[test]
    fn pixmaps_stay_in_the_atlas_while_other_scenes_are_rendered() {
        let mut resources = resources((64, 64));
        let a = Arc::new(Pixmap::new(4, 4));
        let b = Arc::new(Pixmap::new(4, 4));
        let thumbnail = Arc::new(Pixmap::new(4, 4));
        let main_scene = scene_drawing(&[&a, &b]);
        let thumbnail_scene = scene_drawing(&[&thumbnail]);
        let mut uploads = Uploads::default();

        for scene in [&main_scene, &thumbnail_scene, &main_scene, &thumbnail_scene] {
            upload(&mut resources, scene, &mut uploads).unwrap();
        }

        let image_id = |pixmap| resources.pixmap_images.image_id(pixmap).unwrap();
        assert_eq!(
            uploads.writes,
            [image_id(&a), image_id(&b), image_id(&thumbnail)]
        );
        assert!(uploads.clears.is_empty());
    }

    #[test]
    fn slot_of_pixmap_that_is_not_drawn_for_too_long_is_cleared_and_freed() {
        let mut resources = resources((64, 64));
        let undrawn = Arc::new(Pixmap::new(4, 3));
        let drawn = Arc::new(Pixmap::new(2, 2));
        let mut uploads = Uploads::default();

        upload(
            &mut resources,
            &scene_drawing(&[&undrawn, &drawn]),
            &mut uploads,
        )
        .unwrap();
        let undrawn_id = resources.pixmap_images.image_id(&undrawn).unwrap();
        let undrawn_slot = resources.image_cache.get(undrawn_id).unwrap();
        let undrawn_region = (undrawn_slot.atlas_id, undrawn_slot.offset, 4, 3);
        for _ in 0..MAX_PIXMAP_AGE {
            upload(&mut resources, &scene_drawing(&[&drawn]), &mut uploads).unwrap();
        }
        assert!(uploads.clears.is_empty());
        assert_eq!(resources.pixmap_images.image_id(&undrawn), Some(undrawn_id));

        upload(&mut resources, &scene_drawing(&[&drawn]), &mut uploads).unwrap();

        assert_eq!(uploads.clears, [undrawn_region]);
        assert!(resources.image_cache.get(undrawn_id).is_none());
        assert!(resources.pixmap_images.image_id(&undrawn).is_none());
        assert!(resources.pixmap_images.image_id(&drawn).is_some());
    }

    #[test]
    fn pixmaps_not_drawn_by_the_scene_are_evicted_when_the_atlas_is_full() {
        let mut resources = resources((16, 16));
        let old = Arc::new(Pixmap::new(14, 14));
        let new = Arc::new(Pixmap::new(14, 14));
        let mut uploads = Uploads::default();

        upload(&mut resources, &scene_drawing(&[&old]), &mut uploads).unwrap();
        let old_slot = resources
            .image_cache
            .get(resources.pixmap_images.image_id(&old).unwrap())
            .unwrap();
        let old_region = (old_slot.atlas_id, old_slot.offset, 14, 14);
        upload(&mut resources, &scene_drawing(&[&new]), &mut uploads).unwrap();

        assert_eq!(uploads.clears, [old_region]);
        assert_eq!(uploads.writes.len(), 2);
        assert!(resources.pixmap_images.image_id(&old).is_none());
        assert!(resources.pixmap_images.image_id(&new).is_some());
    }

    #[test]
    fn pixmaps_drawn_by_the_scene_are_not_evicted_when_the_atlas_is_full() {
        let mut resources = resources((16, 16));
        let first = Arc::new(Pixmap::new(14, 6));
        let second = Arc::new(Pixmap::new(14, 14));
        let mut uploads = Uploads::default();

        let result = upload(
            &mut resources,
            &scene_drawing(&[&first, &second]),
            &mut uploads,
        );

        assert!(matches!(result, Err(RenderError::PixmapAtlasAllocation(_))));
        assert!(uploads.clears.is_empty());
        assert!(resources.pixmap_images.image_id(&first).is_some());
    }

    /// The padded atlas region of the cached glyph in the slot `image_id`, which its eviction
    /// clears.
    #[cfg(feature = "text")]
    fn glyph_region(resources: &Resources, image_id: ImageId) -> (AtlasId, [u16; 2], u16, u16) {
        let slot = resources.image_cache.get(image_id).unwrap();
        (slot.atlas_id, slot.offset, slot.width, slot.height)
    }

    /// Mark the cached glyph in the slot `image_id` as used, and return whether there is one.
    #[cfg(feature = "text")]
    fn mark_glyph_used(resources: &mut Resources, image_id: ImageId) -> bool {
        let glyph_resources = resources.glyph_resources.as_mut().unwrap();
        glyph_resources.glyph_atlas.mark_used(image_id)
    }

    /// A pixmap that doesn't fit into a 64×64 atlas page beside a glyph drawn at 60 pixels.
    #[cfg(feature = "text")]
    fn large_pixmap() -> Arc<Pixmap> {
        Arc::new(Pixmap::new(30, 30))
    }

    #[cfg(feature = "text")]
    #[test]
    fn glyphs_not_used_since_the_last_render_are_evicted_when_the_atlas_is_full() {
        #[derive(Debug, PartialEq)]
        enum Upload {
            Clear(AtlasId, [u16; 2], u16, u16),
            Write(ImageId),
        }

        let mut resources = resources((64, 64));
        let (glyph_scene, glyph_id) = scene_drawing_a_glyph(&mut resources, 60.0);
        upload(&mut resources, &glyph_scene, &mut Uploads::default()).unwrap();
        let (atlas_id, offset, width, height) = glyph_region(&resources, glyph_id);
        age_glyphs(&mut resources);
        let pixmap = large_pixmap();
        let mut log = Vec::new();

        resources
            .upload_pixmaps(
                &mut log,
                &scene_drawing(&[&pixmap]).encoded_paints,
                |log, atlas_id, offset, width, height| {
                    log.push(Upload::Clear(atlas_id, offset, width, height));
                    Ok::<(), RenderError>(())
                },
                |log, _, image_id, _| {
                    log.push(Upload::Write(image_id));
                    Ok(())
                },
            )
            .unwrap();

        // The glyph's region is cleared before the pixmap is written into the space it freed.
        let pixmap_id = resources.pixmap_images.image_id(&pixmap).unwrap();
        assert_eq!(
            log,
            [
                Upload::Clear(atlas_id, offset, width, height),
                Upload::Write(pixmap_id),
            ]
        );
        assert!(!mark_glyph_used(&mut resources, glyph_id));
    }

    #[cfg(feature = "text")]
    #[test]
    fn glyphs_drawn_by_the_scene_are_not_evicted_when_the_atlas_is_full() {
        let mut resources = resources((64, 64));
        let (mut scene, glyph_id) = scene_drawing_a_glyph(&mut resources, 60.0);
        upload(&mut resources, &scene, &mut Uploads::default()).unwrap();
        age_glyphs(&mut resources);
        let image = Image {
            image: ImageSource::Pixmap(large_pixmap()),
            sampler: ImageSampler::default(),
        };
        scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 10.0, 10.0), &image));
        let mut uploads = Uploads::default();

        let result = upload(&mut resources, &scene, &mut uploads);

        assert!(matches!(result, Err(RenderError::PixmapAtlasAllocation(_))));
        assert!(uploads.clears.is_empty());
        assert!(mark_glyph_used(&mut resources, glyph_id));
    }

    #[cfg(feature = "text")]
    #[test]
    fn glyphs_cached_since_the_last_render_are_not_evicted_when_the_atlas_is_full() {
        let mut resources = resources((64, 64));
        // Encoded for a render that hasn't happened yet.
        let (_, glyph_id) = scene_drawing_a_glyph(&mut resources, 60.0);
        let mut uploads = Uploads::default();

        let result = upload(
            &mut resources,
            &scene_drawing(&[&large_pixmap()]),
            &mut uploads,
        );

        assert!(matches!(result, Err(RenderError::PixmapAtlasAllocation(_))));
        assert!(uploads.clears.is_empty());
        assert!(mark_glyph_used(&mut resources, glyph_id));
    }

    #[cfg(feature = "text")]
    #[test]
    fn least_recently_used_glyphs_are_evicted_first_when_the_atlas_is_full() {
        let max_entry_age = glifo::GlyphCacheConfig::default().max_entry_age;
        // Renders since a large and a small glyph were last used. The pixmap fits once the large
        // glyph is gone: first because age eviction is due to free it, then because neither this
        // nor the previous render used it.
        for (large_age, small_age) in [(max_entry_age + 1, 2), (2, 1)] {
            let mut resources = resources((64, 64));
            let (_, large_id) = scene_drawing_a_glyph(&mut resources, 60.0);
            let (_, small_id) = scene_drawing_a_glyph(&mut resources, 10.0);
            for age in (1..=large_age).rev() {
                if age == large_age {
                    mark_glyph_used(&mut resources, large_id);
                }
                if age == small_age {
                    mark_glyph_used(&mut resources, small_id);
                }
                age_glyphs(&mut resources);
            }

            let result = upload(
                &mut resources,
                &scene_drawing(&[&large_pixmap()]),
                &mut Uploads::default(),
            );

            assert!(result.is_ok(), "{large_age}, {small_age}: {result:?}");
            assert!(!mark_glyph_used(&mut resources, large_id));
            assert!(mark_glyph_used(&mut resources, small_id));
        }
    }

    #[cfg(feature = "text")]
    #[test]
    fn pixmap_larger_than_the_atlas_evicts_no_glyphs() {
        let too_large = Arc::new(Pixmap::new(80, 8));
        // Fits once the glyph is evicted.
        let fits = large_pixmap();
        for pixmaps in [[&fits, &too_large], [&too_large, &fits]] {
            let mut resources = resources((64, 64));
            let (glyph_scene, glyph_id) = scene_drawing_a_glyph(&mut resources, 60.0);
            upload(&mut resources, &glyph_scene, &mut Uploads::default()).unwrap();
            age_glyphs(&mut resources);
            let mut uploads = Uploads::default();

            let result = upload(&mut resources, &scene_drawing(&pixmaps), &mut uploads);

            assert!(matches!(
                result,
                Err(RenderError::PixmapAtlasAllocation(
                    AtlasError::TextureTooLarge { .. }
                ))
            ));
            assert!(uploads.clears.is_empty());
            assert!(uploads.writes.is_empty());
            assert!(mark_glyph_used(&mut resources, glyph_id));
        }
    }

    #[test]
    fn pixmap_larger_than_the_atlas_is_an_error() {
        let mut resources = resources((16, 16));
        let pixmap = Arc::new(Pixmap::new(32, 8));

        let result = upload(
            &mut resources,
            &scene_drawing(&[&pixmap]),
            &mut Uploads::default(),
        );

        assert!(matches!(result, Err(RenderError::PixmapAtlasAllocation(_))));
    }
}
