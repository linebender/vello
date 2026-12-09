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
use vello_common::multi_atlas::{AtlasConfig, AtlasId};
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

    /// Make the pixmaps drawn with `encoded_paints` available in the image atlas.
    ///
    /// Pixmaps that are already in the atlas are not uploaded again. The atlas slots of pixmaps
    /// that are not drawn are cleared with `clear` and freed, so the commands of the previous
    /// render must have been submitted already.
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

        let entries = &mut self.pixmap_images.entries;
        if !entries.is_empty() {
            for entry in entries.values_mut() {
                entry.drawn = false;
            }
            for pixmap in drawn_pixmaps.clone() {
                if let Some(entry) = entries.get_mut(&PixmapImages::key(pixmap)) {
                    entry.drawn = true;
                }
            }
            let undrawn = entries
                .extract_if(|_, entry| !entry.drawn)
                .map(|(_, entry)| entry.image_id)
                .collect::<Vec<_>>();
            for image_id in undrawn {
                let image_resource = self
                    .image_cache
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
        }

        for pixmap in drawn_pixmaps {
            let key = PixmapImages::key(pixmap);
            if entries.contains_key(&key) {
                continue;
            }
            let image_id = self
                .image_cache
                // Without padding, the slot is exactly the region that `clear` and `write` cover.
                .allocate(pixmap.width(), pixmap.height(), 0)
                .map_err(RenderError::PixmapAtlasAllocation)?;
            entries.insert(
                key,
                PixmapImage {
                    pixmap: Arc::clone(pixmap),
                    image_id,
                    drawn: true,
                },
            );
            write(backend, &self.image_cache, image_id, pixmap)?;
        }

        Ok(())
    }
}

/// The image atlas slots of the pixmaps drawn by rendered scenes.
#[derive(Debug, Default)]
pub(crate) struct PixmapImages {
    /// Entries keyed by the address of their pixmap.
    entries: HashMap<usize, PixmapImage>,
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
}

#[derive(Debug)]
struct PixmapImage {
    /// Keeps the address of the pixmap from being reused by another one, and its pixels from
    /// changing, while it is in the atlas.
    #[expect(dead_code, reason = "only held to keep the pixmap alive")]
    pixmap: Arc<Pixmap>,
    image_id: ImageId,
    /// Whether the scene being rendered draws the pixmap.
    drawn: bool,
}

#[cfg(all(test, feature = "full_image_support"))]
mod tests {
    use super::Resources;
    use crate::{RenderError, Scene};
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use vello_common::kurbo::Rect;
    use vello_common::multi_atlas::{AtlasConfig, AtlasId};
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
                ..AtlasConfig::default()
            },
            #[cfg(feature = "text")]
            crate::HintCacheConfig::default(),
        )
    }

    fn scene_drawing(pixmaps: &[&Arc<Pixmap>]) -> Scene {
        let mut scene = Scene::new(10, 10);
        for pixmap in pixmaps {
            scene.set_paint(Image {
                image: ImageSource::Pixmap(Arc::clone(pixmap)),
                sampler: ImageSampler::default(),
            });
            scene.fill_rect(&Rect::new(0.0, 0.0, 10.0, 10.0));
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
    fn slot_of_pixmap_that_is_no_longer_drawn_is_cleared_and_freed() {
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
        upload(&mut resources, &scene_drawing(&[&drawn]), &mut uploads).unwrap();

        assert_eq!(uploads.clears, [undrawn_region]);
        assert!(resources.image_cache.get(undrawn_id).is_none());
        assert!(resources.pixmap_images.image_id(&undrawn).is_none());
        assert!(resources.pixmap_images.image_id(&drawn).is_some());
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
