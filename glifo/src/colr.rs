// Copyright 2025 the Vello Authors and the Parley Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Drawing COLR glyphs.

use crate::color::Srgb;
use crate::color::{AlphaColor, DynamicColor};
use crate::glyph::{
    CachedOutline, FontEmbolden, FontInfo, GlyphColr, OutlineCacheSession, VarLookupKey,
};
use crate::interface::DrawSink;
use crate::kurbo::{Affine, Point, Rect};
use crate::peniko::{self, BlendMode, ColorStops, Compose, Extend, Gradient, Mix};
use crate::util::FloatExt;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Debug;
use core::iter;
#[cfg(not(feature = "std"))]
use core_maths::CoreFloat as _;
use peniko::{LinearGradientPosition, RadialGradientPosition, SweepGradientPosition};
use skrifa::color::{Brush, ColorPainter, ColorStop, CompositeMode, Transform};
use skrifa::instance::LocationRef;
use skrifa::outline::OutlineGlyphCollection;
use skrifa::raw::TableProvider;
use skrifa::raw::types::BoundingBox;
use skrifa::{FontRef, GlyphId, MetadataProvider};
use smallvec::SmallVec;
use vello_common::draw::{Clip, FillDraw};
use vello_common::paint::Paint;

/// An abstraction for painting COLR glyphs.
pub(crate) struct ColrPainter<'a, 'b> {
    transforms: Vec<Affine>,
    colr_glyph: &'a GlyphColr<'a>,
    outline_glyphs: OutlineGlyphCollection<'a>,
    outline_cache: &'a mut OutlineCacheSession<'b>,
    context_color: AlphaColor<Srgb>,
    transform: Affine,
    painter: &'a mut dyn DrawSink,
    stack: Vec<ColrStackEntry>,
    skip_blend_layers: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColrStackEntry {
    Clip,
    Layer,
}

impl Debug for ColrPainter<'_, '_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ColrPainter()").finish()
    }
}

impl<'a, 'b> ColrPainter<'a, 'b> {
    /// Create a new COLR painter.
    pub(crate) fn new(
        colr_glyph: &'a GlyphColr<'a>,
        context_color: AlphaColor<Srgb>,
        transform: Affine,
        painter: &'a mut dyn DrawSink,
        outline_cache: &'a mut OutlineCacheSession<'b>,
    ) -> Self {
        Self {
            transforms: vec![colr_glyph.draw_transform],
            colr_glyph,
            outline_glyphs: colr_glyph.font_ref.outline_glyphs(),
            outline_cache,
            context_color,
            transform,
            painter,
            stack: Vec::new(),
            // In case the emoji doesn't use non-default blending, we can ignore layers
            // completely and use src-over compositing throughout.
            skip_blend_layers: !colr_glyph.has_non_default_blend,
        }
    }

    /// Paint the underlying glyph.
    pub(crate) fn paint(&mut self) {
        let skrifa_glyph = self.colr_glyph.skrifa_glyph.clone();
        let location_ref = self.colr_glyph.location;
        // Ignore errors for now.
        let _ = skrifa_glyph.paint(location_ref, self);

        // In certain malformed fonts (i.e. if there is a cycle), skrifa will not
        // ensure that the push/pop count is the same, so we pop the remaining ones here.
        while let Some(entry) = self.stack.pop() {
            match entry {
                ColrStackEntry::Clip => self.painter.pop_clip(),
                ColrStackEntry::Layer => self.painter.pop_layer(),
            }
        }
    }

    fn cur_transform(&self) -> Affine {
        self.transforms.last().copied().unwrap_or_default()
    }

    fn get_outline(&mut self, glyph_id: GlyphId) -> Option<CachedOutline<'_>> {
        let outline_glyph = self.outline_glyphs.get(glyph_id)?;

        Some(self.outline_cache.get_or_insert(
            glyph_id.to_u32(),
            self.colr_glyph.font_info,
            self.colr_glyph.font_info.upem,
            FontEmbolden::default(),
            VarLookupKey::new(self.colr_glyph.location.coords()),
            &outline_glyph,
            None,
        ))
    }

    fn palette_index_to_color(&self, palette_index: u16, alpha: f32) -> Option<AlphaColor<Srgb>> {
        if palette_index != u16::MAX {
            let color = self
                .colr_glyph
                .font_ref
                .cpal()
                .ok()?
                .color_records_array()?
                .ok()?[palette_index as usize];

            Some(
                AlphaColor::from_rgba8(color.red, color.green, color.blue, color.alpha)
                    .multiply_alpha(alpha),
            )
        } else {
            Some(self.context_color.multiply_alpha(alpha))
        }
    }

    fn convert_stops(&self, stops: &[ColorStop]) -> ColorStops {
        let mut stops = stops
            .iter()
            .map(|s| {
                let color = self
                    .palette_index_to_color(s.palette_index, s.alpha)
                    .unwrap_or(AlphaColor::BLACK);

                peniko::ColorStop {
                    offset: s.offset,
                    color: DynamicColor::from_alpha_color(color),
                }
            })
            .collect::<SmallVec<[peniko::ColorStop; 4]>>();

        // Pad stops if necessary, since vello requires offsets
        // to start at 0.0 and end at 1.0.
        let first_stop = stops[0];
        let last_stop = *stops.last().unwrap();

        if first_stop.offset != 0.0 {
            let mut new_stop = first_stop;
            new_stop.offset = 0.0;
            stops.insert(0, new_stop);
        }

        if last_stop.offset != 1.0 {
            let mut new_stop = last_stop;
            new_stop.offset = 1.0;
            stops.push(new_stop);
        }

        // The COLR spec has the very specific requirement that if there are multiple stops with the
        // offset 1.0, only the last one should be used. We abstract this away by removing all such
        // superfluous stops.
        while let Some(stop) = stops.get(stops.len() - 2).map(|s| s.offset) {
            if (stop - 1.0).is_nearly_zero() {
                stops.remove(stops.len() - 2);
            } else {
                break;
            }
        }

        ColorStops(stops)
    }

    fn fill_solid(&mut self, rect: &Rect, color: AlphaColor<Srgb>) {
        self.fill_with_paint(rect, color.into(), Affine::IDENTITY);
    }

    fn fill_gradient(&mut self, rect: &Rect, gradient: Gradient, paint_transform: Affine) {
        self.fill_with_paint(rect, gradient.into(), paint_transform);
    }

    fn fill_with_paint(
        &mut self,
        rect: &Rect,
        brush: vello_common::paint::Brush,
        paint_transform: Affine,
    ) {
        let paint = Paint::new(brush).with_transform(paint_transform);
        self.painter
            .fill(FillDraw::new(rect, &paint).with_transform(self.transform));
    }

    fn clip_transform(&self) -> Affine {
        self.transform * self.cur_transform()
    }

    fn pop_stack_entry(&mut self, expected: ColrStackEntry) -> bool {
        // This should only be false for malformed fonts. Assuming that our
        // implementation is correct, this shouldn't ever be reached for valid fonts.
        #[cfg(test)]
        assert_eq!(
            self.stack.last().copied(),
            Some(expected),
            "assertion should always be true for valid fonts"
        );

        if self.stack.last().copied() == Some(expected) {
            self.stack.pop();

            true
        } else {
            false
        }
    }
}

pub(crate) struct ColrGlyphInfo {
    /// A conservative bounding box of the glyph.
    ///
    /// Is `None` in case the glyph is empty (i.e. doesn't contain any drawable content).
    pub(crate) bbox: Option<Rect>,
    /// Whether the glyph uses any non-default blending.
    pub(crate) has_non_default_blend: bool,
}

pub(crate) fn get_colr_info<'a, 'b>(
    font_ref: &'a FontRef<'a>,
    color_glyph: &skrifa::color::ColorGlyph<'a>,
    location: LocationRef<'a>,
    outline_cache: &'a mut OutlineCacheSession<'b>,
    font_info: FontInfo,
) -> ColrGlyphInfo {
    let mut extractor = GlyphInfoExtractor::new(font_ref, location, outline_cache, font_info);
    let _ = color_glyph.paint(location, &mut extractor);
    extractor.finish()
}

struct GlyphInfoExtractor<'a, 'b> {
    transforms: Vec<Affine>,
    clip_stack: Vec<Rect>,
    coarse_bbox: Option<Rect>,
    has_non_default_blend: bool,
    outline_glyphs: OutlineGlyphCollection<'a>,
    outline_cache: &'a mut OutlineCacheSession<'b>,
    location: LocationRef<'a>,
    font_info: FontInfo,
}

impl<'a, 'b> GlyphInfoExtractor<'a, 'b> {
    fn new(
        font_ref: &'a FontRef<'a>,
        location: LocationRef<'a>,
        outline_cache: &'a mut OutlineCacheSession<'b>,
        font_info: FontInfo,
    ) -> Self {
        Self {
            transforms: vec![Affine::IDENTITY],
            clip_stack: Vec::new(),
            coarse_bbox: None,
            has_non_default_blend: false,
            outline_glyphs: font_ref.outline_glyphs(),
            outline_cache,
            location,
            font_info,
        }
    }

    fn cur_transform(&self) -> Affine {
        self.transforms.last().copied().unwrap_or_default()
    }

    fn push_clip_bbox(&mut self, clip_bbox: Rect) {
        let active = self
            .clip_stack
            .last()
            .copied()
            .map_or(clip_bbox, |parent| parent.intersect(clip_bbox));
        self.coarse_bbox = Some(
            self.coarse_bbox
                .map_or(active, |coarse_bbox| coarse_bbox.union(active)),
        );
        self.clip_stack.push(active);
    }

    fn transform_rect(&self, rect: Rect) -> Rect {
        self.cur_transform().transform_rect_bbox(rect)
    }

    fn get_outline(&mut self, glyph_id: GlyphId) -> Option<CachedOutline<'_>> {
        let outline_glyph = self.outline_glyphs.get(glyph_id)?;

        Some(self.outline_cache.get_or_insert(
            glyph_id.to_u32(),
            self.font_info,
            self.font_info.upem,
            FontEmbolden::default(),
            VarLookupKey::new(self.location.coords()),
            &outline_glyph,
            None,
        ))
    }

    fn finish(self) -> ColrGlyphInfo {
        ColrGlyphInfo {
            bbox: self.coarse_bbox,
            has_non_default_blend: self.has_non_default_blend,
        }
    }
}

impl ColorPainter for ColrPainter<'_, '_> {
    fn push_transform(&mut self, t: Transform) {
        self.transforms
            .push(self.cur_transform() * convert_affine(t));
    }

    fn pop_transform(&mut self) {
        self.transforms.pop();
    }

    fn push_clip_glyph(&mut self, glyph_id: GlyphId) {
        let outline = {
            let Some(outline) = self.get_outline(glyph_id) else {
                return;
            };
            Arc::clone(outline.path)
        };

        let transform = self.clip_transform();
        self.painter.push_clip(Clip::new(&*outline), transform);
        self.stack.push(ColrStackEntry::Clip);
    }

    fn push_clip_box(&mut self, clip_box: BoundingBox<f32>) {
        let transform = self.clip_transform();
        self.painter
            .push_clip(Clip::new(convert_bounding_box(clip_box)), transform);
        self.stack.push(ColrStackEntry::Clip);
    }

    fn pop_clip(&mut self) {
        if self.pop_stack_entry(ColrStackEntry::Clip) {
            self.painter.pop_clip();
        }
    }

    fn fill(&mut self, brush: Brush<'_>) {
        // Ceil so that we don't apply unnecessary anti-aliasing in case the
        // glyph area is at a sub-pixel position.
        let fill_rect = &self.colr_glyph.area.ceil();

        match brush {
            Brush::Solid {
                palette_index,
                alpha,
            } => {
                let color = self
                    .palette_index_to_color(palette_index, alpha)
                    .unwrap_or(AlphaColor::BLACK);

                self.fill_solid(fill_rect, color);
            }
            Brush::LinearGradient {
                p0,
                p1,
                color_stops,
                extend,
            } => {
                let p0 = convert_point(p0);
                let p1 = convert_point(p1);
                let extend = convert_extend(extend);
                let stops = self.convert_stops(color_stops);

                if stops.len() == 1 {
                    self.fill_solid(fill_rect, stops[0].color.to_alpha_color());
                } else {
                    let grad = Gradient {
                        kind: LinearGradientPosition { start: p0, end: p1 }.into(),
                        stops,
                        extend,
                        ..Default::default()
                    };
                    self.fill_gradient(fill_rect, grad, self.cur_transform());
                }
            }
            Brush::RadialGradient {
                c0,
                r0,
                c1,
                r1,
                color_stops,
                extend,
            } => {
                let p0 = convert_point(c0);
                let p1 = convert_point(c1);
                let extend = convert_extend(extend);
                let stops = self.convert_stops(color_stops);

                if stops.len() == 1 {
                    self.fill_solid(fill_rect, stops[0].color.to_alpha_color());

                    return;
                }

                let position = RadialGradientPosition {
                    start_center: p0,
                    start_radius: r0,
                    end_center: p1,
                    end_radius: r1,
                };
                let Some((position, stops)) = remove_negative_radii(position, stops, extend) else {
                    return;
                };

                let grad = Gradient {
                    kind: position.into(),
                    stops,
                    extend,
                    ..Default::default()
                };

                self.fill_gradient(fill_rect, grad, self.cur_transform());
            }
            Brush::SweepGradient {
                c0,
                start_angle,
                mut end_angle,
                color_stops,
                extend,
            } => {
                let p0 = convert_point(c0);
                let extend = convert_extend(extend);
                let stops = self.convert_stops(color_stops);

                if stops.len() == 1 {
                    self.fill_solid(fill_rect, stops[0].color.to_alpha_color());

                    return;
                }

                if start_angle == end_angle {
                    match extend {
                        Extend::Pad => {
                            // Vello doesn't accept sweep gradient with same start and end
                            // angle, so add an artificial, small offset.
                            end_angle += 0.01;
                        }
                        _ => {
                            // Cannot be reached,
                            // see https://github.com/googlefonts/fontations/issues/1017.
                            unreachable!()
                        }
                    }
                }

                // We need to invert the direction of the gradient to bridge the gap between
                // peniko and COLR.
                let grad = Gradient {
                    kind: SweepGradientPosition {
                        center: Point::new(p0.x, -p0.y),
                        start_angle: start_angle.to_radians(),
                        end_angle: end_angle.to_radians(),
                    }
                    .into(),
                    stops,
                    extend,
                    ..Default::default()
                };

                let paint_transform = self.cur_transform() * Affine::scale_non_uniform(1.0, -1.0);

                self.fill_gradient(fill_rect, grad, paint_transform);
            }
        };
    }

    fn push_layer(&mut self, composite_mode: CompositeMode) {
        let blend_mode = convert_composite_mode(composite_mode);

        if !self.skip_blend_layers {
            self.painter.push_layer(blend_mode);
            self.stack.push(ColrStackEntry::Layer);
        }
    }

    fn pop_layer(&mut self) {
        if !self.skip_blend_layers && self.pop_stack_entry(ColrStackEntry::Layer) {
            self.painter.pop_layer();
        }
    }
}

impl ColorPainter for GlyphInfoExtractor<'_, '_> {
    fn push_transform(&mut self, t: Transform) {
        self.transforms
            .push(self.cur_transform() * convert_affine(t));
    }

    fn pop_transform(&mut self) {
        self.transforms.pop();
    }

    fn push_clip_glyph(&mut self, glyph_id: GlyphId) {
        let outline_bbox = {
            let Some(outline) = self.get_outline(glyph_id) else {
                return;
            };
            outline.bbox
        };

        self.push_clip_bbox(self.transform_rect(outline_bbox));
    }

    fn push_clip_box(&mut self, clip_box: BoundingBox<f32>) {
        self.push_clip_bbox(self.transform_rect(convert_bounding_box(clip_box)));
    }

    fn pop_clip(&mut self) {
        self.clip_stack.pop();
    }

    fn fill(&mut self, _brush: Brush<'_>) {}

    fn push_layer(&mut self, composite_mode: CompositeMode) {
        self.has_non_default_blend |=
            convert_composite_mode(composite_mode) != BlendMode::default();
    }

    fn pop_layer(&mut self) {}
}

/// Rewrite a radial gradient so that neither of its radii is negative.
///
/// Skrifa normalizes the color line to `0.0..=1.0`, which can move the start or end circle past
/// the tip, i.e. the position on the color line where the radius is zero. Nothing is painted
/// beyond the tip, but Vello doesn't accept negative radii.
///
/// Instead of `0.0..=1.0`, the returned gradient covers another section of length 1 of the same
/// color line, on the side of the tip where the radius is positive.
///
/// Returns `None` if the radius is negative everywhere, in which case nothing should be painted.
fn remove_negative_radii(
    position: RadialGradientPosition,
    stops: ColorStops,
    extend: Extend,
) -> Option<(RadialGradientPosition, ColorStops)> {
    let RadialGradientPosition {
        start_center: c0,
        start_radius: r0,
        end_center: c1,
        end_radius: r1,
    } = position;

    if r0 >= 0.0 && r1 >= 0.0 {
        return Some((position, stops));
    }

    let d_radius = r1 - r0;

    if d_radius == 0.0 {
        return None;
    }

    let grows = d_radius > 0.0;
    let tip = -r0 / d_radius;

    let (start, stops) = match extend {
        // Cut off the color line at the tip.
        Extend::Pad => {
            let start = if grows { tip } else { tip - 1.0 };

            (start, cut_stops(&stops, tip, grows))
        }
        // The stops stay the same if we move by a multiple of the period.
        Extend::Repeat | Extend::Reflect => {
            let period = if extend == Extend::Reflect { 2.0 } else { 1.0 };
            let start = if grows {
                (tip / period).ceil() * period
            } else {
                ((tip - 1.0) / period).floor() * period
            };

            (start, stops)
        }
    };

    let center_at = |t: f32| c0.lerp(c1, f64::from(t));
    // The radius at the tip might not be exactly zero due to rounding.
    let radius_at = |t: f32| (r0 + d_radius * t).max(0.0);

    Some((
        RadialGradientPosition {
            start_center: center_at(start),
            start_radius: radius_at(start),
            end_center: center_at(start + 1.0),
            end_radius: radius_at(start + 1.0),
        },
        stops,
    ))
}

/// Return the stops for the section of a padded color line that starts at `tip` if the radius
/// `grows`, and ends at `tip` otherwise. The section has a length of 1.
fn cut_stops(stops: &[peniko::ColorStop], tip: f32, grows: bool) -> ColorStops {
    let split = stops.partition_point(|s| s.offset < tip || (grows && s.offset == tip));
    let left = stops[split.saturating_sub(1)];
    let right = stops[split.min(stops.len() - 1)];

    let tip_color = if left.offset == right.offset {
        left.color
    } else {
        let t = (tip - left.offset) / (right.offset - left.offset);
        let left = left.color.to_alpha_color::<Srgb>();
        let right = right.color.to_alpha_color::<Srgb>();

        DynamicColor::from_alpha_color(left.lerp_rect(right, t))
    };

    let (start, first, kept, last) = if grows {
        (
            tip,
            tip_color,
            &stops[split..],
            stops[stops.len() - 1].color,
        )
    } else {
        (tip - 1.0, stops[0].color, &stops[..split], tip_color)
    };

    let stop = |offset, color| peniko::ColorStop { offset, color };

    ColorStops(
        iter::once(stop(0.0, first))
            .chain(
                kept.iter()
                    .map(|s| stop((s.offset - start).clamp(0.0, 1.0), s.color)),
            )
            .chain(iter::once(stop(1.0, last)))
            .collect(),
    )
}

fn convert_composite_mode(composite_mode: CompositeMode) -> BlendMode {
    match composite_mode {
        CompositeMode::Clear => BlendMode::new(Mix::Normal, Compose::Clear),
        CompositeMode::Src => BlendMode::new(Mix::Normal, Compose::Copy),
        CompositeMode::Dest => BlendMode::new(Mix::Normal, Compose::Dest),
        CompositeMode::SrcOver => BlendMode::new(Mix::Normal, Compose::SrcOver),
        CompositeMode::DestOver => BlendMode::new(Mix::Normal, Compose::DestOver),
        CompositeMode::SrcIn => BlendMode::new(Mix::Normal, Compose::SrcIn),
        CompositeMode::DestIn => BlendMode::new(Mix::Normal, Compose::DestIn),
        CompositeMode::SrcOut => BlendMode::new(Mix::Normal, Compose::SrcOut),
        CompositeMode::DestOut => BlendMode::new(Mix::Normal, Compose::DestOut),
        CompositeMode::SrcAtop => BlendMode::new(Mix::Normal, Compose::SrcAtop),
        CompositeMode::DestAtop => BlendMode::new(Mix::Normal, Compose::DestAtop),
        CompositeMode::Xor => BlendMode::new(Mix::Normal, Compose::Xor),
        CompositeMode::Plus => BlendMode::new(Mix::Normal, Compose::Plus),
        CompositeMode::Screen => BlendMode::new(Mix::Screen, Compose::SrcOver),
        CompositeMode::Overlay => BlendMode::new(Mix::Overlay, Compose::SrcOver),
        CompositeMode::Darken => BlendMode::new(Mix::Darken, Compose::SrcOver),
        CompositeMode::Lighten => BlendMode::new(Mix::Lighten, Compose::SrcOver),
        CompositeMode::ColorDodge => BlendMode::new(Mix::ColorDodge, Compose::SrcOver),
        CompositeMode::ColorBurn => BlendMode::new(Mix::ColorBurn, Compose::SrcOver),
        CompositeMode::HardLight => BlendMode::new(Mix::HardLight, Compose::SrcOver),
        CompositeMode::SoftLight => BlendMode::new(Mix::SoftLight, Compose::SrcOver),
        CompositeMode::Difference => BlendMode::new(Mix::Difference, Compose::SrcOver),
        CompositeMode::Exclusion => BlendMode::new(Mix::Exclusion, Compose::SrcOver),
        CompositeMode::Multiply => BlendMode::new(Mix::Multiply, Compose::SrcOver),
        CompositeMode::HslHue => BlendMode::new(Mix::Hue, Compose::SrcOver),
        CompositeMode::HslSaturation => BlendMode::new(Mix::Saturation, Compose::SrcOver),
        CompositeMode::HslColor => BlendMode::new(Mix::Color, Compose::SrcOver),
        CompositeMode::HslLuminosity => BlendMode::new(Mix::Luminosity, Compose::SrcOver),
        CompositeMode::Unknown => BlendMode::default(),
    }
}

fn convert_affine(transform: Transform) -> Affine {
    Affine::new([
        f64::from(transform.xx),
        f64::from(transform.yx),
        f64::from(transform.xy),
        f64::from(transform.yy),
        f64::from(transform.dx),
        f64::from(transform.dy),
    ])
}

fn convert_extend(extend: skrifa::color::Extend) -> Extend {
    match extend {
        skrifa::color::Extend::Pad => Extend::Pad,
        skrifa::color::Extend::Repeat => Extend::Repeat,
        skrifa::color::Extend::Reflect => Extend::Reflect,
        skrifa::color::Extend::Unknown => Extend::Pad,
    }
}

fn convert_point(point: skrifa::raw::types::Point<f32>) -> Point {
    Point::new(f64::from(point.x), f64::from(point.y))
}

pub(crate) fn convert_bounding_box(rect: BoundingBox<f32>) -> Rect {
    Rect::new(
        f64::from(rect.x_min),
        f64::from(rect.y_min),
        f64::from(rect.x_max),
        f64::from(rect.y_max),
    )
}
