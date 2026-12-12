// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! GPU filter encoding and executable pass planning.

use crate::copy::GpuCopyInstance;
use crate::schedule::round::{FilterOp, FilterTextureRegions};
use crate::util::pack_u16_pair;
use alloc::vec::Vec;
use bytemuck::{Pod, Zeroable};
use core::ops::Range;
use vello_common::filter::color_matrix::ColorMatrix;
use vello_common::filter::drop_shadow::DropShadow;
use vello_common::filter::flood::Flood;
use vello_common::filter::gaussian_blur::{
    DecimationAxes, DecimationSizer, GaussianBlur, MAX_KERNEL_SIZE, decimation_levels,
};
use vello_common::filter::offset::Offset;
use vello_common::filter::{FilterData, PreparedFilter};
use vello_common::filter_effects::EdgeMode;
use vello_common::geometry::{RectU16, SizeU16};
use vello_common::util::{Clear, RetainVec};

/// How much transparent padding to reserve for filter layers within the image. Needed so
/// that the various shader programs can assume transparent pixels on the outside, making
/// the code significantly easier since we don't need to special-case border pixels. Since we
/// do use checked accesses for the offset filter, the bottleneck is formed by the gaussian blur
/// convolution.
///
/// Keep this in sync with `FILTER_ATLAS_PADDING` in `filter.wesl`!
#[expect(clippy::cast_possible_truncation, reason = "safe in this case")]
pub(crate) const FILTER_ATLAS_PADDING: u16 = MAX_KERNEL_SIZE as u16 / 2;

// Note: Keep these variables and struct layouts in sync with `filter.wesl`!

// Since we store in RGBA32 texture.
const BYTES_PER_TEXEL: usize = 16;
const COMPOSITE_ORIGINAL_SHIFT: u32 = 13;
const COMPOSITE_ORIGINAL_MASK: u32 = 1 << COMPOSITE_ORIGINAL_SHIFT;

const _: () = assert!(
    size_of::<GpuOffset>() == BYTES_PER_TEXEL,
    "offset filters must span one texel"
);
const _: () = assert!(
    size_of::<GpuFlood>() == BYTES_PER_TEXEL,
    "flood filters must span one texel"
);
const _: () = assert!(
    size_of::<GpuDropShadow>() == 4 * BYTES_PER_TEXEL,
    "the vertical blur pass loads four texels of drop shadows too"
);
const _: () = assert!(
    size_of::<GpuGaussianBlur>() == 4 * BYTES_PER_TEXEL,
    "gaussian blur filters must span four texels"
);
const _: () = assert!(
    size_of::<GpuColorMatrix>() == 6 * BYTES_PER_TEXEL,
    "color matrix filters must span six texels"
);

pub(crate) mod filter_type {
    pub(crate) const OFFSET: u32 = 0;
    pub(crate) const FLOOD: u32 = 1;
    pub(crate) const GAUSSIAN_BLUR: u32 = 2;
    pub(crate) const DROP_SHADOW: u32 = 3;
    pub(crate) const COLOR_MATRIX: u32 = 4;
}

pub(crate) mod edge_mode {
    pub(crate) const DUPLICATE: u32 = 0;
    pub(crate) const WRAP: u32 = 1;
    pub(crate) const MIRROR: u32 = 2;
    pub(crate) const NONE: u32 = 3;
}

pub(crate) mod pass_kind {
    pub(crate) const COPY: u32 = 0;
    pub(crate) const FLOOD: u32 = 1;
    pub(crate) const OFFSET: u32 = 2;
    pub(crate) const DOWNSCALE: u32 = 3;
    pub(crate) const BLUR_H: u32 = 4;
    pub(crate) const BLUR_V: u32 = 5;
    pub(crate) const UPSCALE: u32 = 6;
    pub(crate) const COMPOSITE_DROP_SHADOW: u32 = 7;
    pub(crate) const COLORIZE: u32 = 8;
    pub(crate) const DOWNSCALE_X: u32 = 9;
    pub(crate) const DOWNSCALE_Y: u32 = 10;
    pub(crate) const UPSCALE_X: u32 = 11;
    pub(crate) const UPSCALE_Y: u32 = 12;
    pub(crate) const COLOR_MATRIX: u32 = 13;
}

pub(crate) fn edge_mode_to_gpu(mode: EdgeMode) -> u32 {
    match mode {
        EdgeMode::Duplicate => edge_mode::DUPLICATE,
        EdgeMode::Wrap => edge_mode::WRAP,
        EdgeMode::Mirror => edge_mode::MIRROR,
        EdgeMode::None => edge_mode::NONE,
    }
}

fn pack_header(filter_type: u32) -> u32 {
    debug_assert!(filter_type <= 31, "filter_type must fit in 5 bits");

    filter_type
}

/// Packs the header of a filter that blurs, with the decimation count and the number
/// of linear taps of each axis.
const fn pack_header_with_gaussian_params(
    filter_type: u32,
    edge_mode: u32,
    n_decimations_x: u32,
    n_linear_taps_x: u32,
    n_decimations_y: u32,
    n_linear_taps_y: u32,
) -> u32 {
    debug_assert!(filter_type <= 31, "filter_type must fit in 5 bits");
    debug_assert!(edge_mode <= 3, "edge_mode must fit in 2 bits");
    debug_assert!(n_decimations_x <= 15, "n_decimations_x must fit in 4 bits");
    debug_assert!(n_linear_taps_x <= 3, "n_linear_taps_x must fit in 2 bits");
    debug_assert!(n_decimations_y <= 15, "n_decimations_y must fit in 4 bits");
    debug_assert!(n_linear_taps_y <= 3, "n_linear_taps_y must fit in 2 bits");

    filter_type
        | (edge_mode << 5)
        | (n_decimations_x << 7)
        | (n_linear_taps_x << 11)
        | (n_decimations_y << 14)
        | (n_linear_taps_y << 18)
}

const _: () = assert!(
    pack_header_with_gaussian_params(31, 3, 15, 3, 15, 3) & COMPOSITE_ORIGINAL_MASK == 0,
    "Gaussian filter parameters overlap the composite_original bit"
);

// To a large degree, the vello_gpu implementation of gaussian blur follows the one in vello_cpu.
// However, we apply a specific optimization, where instead of averaging and weighting each sample
// one after the other, we use linear sampling to sample two pixels at once, and adjust the
// weights accordingly so the gaussian blur filter is still valid. See
// https://www.rastergrid.com/blog/2010/09/efficient-gaussian-blur-with-linear-sampling/
// for more information.

/// Maximum number of linear-sampling tap pairs per side.
const MAX_TAPS_PER_SIDE: usize = (MAX_KERNEL_SIZE / 2).div_ceil(2);

/// A linear-sampling kernel derived from a discrete Gaussian kernel.
struct LinearKernel {
    /// Weight of the center tap.
    center_weight: f32,
    // Note that we only need to store one side since they are symmetrical.
    /// Merged weights for each tap pair. Only the first `n_taps` entries are valid.
    weights: [f32; MAX_TAPS_PER_SIDE],
    /// The fractional offsets for each tap pair for linear sampling. Only the first `n_taps` entries are valid.
    offsets: [f32; MAX_TAPS_PER_SIDE],
    /// The actual number of taps per side.
    n_taps: u8,
}

impl LinearKernel {
    fn new(kernel: &[f32; MAX_KERNEL_SIZE], kernel_size: u8) -> Self {
        let kernel_size = kernel_size as usize;
        let radius = kernel_size / 2;
        let center_weight = kernel[radius];

        let mut weights = [0.0_f32; MAX_TAPS_PER_SIDE];
        let mut offsets = [0.0_f32; MAX_TAPS_PER_SIDE];
        let mut n_taps = 0_u8;

        // The kernel is symmetric, so we can only process the positive side.
        let positive_side = &kernel[radius + 1..kernel_size];
        let (pairs, remainder) = positive_side.as_chunks::<2>();

        // Merge each consecutive pair into a single bilinear tap. See the
        // formulas on the website linked above.
        for (k, &[w1, w2]) in pairs.iter().enumerate() {
            let merged_weight = w1 + w2;
            let offset1 = (2 * k + 1) as f32;
            let merged_offset = if merged_weight > 0.0 {
                (w1 * offset1 + w2 * (offset1 + 1.0)) / merged_weight
            } else {
                offset1
            };
            weights[n_taps as usize] = merged_weight;
            offsets[n_taps as usize] = merged_offset;
            n_taps += 1;
        }

        // If there is a leftover tap, we sample with no fractional offset so that just
        // that single pixel is sampled fully.
        if let [leftover] = remainder {
            weights[n_taps as usize] = *leftover;
            offsets[n_taps as usize] = radius as f32;
            n_taps += 1;
        }

        Self {
            center_weight,
            weights,
            offsets,
            n_taps,
        }
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Zeroable, Pod)]
pub(crate) struct GpuOffset {
    pub header: u32,
    pub dx: f32,
    pub dy: f32,
    pub _padding: [u32; 1],
}

impl From<&Offset> for GpuOffset {
    fn from(offset: &Offset) -> Self {
        Self {
            header: pack_header(filter_type::OFFSET),
            dx: offset.dx,
            dy: offset.dy,
            _padding: [0; 1],
        }
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Zeroable, Pod)]
pub(crate) struct GpuFlood {
    pub header: u32,
    pub color: u32,
    pub _padding: [u32; 2],
}

impl From<&Flood> for GpuFlood {
    fn from(flood: &Flood) -> Self {
        Self {
            header: pack_header(filter_type::FLOOD),
            color: flood.color.premultiply().to_rgba8().to_u32(),
            _padding: [0; 2],
        }
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Zeroable, Pod)]
pub(crate) struct GpuGaussianBlur {
    pub header: u32,
    pub center_weight_x: f32,
    pub linear_weights_x: [f32; MAX_TAPS_PER_SIDE],
    pub linear_offsets_x: [f32; MAX_TAPS_PER_SIDE],
    pub center_weight_y: f32,
    pub linear_weights_y: [f32; MAX_TAPS_PER_SIDE],
    pub linear_offsets_y: [f32; MAX_TAPS_PER_SIDE],
    pub _padding: [u32; 1],
}

impl From<&GaussianBlur> for GpuGaussianBlur {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "n_decimations fits in 4 bits"
    )]
    fn from(blur: &GaussianBlur) -> Self {
        let lk_x = LinearKernel::new(&blur.kernel_x, blur.kernel_size_x);
        let lk_y = LinearKernel::new(&blur.kernel_y, blur.kernel_size_y);

        Self {
            header: pack_header_with_gaussian_params(
                filter_type::GAUSSIAN_BLUR,
                edge_mode_to_gpu(blur.edge_mode),
                // Note that this could be exceeded in theory, but it would have to be a huge
                // standard deviation! If it turns out to be a problem we can reserve additional
                // bits for it in the future.
                blur.n_decimations_x as u32,
                lk_x.n_taps as u32,
                blur.n_decimations_y as u32,
                lk_y.n_taps as u32,
            ),
            center_weight_x: lk_x.center_weight,
            linear_weights_x: lk_x.weights,
            linear_offsets_x: lk_x.offsets,
            center_weight_y: lk_y.center_weight,
            linear_weights_y: lk_y.weights,
            linear_offsets_y: lk_y.offsets,
            _padding: [0; 1],
        }
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Zeroable, Pod)]
pub(crate) struct GpuDropShadow {
    pub header: u32,
    pub center_weight: f32,
    pub linear_weights: [f32; MAX_TAPS_PER_SIDE],
    pub linear_offsets: [f32; MAX_TAPS_PER_SIDE],
    pub dx: f32,
    pub dy: f32,
    pub color: u32,
    pub _padding: [u32; 5],
}

impl From<&DropShadow> for GpuDropShadow {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "n_decimations fits in 4 bits"
    )]
    fn from(shadow: &DropShadow) -> Self {
        let lk = LinearKernel::new(&shadow.kernel, shadow.kernel_size);
        let composite_original = if shadow.composite_original {
            COMPOSITE_ORIGINAL_MASK
        } else {
            0
        };

        Self {
            // The shadow's blur is uniform, so both axes carry the same parameters.
            header: pack_header_with_gaussian_params(
                filter_type::DROP_SHADOW,
                edge_mode_to_gpu(shadow.edge_mode),
                shadow.n_decimations as u32,
                lk.n_taps as u32,
                shadow.n_decimations as u32,
                lk.n_taps as u32,
            ) | composite_original,
            center_weight: lk.center_weight,
            linear_weights: lk.weights,
            linear_offsets: lk.offsets,
            dx: shadow.dx,
            dy: shadow.dy,
            color: shadow.color.premultiply().to_rgba8().to_u32(),
            _padding: [0; 5],
        }
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Zeroable, Pod)]
pub(crate) struct GpuColorMatrix {
    pub header: u32,
    pub _padding: [u32; 3],
    /// The weights of the input channels, one output channel per texel.
    pub weights: [[f32; 4]; 4],
    pub offsets: [f32; 4],
}

impl From<&ColorMatrix> for GpuColorMatrix {
    fn from(color_matrix: &ColorMatrix) -> Self {
        let matrix = &color_matrix.matrix;

        Self {
            header: pack_header(filter_type::COLOR_MATRIX),
            _padding: [0; 3],
            weights: core::array::from_fn(|row| core::array::from_fn(|col| matrix[row * 5 + col])),
            offsets: core::array::from_fn(|row| matrix[row * 5 + 4]),
        }
    }
}

/// The packed header that every encoded filter starts with, see `filter.wesl` for its layout.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GpuFilterHeader(u32);

impl GpuFilterHeader {
    pub(crate) fn filter_type(&self) -> u32 {
        self.0 & 0x1F
    }

    /// Returns the number of decimation levels along the x-axis encoded in the header.
    pub(crate) fn n_decimations_x(&self) -> usize {
        ((self.0 >> 7) & 0xF) as usize
    }

    /// Returns the number of decimation levels along the y-axis encoded in the header.
    pub(crate) fn n_decimations_y(&self) -> usize {
        ((self.0 >> 14) & 0xF) as usize
    }

    /// Whether the x-axis kernel has taps besides its center, i.e. blurs at all.
    fn blurs_x(&self) -> bool {
        (self.0 >> 11) & 0x3 != 0
    }

    /// Whether the y-axis kernel has taps besides its center, i.e. blurs at all.
    fn blurs_y(&self) -> bool {
        (self.0 >> 18) & 0x3 != 0
    }

    pub(crate) fn composite_original(&self) -> bool {
        self.0 & COMPOSITE_ORIGINAL_MASK != 0
    }

    pub(crate) fn needs_copy_pass(&self) -> bool {
        // For drop shadows, we need to retain the original rendered layer because in the end
        // we need to composite it _on top_ of the actual shadow.
        self.filter_type() == filter_type::DROP_SHADOW && self.composite_original()
    }
}

/// An encoded filter, which starts with its packed header.
trait CastToFilterData: Pod {}

impl CastToFilterData for GpuOffset {}
impl CastToFilterData for GpuFlood {}
impl CastToFilterData for GpuGaussianBlur {}
impl CastToFilterData for GpuDropShadow {}
impl CastToFilterData for GpuColorMatrix {}

/// Per-instance data for one filter pass.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct FilterInstanceData {
    /// Origin of the current ping-pong source region, packed as `u16x2`.
    pub source_origin: u32,
    /// Size of the source region, packed as `u16x2`.
    pub source_size: u32,
    /// Origin of the opposite ping-pong destination region, packed as `u16x2`.
    pub dest_origin: u32,
    /// Size of the destination region, packed as `u16x2`.
    pub dest_size: u32,
    /// Dimensions of the destination texture page, packed as `u16x2`.
    pub dest_texture_size: u32,
    /// Texel offset into `filter_data` where this filter's data is stored.
    pub filter_data_offset: u32,
    /// Origin of the original region, packed as `u16x2`.
    pub original_origin: u32,
    /// Size of the original region, packed as `u16x2`.
    pub original_size: u32,
    /// The filter pass that should be executed.
    pub filter_pass_kind: u32,
}

/// Context used for keeping track of state necessary for filter rendering.
#[derive(Debug, Default)]
pub(crate) struct FilterContext {
    /// The encoded data for each filter used in the current scene that will be uploaded to the
    /// filter data texture, packed back to back.
    data: Vec<[u32; 4]>,
    /// The texel offset of each encoded primitive in `data`, and its header.
    primitives: Vec<(u32, GpuFilterHeader)>,
}

/// The filter-execution plan for a batch of scheduled filters, with run `k` of each filter in
/// phase `k`.
#[derive(Debug, Default)]
pub(crate) struct FilterPassPlan {
    phases: RetainVec<FilterPhase>,
}

/// An optional copy into the scratch texture, followed by a sequence of filter passes.
#[derive(Debug, Default)]
pub(crate) struct FilterPhase {
    /// Copies preserving original layer contents in the shared scratch texture.
    copy_pass: Vec<GpuCopyInstance>,
    /// Filter instances grouped by their index in each run's pass sequence.
    steps: RetainVec<Vec<FilterInstanceData>>,
}

impl Clear for FilterPhase {
    fn clear(&mut self) {
        self.copy_pass.clear();
        self.steps.clear();
    }
}

impl FilterPassPlan {
    pub(crate) fn init(
        &mut self,
        filters: impl IntoIterator<Item = FilterOp>,
        context: &FilterContext,
        texture_size: SizeU16,
    ) {
        self.phases.clear();

        for filter in filters {
            for (phase, run) in context.runs(filter.primitives).enumerate() {
                let mut builder =
                    FilterPassBuilder::new(filter.textures, texture_size, self.phase_mut(phase));

                for (filter_data_offset, header) in context.primitives(run) {
                    if header.needs_copy_pass() {
                        builder.push_copy_to_scratch_pass();
                    }
                    builder.emit_primitive(filter_data_offset, header);
                }

                builder.ensure_result_in_original();
            }
        }
    }

    pub(crate) fn phases(&self) -> &[FilterPhase] {
        self.phases.as_slice()
    }

    fn phase_mut(&mut self, phase: usize) -> &mut FilterPhase {
        if self.phases.len() <= phase {
            self.phases.resize_with(phase + 1, FilterPhase::default);
        }

        &mut self.phases[phase]
    }
}

impl FilterPhase {
    pub(crate) fn steps(&self) -> impl Iterator<Item = &[FilterInstanceData]> {
        self.steps.as_slice().iter().map(Vec::as_slice)
    }

    pub(crate) fn copy_pass(&self) -> Option<&[GpuCopyInstance]> {
        (!self.copy_pass.is_empty()).then_some(&self.copy_pass)
    }

    fn step_mut(&mut self, step: usize) -> &mut Vec<FilterInstanceData> {
        if self.steps.len() <= step {
            self.steps.resize_with(step + 1, Vec::new);
        }

        &mut self.steps[step]
    }
}

/// Expands one run of a scheduled filter into entries in a shared [`FilterPhase`].
#[derive(Debug)]
struct FilterPassBuilder<'a> {
    /// Original and temporary regions of the scheduled filter.
    textures: FilterTextureRegions,
    /// Texel offset of the current primitive's parameters.
    filter_data_offset: u32,
    /// Full dimensions of the intermediate texture pages.
    texture_size: SizeU16,
    /// The filter phase we are writing into.
    passes: &'a mut FilterPhase,
    /// Tracks dimensions through blur downscaling and upscaling.
    sizer: DecimationSizer,
    /// Whether the next pass reads from the original region; it writes to the other region.
    current_is_original: bool,
    /// Index of the next pass in this run's sequence.
    step: usize,
}

impl<'a> FilterPassBuilder<'a> {
    fn new(
        textures: FilterTextureRegions,
        texture_size: SizeU16,
        passes: &'a mut FilterPhase,
    ) -> Self {
        let sizer = DecimationSizer::new(
            textures.original.rect.width(),
            textures.original.rect.height(),
        );

        Self {
            textures,
            filter_data_offset: 0,
            texture_size,
            passes,
            sizer,
            current_is_original: true,
            step: 0,
        }
    }

    fn emit_primitive(&mut self, filter_data_offset: u32, header: GpuFilterHeader) {
        self.filter_data_offset = filter_data_offset;

        match header.filter_type() {
            filter_type::OFFSET => {
                self.emit(pass_kind::OFFSET);
            }
            filter_type::FLOOD => {
                self.emit(pass_kind::FLOOD);
            }
            filter_type::GAUSSIAN_BLUR => {
                self.emit_blur_sequence(header);
            }
            filter_type::DROP_SHADOW => {
                self.emit(pass_kind::OFFSET);
                self.emit_blur_sequence(header);
                if header.composite_original() {
                    self.emit(pass_kind::COMPOSITE_DROP_SHADOW);
                } else {
                    self.emit(pass_kind::COLORIZE);
                }
            }
            filter_type::COLOR_MATRIX => {
                self.emit(pass_kind::COLOR_MATRIX);
            }
            _ => unreachable!("unsupported filter type was encoded"),
        }
    }

    /// Compute and update source and destination sizes based on the pass kind.
    fn apply_pass_dimensions(&mut self, kind: u32) -> (SizeU16, SizeU16) {
        let (sw, sh) = self.sizer.current();
        let (dw, dh) = match kind {
            pass_kind::DOWNSCALE => self.sizer.downscale_axes(DecimationAxes::Both),
            pass_kind::DOWNSCALE_X => self.sizer.downscale_axes(DecimationAxes::X),
            pass_kind::DOWNSCALE_Y => self.sizer.downscale_axes(DecimationAxes::Y),
            pass_kind::UPSCALE => self.sizer.upscale_axes(DecimationAxes::Both),
            pass_kind::UPSCALE_X => self.sizer.upscale_axes(DecimationAxes::X),
            pass_kind::UPSCALE_Y => self.sizer.upscale_axes(DecimationAxes::Y),
            _ => (sw, sh),
        };
        (SizeU16::from_wh(sw, sh), SizeU16::from_wh(dw, dh))
    }

    /// Emit one pass, reading from the current region and writing to the other texture parity.
    fn emit(&mut self, kind: u32) {
        let (source_size, dest_size) = self.apply_pass_dimensions(kind);
        let original = self.textures.original;
        let temporary = self.textures.temporary;
        let (source_rect, dest_rect) = if self.current_is_original {
            (original.rect, temporary.rect)
        } else {
            (temporary.rect, original.rect)
        };
        let dest_texture_size = self.texture_size;
        let rect_origin = |rect: RectU16| pack_u16_pair(rect.x0, rect.y0);
        let size = |size: SizeU16| pack_u16_pair(size.width(), size.height());

        self.passes.step_mut(self.step).push(FilterInstanceData {
            source_origin: rect_origin(source_rect),
            source_size: size(source_size),
            dest_origin: rect_origin(dest_rect),
            dest_size: size(dest_size),
            dest_texture_size: size(dest_texture_size),
            filter_data_offset: self.filter_data_offset,
            original_origin: rect_origin(original.rect),
            original_size: pack_u16_pair(original.rect.width(), original.rect.height()),
            filter_pass_kind: kind,
        });

        self.step += 1;
        self.current_is_original = !self.current_is_original;
    }

    /// Apply the passes of a blur: the per-axis decimation levels, one convolution per
    /// axis that blurs, and the matching upscales.
    fn emit_blur_sequence(&mut self, filter: GpuFilterHeader) {
        // TODO: From my experiments, it would very much be worth it to add a
        // UPSCALE_4x and DOWNSCALE_4x pass, since unlike the CPU we can use bilinear
        // filtering for sampling and therefore don't need as many samples, and can reduce
        // the number of render passes for large standard deviations. However, this unfortunately
        // causes higher pixel differences for some tests compared to vello_cpu, since edge
        // pixels will inevitably exhibit different behavior. Therefore, for now we stick to
        // this more straight-forward approach.

        let levels = decimation_levels(filter.n_decimations_x(), filter.n_decimations_y());
        for axes in levels.clone() {
            self.emit(match axes {
                DecimationAxes::Both => pass_kind::DOWNSCALE,
                DecimationAxes::X => pass_kind::DOWNSCALE_X,
                DecimationAxes::Y => pass_kind::DOWNSCALE_Y,
            });
        }

        if filter.blurs_x() {
            self.emit(pass_kind::BLUR_H);
        }
        if filter.blurs_y() {
            self.emit(pass_kind::BLUR_V);
        }
        // Even out the pass count here, at the coarsest level, rather than copying the
        // full-size result back to the original region at the end.
        if filter.blurs_x() != filter.blurs_y() {
            self.emit(pass_kind::COPY);
        }

        for axes in levels.rev() {
            self.emit(match axes {
                DecimationAxes::Both => pass_kind::UPSCALE,
                DecimationAxes::X => pass_kind::UPSCALE_X,
                DecimationAxes::Y => pass_kind::UPSCALE_Y,
            });
        }
    }

    fn ensure_result_in_original(&mut self) {
        if !self.current_is_original {
            self.emit(pass_kind::COPY);
        }
    }

    fn push_copy_to_scratch_pass(&mut self) {
        let original = self.textures.original;
        let dest_texture_size = self.texture_size;
        let copy_instance = GpuCopyInstance {
            dest_texture_origin: pack_u16_pair(original.rect.x0, original.rect.y0),
            source_texture_origin: pack_u16_pair(original.rect.x0, original.rect.y0),
            copy_rect_size: pack_u16_pair(original.rect.width(), original.rect.height()),
            dest_texture_size: pack_u16_pair(dest_texture_size.width(), dest_texture_size.height()),
        };

        self.passes.copy_pass.push(copy_instance);
    }
}

impl FilterContext {
    pub(crate) fn clear(&mut self) {
        self.data.clear();
        self.primitives.clear();
    }

    pub(crate) fn push(&mut self, filter_data: &FilterData) -> Range<usize> {
        let start = self.primitives.len();
        for prepared in PreparedFilter::chain(&filter_data.filter, &filter_data.transform) {
            self.push_primitive(&prepared);
        }
        start..self.primitives.len()
    }

    #[cfg(test)]
    pub(crate) fn push_data(&mut self, data: &[PreparedFilter]) -> Range<usize> {
        let start = self.primitives.len();
        for prepared in data {
            self.push_primitive(prepared);
        }
        start..self.primitives.len()
    }

    fn push_primitive(&mut self, filter: &PreparedFilter) {
        match filter {
            PreparedFilter::Offset(f) => self.encode(&GpuOffset::from(f)),
            PreparedFilter::Flood(f) => self.encode(&GpuFlood::from(f)),
            PreparedFilter::GaussianBlur(f) => self.encode(&GpuGaussianBlur::from(f)),
            PreparedFilter::DropShadow(f) => self.encode(&GpuDropShadow::from(f)),
            PreparedFilter::ColorMatrix(f) => self.encode(&GpuColorMatrix::from(f)),
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "the filter data texture holds fewer than 2^32 texels"
    )]
    fn encode<T: CastToFilterData>(&mut self, filter: &T) {
        let texels: &[[u32; 4]] = bytemuck::cast_slice(core::slice::from_ref(filter));
        self.primitives
            .push((self.data.len() as u32, GpuFilterHeader(texels[0][0])));
        self.data.extend_from_slice(texels);
    }

    /// Texel offset and header of each primitive in the range.
    pub(crate) fn primitives(
        &self,
        primitives: Range<usize>,
    ) -> impl Iterator<Item = (u32, GpuFilterHeader)> {
        self.primitives[primitives].iter().copied()
    }

    pub(crate) fn needs_copy_pass(&self, primitives: Range<usize>) -> bool {
        self.primitives(primitives)
            .any(|(_, header)| header.needs_copy_pass())
    }

    /// Split the primitives before each later primitive that needs a copy pass.
    pub(crate) fn runs(
        &self,
        mut primitives: Range<usize>,
    ) -> impl Iterator<Item = Range<usize>> + '_ {
        core::iter::from_fn(move || {
            let start = primitives.next()?;
            primitives.start += self
                .primitives(primitives.clone())
                .position(|(_, header)| header.needs_copy_pass())
                .unwrap_or(primitives.len());
            Some(start..primitives.start)
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::round::FilterTextureRegions;
    use crate::target::{LayerTextureId, TextureParity, TextureRegion};
    use vello_common::color::AlphaColor;
    use vello_common::filter::gaussian_blur::{compute_gaussian_kernel, plan_decimated_blur};
    use vello_common::filter_effects::matrices;

    fn region(parity: TextureParity) -> TextureRegion {
        TextureRegion {
            target: LayerTextureId::new(parity, 0),
            rect: RectU16::new(0, 0, 32, 24),
        }
    }

    fn filter_op(context: &mut FilterContext, primitives: &[PreparedFilter]) -> FilterOp {
        FilterOp {
            textures: FilterTextureRegions::new(
                region(TextureParity::Odd),
                region(TextureParity::Even),
            ),
            primitives: context.push_data(primitives),
        }
    }

    fn plan_for(ops: &[&[PreparedFilter]]) -> (FilterPassPlan, FilterContext) {
        let mut plan = FilterPassPlan::default();
        let context = init_plan(&mut plan, ops);
        (plan, context)
    }

    fn init_plan(plan: &mut FilterPassPlan, ops: &[&[PreparedFilter]]) -> FilterContext {
        let mut context = FilterContext::default();
        let ops: Vec<_> = ops
            .iter()
            .map(|primitives| filter_op(&mut context, primitives))
            .collect();
        plan.init(ops, &context, SizeU16::new(64));
        context
    }

    fn gpu_offset() -> PreparedFilter {
        PreparedFilter::Offset(Offset::new(1.0, 2.0))
    }

    fn gpu_flood() -> PreparedFilter {
        PreparedFilter::Flood(Flood::new(AlphaColor::new([0.2, 0.4, 0.6, 0.8])))
    }

    fn gpu_blur(std_deviation: f32) -> PreparedFilter {
        gpu_anisotropic_blur(std_deviation, std_deviation)
    }

    fn gpu_anisotropic_blur(std_deviation_x: f32, std_deviation_y: f32) -> PreparedFilter {
        PreparedFilter::GaussianBlur(GaussianBlur::new(
            std_deviation_x,
            std_deviation_y,
            EdgeMode::None,
        ))
    }

    fn gpu_shadow() -> PreparedFilter {
        PreparedFilter::DropShadow(DropShadow::new(
            3.0,
            -4.0,
            8.0,
            EdgeMode::None,
            AlphaColor::new([0.0, 0.0, 0.0, 1.0]),
        ))
    }

    fn gpu_color_matrix() -> PreparedFilter {
        PreparedFilter::ColorMatrix(ColorMatrix::new(matrices::SEPIA))
    }

    fn single_phase(plan: &FilterPassPlan) -> &FilterPhase {
        assert_eq!(plan.phases().len(), 1);
        &plan.phases()[0]
    }

    /// The index of the primitive and the kind of each pass, grouped by step.
    fn step_layout(context: &FilterContext, phase: &FilterPhase) -> Vec<Vec<(usize, u32)>> {
        let primitive = |data_offset| {
            context
                .primitives
                .iter()
                .position(|&(offset, _)| offset == data_offset)
                .unwrap()
        };
        phase
            .steps()
            .map(|step| {
                step.iter()
                    .map(|instance| {
                        (
                            primitive(instance.filter_data_offset),
                            instance.filter_pass_kind,
                        )
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn pass_batching() {
        let (plan, context) = plan_for(&[&[gpu_offset()], &[gpu_blur(8.0)], &[gpu_shadow()]]);

        assert_eq!(
            step_layout(&context, single_phase(&plan)),
            alloc::vec![
                alloc::vec![
                    (0, pass_kind::OFFSET),
                    (1, pass_kind::DOWNSCALE),
                    (2, pass_kind::OFFSET),
                ],
                alloc::vec![
                    (0, pass_kind::COPY),
                    (1, pass_kind::DOWNSCALE),
                    (2, pass_kind::DOWNSCALE),
                ],
                alloc::vec![(1, pass_kind::BLUR_H), (2, pass_kind::DOWNSCALE)],
                alloc::vec![(1, pass_kind::BLUR_V), (2, pass_kind::BLUR_H)],
                alloc::vec![(1, pass_kind::UPSCALE), (2, pass_kind::BLUR_V)],
                alloc::vec![(1, pass_kind::UPSCALE), (2, pass_kind::UPSCALE)],
                alloc::vec![(2, pass_kind::UPSCALE)],
                alloc::vec![(2, pass_kind::COMPOSITE_DROP_SHADOW)],
            ]
        );
    }

    /// An x-only blur decimates and convolves x alone; the odd pass count ends in the
    /// temporary region, so a copy brings the result back.
    #[test]
    fn single_axis_blur_passes() {
        let (plan, context) = plan_for(&[&[gpu_anisotropic_blur(8.0, 0.0)]]);

        assert_eq!(
            step_layout(&context, single_phase(&plan)),
            [
                alloc::vec![(0, pass_kind::DOWNSCALE_X)],
                alloc::vec![(0, pass_kind::DOWNSCALE_X)],
                alloc::vec![(0, pass_kind::BLUR_H)],
                alloc::vec![(0, pass_kind::COPY)],
                alloc::vec![(0, pass_kind::UPSCALE_X)],
                alloc::vec![(0, pass_kind::UPSCALE_X)],
            ]
        );
    }

    /// Mixed deviations share the finest levels and then decimate the larger axis alone.
    #[test]
    fn mixed_axis_blur_passes() {
        let (plan, context) = plan_for(&[&[gpu_anisotropic_blur(3.0, 8.0)]]);

        assert_eq!(
            step_layout(&context, single_phase(&plan)),
            [
                alloc::vec![(0, pass_kind::DOWNSCALE)],
                alloc::vec![(0, pass_kind::DOWNSCALE_Y)],
                alloc::vec![(0, pass_kind::BLUR_H)],
                alloc::vec![(0, pass_kind::BLUR_V)],
                alloc::vec![(0, pass_kind::UPSCALE_Y)],
                alloc::vec![(0, pass_kind::UPSCALE)],
            ]
        );
    }

    #[test]
    fn plan_reinit() {
        let (mut plan, _) = plan_for(&[&[gpu_shadow(), gpu_offset(), gpu_shadow()]]);
        assert_eq!(plan.phases().len(), 2);

        let context = init_plan(&mut plan, &[&[gpu_offset()]]);

        assert!(single_phase(&plan).copy_pass().is_none());
        assert_eq!(
            step_layout(&context, single_phase(&plan)),
            [
                alloc::vec![(0, pass_kind::OFFSET)],
                alloc::vec![(0, pass_kind::COPY)],
            ]
        );
    }

    #[test]
    fn single_pass_filters_finish_in_original() {
        let (plan, context) = plan_for(&[&[gpu_offset()], &[gpu_flood()], &[gpu_color_matrix()]]);

        assert!(single_phase(&plan).copy_pass().is_none());
        assert_eq!(
            step_layout(&context, single_phase(&plan)),
            [
                alloc::vec![
                    (0, pass_kind::OFFSET),
                    (1, pass_kind::FLOOD),
                    (2, pass_kind::COLOR_MATRIX),
                ],
                alloc::vec![
                    (0, pass_kind::COPY),
                    (1, pass_kind::COPY),
                    (2, pass_kind::COPY),
                ],
            ]
        );
    }

    #[test]
    fn chain_copies_result_back_once() {
        let (plan, context) = plan_for(&[&[gpu_offset(), gpu_flood(), gpu_offset()]]);

        assert_eq!(
            step_layout(&context, single_phase(&plan)),
            [
                alloc::vec![(0, pass_kind::OFFSET)],
                alloc::vec![(1, pass_kind::FLOOD)],
                alloc::vec![(2, pass_kind::OFFSET)],
                alloc::vec![(2, pass_kind::COPY)],
            ]
        );
    }

    #[test]
    fn chain_copies_input_of_leading_drop_shadow() {
        let (plan, context) = plan_for(&[&[gpu_shadow(), gpu_offset()]]);

        assert_eq!(single_phase(&plan).copy_pass().map(<[_]>::len), Some(1));
        assert_eq!(
            step_layout(&context, single_phase(&plan)),
            [
                alloc::vec![(0, pass_kind::OFFSET)],
                alloc::vec![(0, pass_kind::DOWNSCALE)],
                alloc::vec![(0, pass_kind::DOWNSCALE)],
                alloc::vec![(0, pass_kind::BLUR_H)],
                alloc::vec![(0, pass_kind::BLUR_V)],
                alloc::vec![(0, pass_kind::UPSCALE)],
                alloc::vec![(0, pass_kind::UPSCALE)],
                alloc::vec![(0, pass_kind::COMPOSITE_DROP_SHADOW)],
                alloc::vec![(1, pass_kind::OFFSET)],
                alloc::vec![(1, pass_kind::COPY)],
            ]
        );
    }

    #[test]
    fn later_drop_shadows_start_new_phases() {
        let (plan, context) = plan_for(&[&[gpu_offset(), gpu_shadow()], &[gpu_blur(8.0)]]);
        let [first, second] = plan.phases() else {
            panic!("expected two phases");
        };

        assert!(first.copy_pass().is_none());
        assert_eq!(
            step_layout(&context, first),
            [
                alloc::vec![(0, pass_kind::OFFSET), (2, pass_kind::DOWNSCALE)],
                alloc::vec![(0, pass_kind::COPY), (2, pass_kind::DOWNSCALE)],
                alloc::vec![(2, pass_kind::BLUR_H)],
                alloc::vec![(2, pass_kind::BLUR_V)],
                alloc::vec![(2, pass_kind::UPSCALE)],
                alloc::vec![(2, pass_kind::UPSCALE)],
            ]
        );
        assert_eq!(second.copy_pass().map(<[_]>::len), Some(1));
        assert_eq!(
            step_layout(&context, second),
            [
                alloc::vec![(1, pass_kind::OFFSET)],
                alloc::vec![(1, pass_kind::DOWNSCALE)],
                alloc::vec![(1, pass_kind::DOWNSCALE)],
                alloc::vec![(1, pass_kind::BLUR_H)],
                alloc::vec![(1, pass_kind::BLUR_V)],
                alloc::vec![(1, pass_kind::UPSCALE)],
                alloc::vec![(1, pass_kind::UPSCALE)],
                alloc::vec![(1, pass_kind::COMPOSITE_DROP_SHADOW)],
            ]
        );
    }

    #[test]
    fn runs_split_before_copying_primitives() {
        let mut context = FilterContext::default();
        let chain = context.push_data(&[gpu_offset(), gpu_shadow(), gpu_blur(2.0), gpu_shadow()]);
        let leading_shadow = context.push_data(&[gpu_shadow(), gpu_offset()]);

        assert_eq!(context.runs(chain).collect::<Vec<_>>(), [0..1, 1..3, 3..4]);
        let mut leading_shadow_runs = context.runs(leading_shadow);
        assert_eq!(leading_shadow_runs.next(), Some(4..6));
        assert_eq!(leading_shadow_runs.next(), None);
    }

    #[test]
    fn filters_are_packed_back_to_back() {
        let mut context = FilterContext::default();
        let primitives = context.push_data(&[
            gpu_offset(),
            gpu_blur(2.0),
            gpu_shadow(),
            gpu_color_matrix(),
            gpu_flood(),
        ]);

        let offsets: Vec<_> = context
            .primitives(primitives)
            .map(|(offset, _)| offset)
            .collect();
        assert_eq!(offsets, [0, 1, 5, 9, 15]);
        assert_eq!(context.as_bytes().len(), 16 * BYTES_PER_TEXEL);

        let read = |offset: u32| &context.as_bytes()[offset as usize * BYTES_PER_TEXEL..];
        let shadow: GpuDropShadow =
            bytemuck::pod_read_unaligned(&read(5)[..size_of::<GpuDropShadow>()]);
        assert_eq!(shadow.header & 0x1F, filter_type::DROP_SHADOW);
        assert_eq!((shadow.dx, shadow.dy), (3.0, -4.0));
        let color_matrix: GpuColorMatrix =
            bytemuck::pod_read_unaligned(&read(9)[..size_of::<GpuColorMatrix>()]);
        assert_eq!(color_matrix.header & 0x1F, filter_type::COLOR_MATRIX);
        let flood: GpuFlood = bytemuck::pod_read_unaligned(&read(15)[..size_of::<GpuFlood>()]);
        assert_eq!(flood.header & 0x1F, filter_type::FLOOD);
    }

    #[test]
    fn test_offset_conversion() {
        let offset = Offset::new(10.5, -20.3);
        let gpu_offset = GpuOffset::from(&offset);

        assert_eq!(gpu_offset.header & 0x1F, filter_type::OFFSET);
        assert_eq!(gpu_offset.dx, 10.5);
        assert_eq!(gpu_offset.dy, -20.3);
    }

    #[test]
    fn test_color_matrix_conversion() {
        let matrix = core::array::from_fn(|i| i as f32);
        let gpu_color_matrix = GpuColorMatrix::from(&ColorMatrix::new(matrix));

        assert_eq!(gpu_color_matrix.header & 0x1F, filter_type::COLOR_MATRIX);
        assert_eq!(
            gpu_color_matrix.weights,
            [
                [0.0, 1.0, 2.0, 3.0],
                [5.0, 6.0, 7.0, 8.0],
                [10.0, 11.0, 12.0, 13.0],
                [15.0, 16.0, 17.0, 18.0],
            ]
        );
        assert_eq!(gpu_color_matrix.offsets, [4.0, 9.0, 14.0, 19.0]);
    }

    fn check_round_trip<T>(gpu: T, expected_type: u32)
    where
        T: CastToFilterData + PartialEq + core::fmt::Debug,
    {
        let mut context = FilterContext::default();
        context.encode(&gpu);
        assert_eq!(context.primitives[0].1.filter_type(), expected_type);
        assert_eq!(bytemuck::pod_read_unaligned::<T>(context.as_bytes()), gpu);
    }

    #[test]
    fn test_offset_round_trip() {
        check_round_trip(GpuOffset::from(&Offset::new(1.0, 2.0)), filter_type::OFFSET);
    }

    #[test]
    fn test_flood_round_trip() {
        check_round_trip(
            GpuFlood::from(&Flood::new(AlphaColor::new([0.2, 0.4, 0.6, 0.8]))),
            filter_type::FLOOD,
        );
    }

    #[test]
    fn test_gaussian_blur_round_trip() {
        check_round_trip(
            GpuGaussianBlur::from(&GaussianBlur::new(2.0, 2.0, EdgeMode::None)),
            filter_type::GAUSSIAN_BLUR,
        );
    }

    #[test]
    fn test_drop_shadow_round_trip() {
        check_round_trip(
            GpuDropShadow::from(&DropShadow::new(
                3.0,
                -4.0,
                1.5,
                EdgeMode::Duplicate,
                AlphaColor::new([0.0, 0.0, 0.0, 1.0]),
            )),
            filter_type::DROP_SHADOW,
        );
    }

    #[test]
    fn test_color_matrix_round_trip() {
        check_round_trip(
            GpuColorMatrix::from(&ColorMatrix::new(matrices::SEPIA)),
            filter_type::COLOR_MATRIX,
        );
    }

    fn check_linear_kernel(kernel: &[f32; MAX_KERNEL_SIZE], size: u8, expected_taps: u8) {
        let lk = LinearKernel::new(kernel, size);
        assert_eq!(lk.n_taps, expected_taps);

        let sum = lk.center_weight + 2.0 * lk.weights.iter().take(lk.n_taps as usize).sum::<f32>();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "weights must sum to 1.0, got {sum}"
        );
    }

    #[test]
    fn linear_kernel_size_1() {
        let (_n_dec, kernel, size) = plan_decimated_blur(0.0);
        assert_eq!(size, 1);
        check_linear_kernel(&kernel, size, 0);
    }

    #[test]
    fn linear_kernel_size_3() {
        let (kernel, size) = compute_gaussian_kernel(0.1);
        assert_eq!(size, 3);
        check_linear_kernel(&kernel, size, 1);
    }

    #[test]
    fn linear_kernel_size_7() {
        let (kernel, size) = compute_gaussian_kernel(1.0);
        assert_eq!(size, 7);
        check_linear_kernel(&kernel, size, 2);
    }

    #[test]
    fn linear_kernel_size_13() {
        let (kernel, size) = compute_gaussian_kernel(2.0);
        assert_eq!(size, 13);
        check_linear_kernel(&kernel, size, 3);
    }
}
