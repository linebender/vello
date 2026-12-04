// Copyright 2023 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT OR Unlicense

use vello_encoding::{BumpAllocators, IndirectCount};

use super::CpuBinding;

const WG_SIZE: usize = 256;

fn path_tiling_setup_main(bump: &BumpAllocators, indirect: &mut IndirectCount, ptcl: &mut [u32]) {
    if bump.failed != 0 {
        indirect.count_x = 0;
        // Signal the fine rasterizer that failure happened (it doesn't bind bump).
        ptcl[0] = !0;
    } else {
        let segments = bump.seg_counts;
        indirect.count_x = segments.div_ceil(WG_SIZE as u32);
    }
    indirect.count_y = 1;
    indirect.count_z = 1;
}

pub fn path_tiling_setup(_n_wg: u32, resources: &[CpuBinding<'_>]) {
    let bump = resources[0].as_typed();
    let mut indirect = resources[1].as_typed_mut();
    let mut ptcl = resources[2].as_slice_mut();
    path_tiling_setup_main(&bump, &mut indirect, &mut ptcl);
}
