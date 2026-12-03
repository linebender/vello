// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! The device of the unit tests that need a GPU.
//!
//! This module and those tests are built with the `wgpu_default` feature only: with `wgpu` alone,
//! nothing enables a wgpu backend in this crate's tests, and making a wgpu instance panics.

extern crate std;

use std::sync::{Mutex, MutexGuard, PoisonError};
use wgpu::{Device, Queue};

/// One device for the whole test binary. Instances and devices made on many test threads at once
/// have hung test runs inside a GPU driver. (On the web, wgpu's handles are not `Sync`, so each
/// test makes its own, as in `vello_tests`.)
#[cfg(not(target_arch = "wasm32"))]
static DEVICE: std::sync::LazyLock<(Device, Queue)> = std::sync::LazyLock::new(new_device);

fn new_device() -> (Device, Queue) {
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("Failed to find an appropriate adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        .expect("Failed to create device")
}

/// Held by the test that uses the device.
static IN_USE: Mutex<()> = Mutex::new(());

/// Keeps other tests off the test device while it lives.
pub(crate) type InUse = MutexGuard<'static, ()>;

/// The test binary's device and queue, for one test at a time: the guard keeps other tests off
/// them until it is dropped, so that no other test's submissions or completions interleave with
/// this test's. A test that panics while holding it does not stop the others.
///
/// As in `vello_tests`, a test that needs a device fails without an adapter.
pub(crate) fn device() -> (Device, Queue, InUse) {
    let guard = IN_USE.lock().unwrap_or_else(PoisonError::into_inner);
    #[cfg(not(target_arch = "wasm32"))]
    let (device, queue) = DEVICE.clone();
    #[cfg(target_arch = "wasm32")]
    let (device, queue) = new_device();
    (device, queue, guard)
}
