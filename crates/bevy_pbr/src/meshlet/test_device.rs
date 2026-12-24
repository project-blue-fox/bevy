//! A GPU device for tests that need none.

use bevy_platform::future::block_on;
use bevy_render::renderer::{RenderDevice, RenderQueue};

/// A device on wgpu's noop backend that gives no buffer above `max_buffer_size`, as a card without
/// memory gives none.
pub(super) fn with_buffers_up_to(max_buffer_size: u64) -> (RenderDevice, RenderQueue) {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::NOOP;
    descriptor.backend_options.noop.enable = true;
    let instance = wgpu::Instance::new(descriptor);
    let adapter = block_on(instance.request_adapter(&Default::default()))
        .expect("the noop backend always gives an adapter");
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_buffer_size,
            ..adapter.limits()
        },
        ..Default::default()
    }))
    .expect("the noop backend always gives a device");
    (RenderDevice::from(device), RenderQueue::new(queue))
}
