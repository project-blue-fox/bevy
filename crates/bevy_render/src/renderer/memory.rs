//! The memory heaps of the adapter, which `wgpu` does not report.

use super::RenderAdapter;

/// One memory heap of the adapter, as the driver reports it. Sizes are in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdapterMemoryHeap {
    /// The size of the heap.
    pub size: u64,
    /// Whether the heap is the adapter's own memory. On a GPU that shares the memory of the CPU, a
    /// heap of the shared memory can have it too.
    pub device_local: bool,
    /// How much of the heap this process can use before allocations may fail or be moved out, with
    /// what it uses now included. It changes with the other programs that run. `None` where the
    /// driver does not say.
    pub budget: Option<u64>,
    /// How much of the heap this process uses now. `None` where the driver does not say.
    pub usage: Option<u64>,
}

impl RenderAdapter {
    /// The memory heaps of the adapter, read from the driver at each call. `None` on backends other
    /// than Vulkan, Metal and DX12.
    pub fn memory_heaps(&self) -> Option<Vec<AdapterMemoryHeap>> {
        read(self)
    }
}

/// Reads the heaps from the adapter's backend.
fn read(adapter: &wgpu::Adapter) -> Option<Vec<AdapterMemoryHeap>> {
    match adapter.get_info().backend {
        wgpu::Backend::Vulkan => read_vulkan(adapter),
        wgpu::Backend::Metal => read_metal(adapter),
        wgpu::Backend::Dx12 => read_dx12(adapter),
        _ => None,
    }
}

/// Metal: one heap, sized by the device's recommended working set; the device's current allocations
/// are its usage.
#[cfg(target_os = "macos")]
fn read_metal(adapter: &wgpu::Adapter) -> Option<Vec<AdapterMemoryHeap>> {
    use objc2_metal::MTLDevice;

    // SAFETY: the raw adapter is only read from, and is dropped before `adapter`.
    let raw = unsafe { adapter.as_hal::<wgpu::hal::api::Metal>() }?;
    let device = raw.raw_device();
    let size = device.recommendedMaxWorkingSetSize();
    Some(vec![AdapterMemoryHeap {
        size,
        device_local: true,
        budget: Some(size),
        usage: Some(device.currentAllocatedSize() as u64),
    }])
}

#[cfg(not(target_os = "macos"))]
fn read_metal(_adapter: &wgpu::Adapter) -> Option<Vec<AdapterMemoryHeap>> {
    None
}

/// DX12: the dedicated video memory as the local heap and, when the adapter has shared system
/// memory, that as a second heap; each segment group's video memory info gives its budget and usage.
#[cfg(windows)]
fn read_dx12(adapter: &wgpu::Adapter) -> Option<Vec<AdapterMemoryHeap>> {
    use windows::Win32::Graphics::Dxgi::{
        DXGI_MEMORY_SEGMENT_GROUP, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
        DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
    };

    fn query(
        adapter: &windows::Win32::Graphics::Dxgi::IDXGIAdapter3,
        group: DXGI_MEMORY_SEGMENT_GROUP,
    ) -> Option<DXGI_QUERY_VIDEO_MEMORY_INFO> {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: `adapter` is a live adapter and `info` is a valid out pointer for the call.
        unsafe { adapter.QueryVideoMemoryInfo(0, group, &mut info) }.ok()?;
        Some(info)
    }

    // SAFETY: the raw adapter is only read from, and is dropped before `adapter`.
    let raw = unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() }?;
    let adapter = raw.as_raw();
    // SAFETY: the adapter is live and `GetDesc1` writes into a valid out pointer.
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    let local = query(adapter, DXGI_MEMORY_SEGMENT_GROUP_LOCAL)?;
    let mut heaps = vec![AdapterMemoryHeap {
        size: desc.DedicatedVideoMemory as u64,
        device_local: true,
        budget: Some(local.Budget),
        usage: Some(local.CurrentUsage),
    }];
    if desc.SharedSystemMemory > 0 {
        let non_local = query(adapter, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)?;
        heaps.push(AdapterMemoryHeap {
            size: desc.SharedSystemMemory as u64,
            device_local: false,
            budget: Some(non_local.Budget),
            usage: Some(non_local.CurrentUsage),
        });
    }
    Some(heaps)
}

#[cfg(not(windows))]
fn read_dx12(_adapter: &wgpu::Adapter) -> Option<Vec<AdapterMemoryHeap>> {
    None
}

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd"
)))]
fn read_vulkan(_adapter: &wgpu::Adapter) -> Option<Vec<AdapterMemoryHeap>> {
    None
}

#[cfg(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd"
))]
fn read_vulkan(adapter: &wgpu::Adapter) -> Option<Vec<AdapterMemoryHeap>> {
    use core::ffi::c_void;

    /// `VK_API_VERSION_1_1`, whose `vkGetPhysicalDeviceMemoryProperties2` the budget needs.
    const VULKAN_1_1: u32 = 1 << 22 | 1 << 12;
    /// `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`.
    const DEVICE_LOCAL: u32 = 1;
    /// `VK_MAX_MEMORY_HEAPS`.
    const MAX_HEAPS: usize = 16;

    /// `VkPhysicalDeviceMemoryBudgetPropertiesEXT`. Written out because `ash`, which has it, is no
    /// dependency of this crate.
    #[repr(C)]
    struct MemoryBudget {
        s_type: i32,
        p_next: *mut c_void,
        heap_budget: [u64; MAX_HEAPS],
        heap_usage: [u64; MAX_HEAPS],
    }
    /// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT`.
    const MEMORY_BUDGET_TYPE: i32 = 1_000_237_000;

    // SAFETY: the raw adapter is only read from, and is dropped before `adapter`.
    let raw = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;
    let shared = raw.shared_instance();
    let instance = shared.raw_instance();
    let device = raw.raw_physical_device();
    // SAFETY: `device` is a physical device of `instance`, and both live as long as `raw`.
    let memory = unsafe { instance.get_physical_device_memory_properties(device) };

    let capabilities = raw.physical_device_capabilities();
    let has_budget = capabilities.supports_extension(c"VK_EXT_memory_budget")
        && shared.instance_api_version() >= VULKAN_1_1
        && capabilities.properties().api_version >= VULKAN_1_1;
    let budget = has_budget.then(|| {
        let mut budget = MemoryBudget {
            s_type: MEMORY_BUDGET_TYPE,
            p_next: core::ptr::null_mut(),
            heap_budget: [0; MAX_HEAPS],
            heap_usage: [0; MAX_HEAPS],
        };
        let mut properties = Default::default();
        // SAFETY: `device` is a physical device of `instance`, and both support Vulkan 1.1.
        unsafe { instance.get_physical_device_memory_properties2(device, &mut properties) };
        // Again with the budget chained: only the first call names the type of `properties`.
        properties.p_next = (&raw mut budget).cast::<c_void>();
        // SAFETY: as above. The chain is one structure with the layout and the type tag of the
        // extension, which the device supports, and it outlives the call.
        unsafe { instance.get_physical_device_memory_properties2(device, &mut properties) };
        budget
    });

    let count = (memory.memory_heap_count as usize).min(MAX_HEAPS);
    let heaps = memory.memory_heaps[..count].iter().enumerate();
    Some(
        heaps
            .map(|(i, heap)| AdapterMemoryHeap {
                size: heap.size,
                device_local: heap.flags.as_raw() & DEVICE_LOCAL != 0,
                // A driver leaves 0 for a heap it has no budget for.
                budget: budget.as_ref().map(|b| b.heap_budget[i]).filter(|&b| b > 0),
                usage: budget.as_ref().map(|b| b.heap_usage[i]),
            })
            .collect(),
    )
}
