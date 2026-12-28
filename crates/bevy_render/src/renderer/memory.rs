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
    /// than Vulkan.
    pub fn memory_heaps(&self) -> Option<Vec<AdapterMemoryHeap>> {
        read(self)
    }
}

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd"
)))]
fn read(_adapter: &wgpu::Adapter) -> Option<Vec<AdapterMemoryHeap>> {
    None
}

#[cfg(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd"
))]
fn read(adapter: &wgpu::Adapter) -> Option<Vec<AdapterMemoryHeap>> {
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
