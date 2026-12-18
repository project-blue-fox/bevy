//! The virtual shadow map as the projection pass (`projection.wesl`) binds it, under the names of the
//! mesh view bindings, so that `sample.wesl` reads either (`VIRTUAL_SHADOW_PROJECTION`).

import package::virtual_shadows::types::VirtualShadowUniform;

@group(0) @binding(0) var<uniform> virtual_shadow: VirtualShadowUniform;
@group(0) @binding(1) var<storage> virtual_shadow_page_table: array<u32>;
@group(0) @binding(2) var virtual_shadow_pool: texture_2d<u32>;
