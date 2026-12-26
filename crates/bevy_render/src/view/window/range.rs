//! Swapchains with extended range (HDR): what a window asks for, what its display can show, and how the surface is
//! configured for it.

use super::*;
use bevy_ecs::entity::EntityHashMap;
use bevy_platform::sync::{Arc, Mutex, PoisonError};

/// On a window entity: the render world reports the window's display in [`DisplayRanges`], and configures a
/// swapchain with extended range while [`Self::wanted`] is set.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtendedRange {
    /// Asks for an `Rgba16Float` swapchain in linear extended sRGB, where values above 1 are brighter than SDR
    /// white. A surface that does not offer it stays as it is. On Apple displays 1 is SDR white; where the color
    /// space is scRGB with fixed units (Windows), 1 is 80 nits.
    pub wanted: bool,
}

/// What a window's display can show, as a multiple of SDR white.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayRange {
    /// The largest value the display shows right now; 1: nothing above SDR white. On macOS it follows the
    /// brightness, and is 1 while nothing on the screen uses extended range.
    pub headroom: f32,
    /// The largest value the display could show.
    pub potential: f32,
    /// The window's swapchain has extended range.
    pub extended: bool,
}

impl DisplayRange {
    /// From what the surface says about its display. Only a headroom relative to SDR white counts: where the
    /// platform gives none, both values are 1.
    fn from_info(info: &wgpu::DisplayHdrInfo, extended: bool) -> Self {
        let headroom = info.headroom;
        let at_least_white =
            |value: Option<f32>| value.filter(|v| v.is_finite()).unwrap_or(1.0).max(1.0);
        let current = at_least_white(headroom.and_then(|h| h.current));
        Self {
            headroom: current,
            potential: at_least_white(headroom.and_then(|h| h.potential)).max(current),
            extended,
        }
    }
}

/// The display of every window with [`ExtendedRange`], by the window's main world entity. The same data in the
/// main and the render world; a window is reported some frames after it asks.
#[derive(Resource, Clone, Default)]
pub struct DisplayRanges(Arc<Mutex<EntityHashMap<DisplayRange>>>);

impl DisplayRanges {
    /// The display of `window`, if it has been reported.
    pub fn get(&self, window: Entity) -> Option<DisplayRange> {
        self.lock().get(&window).copied()
    }

    /// Records the display of `window`.
    pub fn set(&self, window: Entity, range: DisplayRange) {
        self.lock().insert(window, range);
    }

    /// Forgets `window`.
    pub fn remove(&self, window: Entity) {
        self.lock().remove(&window);
    }

    fn lock(&self) -> impl core::ops::DerefMut<Target = EntityHashMap<DisplayRange>> + '_ {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// How often the display is asked, in frames: often enough to follow the brightness.
const REPORT_EVERY: u32 = 8;

/// True on every [`REPORT_EVERY`]th frame while a window asks, so that no other frame waits for the main thread.
pub(super) fn display_ranges_due(windows: Query<&ExtractedWindow>, mut frames: Local<u32>) -> bool {
    if !windows.iter().any(|window| window.extended_range.is_some()) {
        *frames = 0;
        return false;
    }
    let due = frames.is_multiple_of(REPORT_EVERY);
    *frames = frames.wrapping_add(1);
    due
}

pub(super) fn report_display_ranges(
    // AppKit answers only on the main thread.
    #[cfg(any(target_os = "macos", target_os = "ios"))] _marker: bevy_ecs::system::NonSendMarker,
    windows: Query<(MainEntity, &ExtractedWindow, &SurfaceData)>,
    render_adapter: Res<RenderAdapter>,
    ranges: Res<DisplayRanges>,
) {
    for (entity, window, data) in &windows {
        if window.extended_range.is_none() {
            continue;
        }
        let info = data.surface.display_hdr_info(&render_adapter);
        let extended =
            data.configuration.color_space == wgpu::SurfaceColorSpace::ExtendedSrgbLinear;
        ranges.set(entity, DisplayRange::from_info(&info, extended));
    }
}

/// A swapchain's format and color space: linear extended range where it is asked for and offered, else `sdr` in
/// the default color space.
pub(super) fn swapchain_kind(
    asked: bool,
    sdr: TextureFormat,
    caps: &wgpu::SurfaceCapabilities,
) -> (TextureFormat, wgpu::SurfaceColorSpace) {
    let offered = caps
        .color_spaces(TextureFormat::Rgba16Float)
        .contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR);
    if asked && offered {
        (
            TextureFormat::Rgba16Float,
            wgpu::SurfaceColorSpace::ExtendedSrgbLinear,
        )
    } else {
        (sdr, wgpu::SurfaceColorSpace::Auto)
    }
}

/// The sRGB view a swapchain of `format` is drawn through, where it differs from the format.
pub(super) fn view_format(format: TextureFormat) -> Option<TextureFormat> {
    Some(format.add_srgb_suffix()).filter(|&view| view != format)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(float_spaces: wgpu::SurfaceColorSpaces) -> wgpu::SurfaceCapabilities {
        let entry = |format, color_spaces| wgpu::SurfaceFormatCapabilities {
            format,
            color_spaces,
        };
        wgpu::SurfaceCapabilities {
            format_capabilities: vec![
                entry(
                    TextureFormat::Bgra8UnormSrgb,
                    wgpu::SurfaceColorSpaces::SRGB,
                ),
                entry(TextureFormat::Rgba16Float, float_spaces),
            ],
            ..Default::default()
        }
    }

    #[test]
    fn a_swapchain_is_extended_only_when_asked_and_offered() {
        let sdr = TextureFormat::Bgra8UnormSrgb;
        let plain = (sdr, wgpu::SurfaceColorSpace::Auto);
        let hdr = caps(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR);
        assert_eq!(swapchain_kind(false, sdr, &hdr), plain);
        assert_eq!(
            swapchain_kind(true, sdr, &caps(wgpu::SurfaceColorSpaces::empty())),
            plain
        );
        assert_eq!(
            swapchain_kind(true, sdr, &hdr),
            (
                TextureFormat::Rgba16Float,
                wgpu::SurfaceColorSpace::ExtendedSrgbLinear
            )
        );
    }

    #[test]
    fn a_view_format_is_listed_only_where_it_differs() {
        assert_eq!(
            view_format(TextureFormat::Bgra8Unorm),
            Some(TextureFormat::Bgra8UnormSrgb)
        );
        assert_eq!(view_format(TextureFormat::Bgra8UnormSrgb), None);
        assert_eq!(view_format(TextureFormat::Rgba16Float), None);
    }

    #[test]
    fn a_display_without_a_relative_headroom_shows_nothing_above_white() {
        let range = DisplayRange::from_info(&wgpu::DisplayHdrInfo::default(), false);
        assert_eq!(
            (range.headroom, range.potential, range.extended),
            (1.0, 1.0, false)
        );
        let info = wgpu::DisplayHdrInfo {
            headroom: Some(wgpu::DisplayHeadroom {
                current: Some(3.0),
                potential: Some(16.0),
                reference: None,
            }),
            ..Default::default()
        };
        let range = DisplayRange::from_info(&info, true);
        assert_eq!(
            (range.headroom, range.potential, range.extended),
            (3.0, 16.0, true)
        );
    }
}
