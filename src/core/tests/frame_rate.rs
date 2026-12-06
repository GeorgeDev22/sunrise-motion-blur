//! The blur a steady turn leaves, as the mod works it out frame by frame: the camera's motion
//! since its last change times the shutter's share of the time that took. It must not depend on
//! how fast the game draws, nor on how many of those frames saw new mouse input.

use motion_blur_core::{CameraHistory, ChangeClock, Mat4, Settings};
use std::time::{Duration, Instant};

/// A steady strafe at 4.3 blocks a second, drawn every `frame_us` microseconds, with the
/// camera only updated every `input_us` (the mouse's report rate, or every frame). Returns the
/// streak each frame blurs, in blocks (0 when it draws no camera blur).
fn streaks(frame_us: u64, input_us: u64, frames: u64) -> Vec<f32> {
    let settings = Settings::default();
    let mut camera = CameraHistory::default();
    let mut changes = ChangeClock::default();
    let start = Instant::now();
    let speed = 4.3;
    (0..frames)
        .map(|frame| {
            let time = frame * frame_us;
            // The game only sees input as it arrives.
            let seen = time / input_us * input_us;
            let position = [speed * seen as f64 / 1e6, 64.0, 0.0];
            let now = start + Duration::from_micros(time);
            let Some(step) = camera.advance(Mat4::IDENTITY, position) else {
                return 0.0;
            };
            let seconds = if step.changed {
                changes.changed(now)
            } else {
                changes.holding(now)
            };
            seconds.map_or(0.0, |seconds| {
                step.reprojection.camera_motion[0] * settings.exposure(seconds)
            })
        })
        .collect()
}

/// The streak a steady motion should leave: its speed times the shutter.
const EXPECTED: f32 = 4.3 / 120.0;

fn assert_steady(name: &str, streaks: &[f32]) {
    // Skip the first quarter second, while the clock settles on the rate of change. A change
    // is seen a frame late at worst, so the streak may wander by a few percent around its length.
    let settled = streaks.len() / 4;
    for (frame, &streak) in streaks.iter().enumerate().skip(settled) {
        assert!(
            (streak - EXPECTED).abs() < EXPECTED * 0.05,
            "{name}: frame {frame} streak {streak}, expected {EXPECTED}"
        );
    }
}

#[test]
fn sixty_fps_with_input_every_frame() {
    assert_steady("60 fps", &streaks(16_667, 16_667, 60));
}

#[test]
fn one_hundred_forty_four_fps_with_input_every_frame() {
    assert_steady("144 fps", &streaks(6_944, 6_944, 144));
}

#[test]
fn uncapped_with_a_125_hz_mouse() {
    // 260 fps and the camera updated every 8 ms: two or three frames in a row see the same
    // camera, and each change carries all the motion since the last one.
    assert_steady("260 fps, 125 Hz input", &streaks(3_846, 8_000, 260));
}

#[test]
fn uncapped_with_a_1000_hz_mouse() {
    assert_steady("500 fps, 1000 Hz input", &streaks(2_000, 1_000, 500));
}

#[test]
fn the_blur_stops_soon_after_the_camera_does() {
    let mut camera = CameraHistory::default();
    let mut changes = ChangeClock::default();
    let start = Instant::now();
    for frame in 0..10u64 {
        let now = start + Duration::from_millis(4 * frame);
        let step = camera.advance(Mat4::IDENTITY, [frame as f64 * 0.02, 64.0, 0.0]);
        if step.is_some_and(|s| s.changed) {
            changes.changed(now);
        }
    }
    // The camera stopped at 36 ms; it changed every 4 ms, so 10 ms later the blur is gone.
    let stopped = start + Duration::from_millis(36);
    assert!(
        changes
            .holding(stopped + Duration::from_millis(8))
            .is_some()
    );
    assert!(
        changes
            .holding(stopped + Duration::from_millis(11))
            .is_none()
    );
}
