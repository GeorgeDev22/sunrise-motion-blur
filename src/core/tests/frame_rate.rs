//! The blur a steady turn leaves, as the mod works it out frame by frame: the camera's smoothed
//! velocity over the frame's time, times the shutter's share of that time. It must not depend on
//! how fast the game draws, nor on how many of those frames saw new mouse input.

use motion_blur_core::{CameraHistory, CameraVelocity, ChangeClock, Mat4, Settings};
use std::time::{Duration, Instant};

/// A steady strafe at 4.3 blocks a second, drawn every `frame_us` microseconds, with the
/// camera only updated every `input_us` (the mouse's report rate, or every frame). Returns the
/// streak each frame blurs, in blocks (0 when it draws no camera blur).
fn streaks(frame_us: u64, input_us: u64, frames: u64) -> Vec<f32> {
    streaks_paced(|_| frame_us, input_us, frames)
}

/// As `streaks`, with each frame taking `frame_us(frame)` microseconds.
fn streaks_paced(frame_us: impl Fn(u64) -> u64, input_us: u64, frames: u64) -> Vec<f32> {
    let settings = Settings::default();
    let mut camera = CameraHistory::default();
    let mut changes = ChangeClock::default();
    let mut velocity = CameraVelocity::default();
    let start = Instant::now();
    let speed = 4.3;
    let mut time = 0;
    (0..frames)
        .map(|frame| {
            let frame_seconds = frame_us(frame) as f32 / 1e6;
            time += frame_us(frame);
            // The game only sees input as it arrives.
            let seen = time / input_us * input_us;
            let position = [speed * seen as f64 / 1e6, 64.0, 0.0];
            let now = start + Duration::from_micros(time);
            let Some(step) = camera.advance(Mat4::IDENTITY, position) else {
                return 0.0;
            };
            let seconds = if step.changed {
                let seconds = changes.changed(now);
                if let Some(seconds) = seconds {
                    velocity.changed(&Mat4::IDENTITY, &step.reprojection, now, seconds);
                }
                seconds
            } else {
                changes.holding(now)
            };
            if seconds.is_none() {
                velocity.reset();
            }
            velocity
                .reprojection(&Mat4::IDENTITY, frame_seconds)
                .map_or(0.0, |step| {
                    step.camera_motion[0] * settings.exposure(frame_seconds)
                })
        })
        .collect()
}

/// The streak a steady motion should leave: its speed times the shutter.
const EXPECTED: f32 = 4.3 / 120.0;

fn assert_steady(name: &str, streaks: &[f32]) {
    assert_within(name, streaks, 0.05);
}

fn assert_within(name: &str, streaks: &[f32], tolerance: f32) {
    // Skip the first quarter second, while the clock settles on the rate of change. A change
    // is seen a frame late at worst, so the streak may wander by a few percent around its length.
    let settled = streaks.len() / 4;
    for (frame, &streak) in streaks.iter().enumerate().skip(settled) {
        assert!(
            (streak - EXPECTED).abs() < EXPECTED * tolerance,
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
fn uncapped_with_uneven_frames_and_a_1000_hz_mouse() {
    // Frames of 2.5, 4 and 5.5 ms in turn: each change carries one, three or five reports.
    assert_steady(
        "uneven 250 fps, 1000 Hz input",
        &streaks_paced(
            |frame| [2_500, 4_000, 5_500][frame as usize % 3],
            1_000,
            250,
        ),
    );
}

#[test]
fn uncapped_with_a_1000_hz_mouse() {
    assert_steady("500 fps, 1000 Hz input", &streaks(2_000, 1_000, 500));
}

/// Walking while turning, uncapped: the camera moves every frame (its position is
/// interpolated), but turns only when the 125 Hz mouse reports. Returns each frame's turn
/// streak: how far the first entry of `view_proj` reaches back, times the exposure.
fn turn_streaks_while_walking(frame_us: u64, frames: u64) -> Vec<f32> {
    let settings = Settings::default();
    let mut camera = CameraHistory::default();
    let mut changes = ChangeClock::default();
    let mut velocity = CameraVelocity::default();
    let start = Instant::now();
    let frame_seconds = frame_us as f32 / 1e6;
    (0..frames)
        .map(|frame| {
            let time = frame * frame_us;
            let now = start + Duration::from_micros(time);
            let seen = time / 8_000 * 8_000;
            let mut view_proj = Mat4::IDENTITY;
            // Turning at 4.3 a second, as the mouse reports it.
            view_proj.0[0] = 1.0 + 4.3 * seen as f32 / 1e6;
            let position = [4.3 * time as f64 / 1e6, 64.0, 0.0];
            let step = camera.advance(view_proj, position)?;
            if step.changed
                && let Some(seconds) = changes.changed(now)
            {
                velocity.changed(&view_proj, &step.reprojection, now, seconds);
            }
            let blur = velocity.reprojection(&view_proj, frame_seconds)?;
            Some((view_proj.0[0] - blur.previous_view_proj.0[0]) * settings.exposure(frame_seconds))
        })
        .map(|streak| streak.unwrap_or(0.0))
        .collect()
}

#[test]
fn turning_while_walking_blurs_as_turning_standing_still() {
    // Before, each frame took its own step: most steps only walked, and the turn's blur
    // dropped out on them.
    // The turn comes in lumps of one 8 ms report, a few to each 50 ms of memory, so the
    // streak wanders a little more than standing still: 10%, too little to see at 260 fps.
    assert_within(
        "walking at 260 fps",
        &turn_streaks_while_walking(3_846, 520),
        0.10,
    );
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
