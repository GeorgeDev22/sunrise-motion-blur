//! How fast the camera turns and moves, smoothed over time.
//!
//! A game drawing faster than the mouse reports sees lumpy camera steps: one frame catches up
//! with two reports, the next with none, the next with one. Walking makes it worse: the camera
//! moves every frame but turns only on the frames a report came in, so most steps carry no
//! turn at all. Blurring each frame by its own step makes the streak flicker between long and
//! nothing, and a flickering streak reads as a faint one (or none, on the move). So the blur
//! follows the camera's velocity instead: its recent motion over the time it took, weighted
//! the same per second at any frame rate (as PolyBlur does), and each frame is blurred by that.

use crate::{Mat4, Reprojection};
use std::time::Instant;

/// How long the camera's motion counts towards its velocity: motion this long ago weighs
/// 1/e of the latest. Long enough to even out a 125 Hz mouse at any frame rate (to within 5%),
/// short enough that the blur follows a flick.
const MEMORY_SECONDS: f32 = 0.05;

/// The camera's recent motion and the time it took, each fading with age; their ratio is its
/// velocity. Keeping the two apart, rather than averaging per-step velocities, weighs every
/// step by its time: a step of three reports over one frame and one of none over the next
/// average out exactly.
#[derive(Debug, Default)]
pub struct CameraVelocity {
    motion: Option<Motion>,
    last_change: Option<Instant>,
}

#[derive(Clone, Copy, Debug)]
struct Motion {
    turn: [f32; 16],
    travel: [f32; 3],
    seconds: f32,
}

impl CameraVelocity {
    /// The camera changed at `now`: `step` reaches back to where it was at its last change.
    /// The step is divided by the real time since then, not a smoothed one, or uneven frames
    /// would make an even motion look uneven; `usual` stands in for the first change, and for a
    /// pause much longer than usual.
    pub fn changed(&mut self, view_proj: &Mat4, step: &Reprojection, now: Instant, usual: f32) {
        let since = self
            .last_change
            .map(|last| now.duration_since(last).as_secs_f32())
            .filter(|&since| since <= usual * 4.0);
        self.last_change = Some(now);
        let seconds = since.unwrap_or(usual).max(1e-4);
        let keep = (-seconds / MEMORY_SECONDS).exp();
        // The newest step is spread over its own time, so a long one fades over its length too,
        // as if the motion had been measured continuously: the same weights at any frame rate.
        let weight = (1.0 - keep) * MEMORY_SECONDS / seconds;
        let old = self.motion.unwrap_or(Motion {
            turn: [0.0; 16],
            travel: [0.0; 3],
            seconds: 0.0,
        });
        self.motion = Some(Motion {
            turn: std::array::from_fn(|i| {
                old.turn[i] * keep + (step.previous_view_proj.0[i] - view_proj.0[i]) * weight
            }),
            travel: std::array::from_fn(|i| old.travel[i] * keep + step.camera_motion[i] * weight),
            seconds: old.seconds * keep + seconds * weight,
        });
    }

    /// Where the camera, moving at its velocity, was `seconds` before `view_proj`: the frame's
    /// blur, as one even step. `None` before it has moved.
    pub fn reprojection(&self, view_proj: &Mat4, seconds: f32) -> Option<Reprojection> {
        let motion = self.motion?;
        let share = seconds / motion.seconds;
        Some(Reprojection {
            previous_view_proj: Mat4(std::array::from_fn(|i| {
                view_proj.0[i] + motion.turn[i] * share
            })),
            camera_motion: motion.travel.map(|d| d * share),
        })
    }

    pub fn reset(&mut self) {
        self.motion = None;
        self.last_change = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn step(previous: f32, motion: f32) -> Reprojection {
        Reprojection {
            previous_view_proj: Mat4([previous; 16]),
            camera_motion: [motion, 0.0, 0.0],
        }
    }

    /// Feeds `velocity` one change per entry of `changes`: (seconds since the last, step).
    fn feed(velocity: &mut CameraVelocity, changes: impl IntoIterator<Item = (f32, Reprojection)>) {
        let mut now = Instant::now();
        for (seconds, step) in changes {
            now += Duration::from_secs_f32(seconds);
            velocity.changed(&Mat4([0.0; 16]), &step, now, seconds);
        }
    }

    #[test]
    fn a_steady_motion_reads_as_its_own_rate() {
        let mut velocity = CameraVelocity::default();
        let now = Mat4([0.0; 16]);
        // 0.01 per 4 ms: 2.5 per second.
        feed(&mut velocity, (0..20).map(|_| (0.004, step(0.01, 0.01))));
        let one_frame = velocity.reprojection(&now, 0.004).unwrap();
        assert!((one_frame.previous_view_proj.0[0] - 0.01).abs() < 1e-5);
        assert!((one_frame.camera_motion[0] - 0.01).abs() < 1e-5);
    }

    #[test]
    fn lumpy_steps_smooth_to_the_average() {
        // Steps of 2, 0 (no change, so no sample) and 1 report over equal frames come in as
        // a step of two reports over one frame time and one over two: the same rate twice.
        let mut velocity = CameraVelocity::default();
        let now = Mat4([0.0; 16]);
        feed(
            &mut velocity,
            (0..30).flat_map(|_| [(0.004, step(0.0, 0.02)), (0.008, step(0.0, 0.01))]),
        );
        let rate = velocity.reprojection(&now, 1.0).unwrap().camera_motion[0];
        assert!((rate - 2.5).abs() < 2.5 * 0.35, "{rate}");
    }

    #[test]
    fn it_smooths_alike_in_time_at_any_frame_rate() {
        // 50 ms at rest, then 50 ms at a steady speed, measured at 60 and at 240 changes a
        // second: both have come the same way.
        let after = |hz: f32| {
            let mut velocity = CameraVelocity::default();
            let now = Mat4([0.0; 16]);
            let rest = (0..(0.05 * hz) as usize).map(|_| (1.0 / hz, step(0.0, 0.0)));
            let moving = (0..(0.05 * hz) as usize).map(|_| (1.0 / hz, step(0.0, 1.0 / hz)));
            feed(&mut velocity, rest.chain(moving));
            velocity.reprojection(&now, 1.0).unwrap().camera_motion[0]
        };
        assert!(
            (after(60.0) - after(240.0)).abs() < 0.02,
            "{} {}",
            after(60.0),
            after(240.0)
        );
    }
}
