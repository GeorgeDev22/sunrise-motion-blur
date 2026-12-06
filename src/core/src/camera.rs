use crate::Mat4;

/// A camera that jumped further than this in one frame was teleported (a portal, an ender
/// pearl, `/tp`): smearing the whole screen across the jump would look broken.
const TELEPORT_BLOCKS: f64 = 16.0;

/// How to find where a point on screen was last frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reprojection {
    /// Last frame's camera-relative world to clip space.
    pub previous_view_proj: Mat4,
    /// How far the camera moved since last frame, in blocks: a point at camera-relative `p` now
    /// was at `p + camera_motion` relative to last frame's camera.
    pub camera_motion: [f32; 3],
}

impl Reprojection {
    /// The camera standing still at `view_proj`: every point is where it was.
    pub fn still(view_proj: Mat4) -> Self {
        Self {
            previous_view_proj: view_proj,
            camera_motion: [0.0; 3],
        }
    }

    /// Whether the camera neither moved nor turned.
    pub fn is_still(&self, view_proj: &Mat4) -> bool {
        self.camera_motion == [0.0; 3] && self.previous_view_proj == *view_proj
    }
}

/// One frame's camera, against the ones before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    /// How to reach the camera before its last change. On a frame where it changed, that is
    /// last frame; on one where it didn't, it is the same as on the frame that changed it.
    pub reprojection: Reprojection,
    /// How far the camera moved since last frame, in blocks: zero when it didn't change.
    pub frame_motion: [f32; 3],
    /// Whether the camera moved or turned since last frame.
    pub changed: bool,
}

/// The camera over the last frames.
///
/// A game drawing faster than the mouse reports draws runs of frames with the very same camera,
/// and then one that has caught up with all the turning since. So the history keeps the last
/// change, not only the last frame: a frame with nothing new reprojects to where the camera
/// came from, as the frame that changed it did.
#[derive(Debug, Default)]
pub struct CameraHistory {
    last: Option<(Mat4, [f64; 3])>,
    change: Option<Reprojection>,
}

impl CameraHistory {
    /// This frame's camera: `view_proj` (camera-relative, without jitter) at `position` in the
    /// world. Returns how it relates to the frames before, or `None` when there is no usable
    /// last frame (the first one, or after a teleport).
    pub fn advance(&mut self, view_proj: Mat4, position: [f64; 3]) -> Option<Step> {
        let Some((last_view_proj, last_position)) = self.last.replace((view_proj, position)) else {
            self.change = None;
            return None;
        };
        if last_view_proj == view_proj && last_position == position {
            return Some(Step {
                reprojection: self.change.unwrap_or(Reprojection::still(view_proj)),
                frame_motion: [0.0; 3],
                changed: false,
            });
        }
        let motion = [0, 1, 2].map(|i| position[i] - last_position[i]);
        let distance = motion.iter().map(|d| d * d).sum::<f64>().sqrt();
        if distance > TELEPORT_BLOCKS {
            self.change = None;
            return None;
        }
        let reprojection = Reprojection {
            previous_view_proj: last_view_proj,
            camera_motion: motion.map(|d| d as f32),
        };
        self.change = Some(reprojection);
        Some(Step {
            reprojection,
            frame_motion: reprojection.camera_motion,
            changed: true,
        })
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_motion_is_this_camera_minus_the_last() {
        let mut history = CameraHistory::default();
        assert_eq!(history.advance(Mat4::IDENTITY, [100.0, 64.0, -20.0]), None);
        let step = history
            .advance(Mat4::IDENTITY, [100.5, 64.0, -21.0])
            .unwrap();
        assert!(step.changed);
        assert_eq!(step.reprojection.camera_motion, [0.5, 0.0, -1.0]);
        assert_eq!(step.frame_motion, [0.5, 0.0, -1.0]);
    }

    #[test]
    fn far_from_the_origin_the_motion_keeps_its_precision() {
        let mut history = CameraHistory::default();
        history.advance(Mat4::IDENTITY, [29_999_000.0, 64.0, 0.0]);
        let step = history
            .advance(Mat4::IDENTITY, [29_999_000.001, 64.0, 0.0])
            .unwrap();
        assert!((step.reprojection.camera_motion[0] - 0.001).abs() < 1e-6);
    }

    #[test]
    fn a_teleport_is_not_blurred() {
        let mut history = CameraHistory::default();
        history.advance(Mat4::IDENTITY, [0.0, 64.0, 0.0]);
        assert_eq!(history.advance(Mat4::IDENTITY, [500.0, 64.0, 0.0]), None);
        assert!(
            history
                .advance(Mat4::IDENTITY, [500.2, 64.0, 0.0])
                .is_some()
        );
    }

    #[test]
    fn a_camera_that_stays_put_is_still() {
        let mut history = CameraHistory::default();
        history.advance(Mat4::IDENTITY, [1.0, 2.0, 3.0]);
        let step = history.advance(Mat4::IDENTITY, [1.0, 2.0, 3.0]).unwrap();
        assert!(!step.changed);
        assert!(step.reprojection.is_still(&Mat4::IDENTITY));
    }

    #[test]
    fn a_frame_with_nothing_new_keeps_the_last_change() {
        // Drawing faster than the mouse reports: the camera turns, then two frames see the
        // same camera, then it turns again from there.
        let turned = Mat4([2.0; 16]);
        let again = Mat4([3.0; 16]);
        let mut history = CameraHistory::default();
        history.advance(Mat4::IDENTITY, [0.0; 3]);
        let change = history.advance(turned, [0.0; 3]).unwrap();
        assert!(change.changed);
        assert_eq!(change.reprojection.previous_view_proj, Mat4::IDENTITY);
        for _ in 0..2 {
            let same = history.advance(turned, [0.0; 3]).unwrap();
            assert!(!same.changed);
            assert_eq!(same.reprojection, change.reprojection);
            assert_eq!(same.frame_motion, [0.0; 3]);
        }
        let next = history.advance(again, [0.0; 3]).unwrap();
        assert!(next.changed);
        assert_eq!(next.reprojection.previous_view_proj, turned);
    }
}
