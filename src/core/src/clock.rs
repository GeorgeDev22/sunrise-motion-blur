use std::time::{Duration, Instant};

/// A frame further apart from the last than this is a new start (a pause, a loading screen):
/// last frame's picture says nothing about this one.
const GAP: Duration = Duration::from_millis(250);

/// How much of each new frame time goes into the smoothed one. Frame times jitter by a
/// millisecond or two even at a steady rate; following them raw would make the streaks breathe.
const SMOOTHING: f32 = 0.15;

/// Measures the time between frames, smoothed.
#[derive(Debug, Default)]
pub struct FrameClock {
    last: Option<Instant>,
    smoothed: Option<f32>,
}

impl FrameClock {
    /// A frame starts at `now`. Returns the smoothed seconds since the last one, or `None` on the
    /// first frame and after a gap, when there is no motion to blur.
    pub fn tick(&mut self, now: Instant) -> Option<f32> {
        let last = self.last.replace(now);
        let elapsed = now.saturating_duration_since(last?);
        if elapsed > GAP {
            self.smoothed = None;
            return None;
        }
        let seconds = elapsed.as_secs_f32().max(1e-4);
        let smoothed = match self.smoothed {
            Some(previous) => previous + (seconds - previous) * SMOOTHING,
            None => seconds,
        };
        self.smoothed = Some(smoothed);
        Some(smoothed)
    }

    /// Forget the last frame, so the next one starts afresh.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// The longest a frame with nothing new keeps the last change's blur, and how many of that
/// change's intervals it may wait for the next. A mouse reports every 1 to 8 ms; a camera that
/// waits longer than this has stopped, and its blur should go with it.
const HOLD: Duration = Duration::from_millis(50);
const HOLD_INTERVALS: f32 = 2.5;

/// Measures the time between the camera's changes.
///
/// A game drawing faster than the mouse reports sees the camera change only every few frames,
/// each change carrying all the turning since the last. That motion is spread over the time
/// since the last change, not over one frame, so the shutter's share is measured against this
/// time. A change is only seen on the next frame drawn, so the time between changes jitters by
/// a frame while the motion each one carries doesn't: it is smoothed as frame times are.
#[derive(Debug, Default)]
pub struct ChangeClock {
    last: Option<Instant>,
    interval: Option<f32>,
}

impl ChangeClock {
    /// The camera changed at `now`. Returns the seconds since its last change, or `None` on the
    /// first change and after a pause.
    pub fn changed(&mut self, now: Instant) -> Option<f32> {
        let last = self.last.replace(now);
        let elapsed = now.saturating_duration_since(last?);
        let seconds = (elapsed <= GAP).then(|| {
            let seconds = elapsed.as_secs_f32().max(1e-4);
            match self.interval {
                Some(previous) => previous + (seconds - previous) * SMOOTHING,
                None => seconds,
            }
        });
        self.interval = seconds;
        seconds
    }

    /// The camera did not change by `now`. Returns the last change's interval while the next
    /// one may still be on its way, `None` once the camera has stopped.
    pub fn holding(&self, now: Instant) -> Option<f32> {
        let (last, interval) = (self.last?, self.interval?);
        let wait = Duration::from_secs_f32(interval * HOLD_INTERVALS).min(HOLD);
        (now.saturating_duration_since(last) <= wait).then_some(interval)
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn the_first_frame_has_no_time_to_measure() {
        let mut clock = FrameClock::default();
        assert_eq!(clock.tick(Instant::now()), None);
    }

    #[test]
    fn a_steady_rate_reads_as_itself() {
        let mut clock = FrameClock::default();
        let start = Instant::now();
        clock.tick(start);
        let mut seconds = None;
        for frame in 1..=10 {
            seconds = clock.tick(start + ms(16) * frame);
        }
        assert!((seconds.unwrap() - 0.016).abs() < 1e-6);
    }

    #[test]
    fn one_slow_frame_moves_the_time_only_a_little() {
        let mut clock = FrameClock::default();
        let start = Instant::now();
        clock.tick(start);
        clock.tick(start + ms(10));
        let after_hitch = clock.tick(start + ms(60)).unwrap();
        assert!(after_hitch > 0.010 && after_hitch < 0.018, "{after_hitch}");
    }

    #[test]
    fn a_pause_starts_over() {
        let mut clock = FrameClock::default();
        let start = Instant::now();
        clock.tick(start);
        clock.tick(start + ms(10));
        assert_eq!(clock.tick(start + ms(1000)), None);
        assert_eq!(clock.tick(start + ms(1020)), Some(0.020));
    }

    #[test]
    fn a_change_measures_the_time_since_the_last_one() {
        let mut clock = ChangeClock::default();
        let start = Instant::now();
        assert_eq!(clock.changed(start), None);
        let mut seconds = None;
        for change in 1..=10 {
            seconds = clock.changed(start + ms(12) * change);
        }
        assert!((seconds.unwrap() - 0.012).abs() < 1e-6);
    }

    #[test]
    fn frames_with_nothing_new_hold_the_blur_only_while_more_is_coming() {
        let mut clock = ChangeClock::default();
        let start = Instant::now();
        clock.changed(start);
        clock.changed(start + ms(8));
        assert_eq!(clock.holding(start + ms(12)), Some(0.008));
        assert_eq!(clock.holding(start + ms(28)), Some(0.008));
        assert_eq!(clock.holding(start + ms(29)), None);
    }

    #[test]
    fn a_long_hold_is_cut_short() {
        let mut clock = ChangeClock::default();
        let start = Instant::now();
        clock.changed(start);
        clock.changed(start + ms(200));
        assert_eq!(clock.holding(start + ms(250)), Some(0.2));
        assert_eq!(clock.holding(start + ms(251)), None);
    }

    #[test]
    fn a_change_after_a_pause_starts_over() {
        let mut clock = ChangeClock::default();
        let start = Instant::now();
        clock.changed(start);
        assert_eq!(clock.changed(start + ms(1000)), None);
        assert_eq!(clock.holding(start + ms(1001)), None);
        assert_eq!(clock.changed(start + ms(1010)), Some(0.010));
    }
}
