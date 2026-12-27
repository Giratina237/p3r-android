//! Whether an output plays static: a report of "radio noise for a minute" leaves nothing in the counts of
//! missing sound. The output side adds what it plays; the watchdog reads the verdict and logs it.

use std::sync::atomic::{AtomicI16, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::OnceLock;

/// One verdict's frames: a second at 48 kHz.
const WINDOW: u64 = 48_000;
/// The mean step from sample to sample against the mean sample, in percent, from which a second counts as
/// static. Music and speech lie at 5 to 40, white noise up to 14 kHz at about 100.
const STATIC: u64 = 55;
/// The quietest mean sample that counts (about -44 dB).
const QUIET: u64 = 200;
/// Static seconds in a row before it is said.
const SAID_AFTER: u32 = 3;

/// The first channel's sums of one window. One thread at a time adds.
#[derive(Default)]
pub struct Noise {
    frames: AtomicU64,
    level: AtomicU64,
    step: AtomicU64,
    last: AtomicU32,
    /// Static seconds in a row up to the last window, and that window's percent and mean sample.
    seconds: AtomicU32,
    percent: AtomicU32,
    mean: AtomicU32,
}

impl Noise {
    /// Frames of `ch` channels that are played.
    pub fn add(&self, pcm: &[i16], ch: usize) {
        let (mut level, mut step, mut last) = (0u64, 0u64, self.last.load(Relaxed) as i32);
        for f in pcm.chunks_exact(ch.max(1)) {
            let x = i32::from(f[0]);
            level += u64::from(x.unsigned_abs());
            step += u64::from((x - last).unsigned_abs());
            last = x;
        }
        self.last.store(last as u32, Relaxed);
        let n = self.frames.load(Relaxed) + (pcm.len() / ch.max(1)) as u64;
        level += self.level.load(Relaxed);
        step += self.step.load(Relaxed);
        if n < WINDOW {
            self.frames.store(n, Relaxed);
            self.level.store(level, Relaxed);
            self.step.store(step, Relaxed);
            return;
        }
        let (mean, percent) = (level / n, step * 100 / level.max(1));
        self.percent.store(percent as u32, Relaxed);
        self.mean.store(mean as u32, Relaxed);
        let seconds = if mean >= QUIET && percent >= STATIC { self.seconds.load(Relaxed) + 1 } else { 0 };
        self.seconds.store(seconds, Relaxed);
        self.frames.store(0, Relaxed);
        self.level.store(0, Relaxed);
        self.step.store(0, Relaxed);
    }

    /// What is new to say; `said` is the static seconds last seen by the caller, 0 when none was said.
    pub fn news(&self, said: &mut u32) -> Option<String> {
        let s = self.seconds.load(Relaxed);
        if s >= SAID_AFTER {
            let new = *said == 0;
            *said = s;
            return new.then(|| format!("plays static: {s} s so far (steps {} % of the level, mean sample {})", self.percent.load(Relaxed), self.mean.load(Relaxed)));
        }
        let before = std::mem::take(said);
        (before != 0).then(|| format!("static over after about {before} s"))
    }
}

/// A few seconds of an output's samples as the game gave them, kept for the file that is written when it
/// plays static. The output side writes; the watchdog arms it and takes them.
#[derive(Default)]
pub struct Tap {
    pcm: OnceLock<Box<[AtomicI16]>>,
    /// The next sample's place; at the end, and before it is armed, nothing is kept.
    at: AtomicUsize,
}

impl Tap {
    /// Keeps the next `samples` samples. Once a run.
    pub fn arm(&self, samples: usize) {
        self.pcm.get_or_init(|| (0..samples).map(|_| AtomicI16::new(0)).collect());
    }

    pub fn add(&self, bytes: &[u8]) {
        let Some(pcm) = self.pcm.get() else { return };
        let at = self.at.load(Relaxed);
        if at >= pcm.len() {
            return;
        }
        let mut n = 0;
        for (b, to) in bytes.chunks_exact(2).zip(&pcm[at..]) {
            to.store(i16::from_le_bytes([b[0], b[1]]), Relaxed);
            n += 1;
        }
        self.at.store(at + n, Release);
    }

    /// The samples, once, when all are there; `taken` is the caller's.
    pub fn take(&self, taken: &mut bool) -> Option<Vec<u8>> {
        let pcm = self.pcm.get().filter(|p| !*taken && self.at.load(Acquire) >= p.len())?;
        *taken = true;
        Some(pcm.iter().flat_map(|s| s.load(Relaxed).to_le_bytes()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(n: &Noise, seconds: usize, mut x: impl FnMut(usize) -> i16) {
        let pcm: Vec<i16> = (0..seconds * WINDOW as usize).flat_map(|i| [x(i), 0]).collect();
        pcm.chunks(480).for_each(|c| n.add(c, 2));
    }

    #[test]
    fn the_tap_keeps_what_follows_once() {
        let (t, mut taken) = (Tap::default(), false);
        t.add(&[9, 9]);
        assert_eq!(t.take(&mut taken), None);
        t.arm(3);
        t.add(&[1, 0, 2, 0]);
        assert_eq!(t.take(&mut taken), None);
        t.add(&[3, 0, 4, 0]);
        t.add(&[5, 0]);
        assert_eq!(t.take(&mut taken), Some(vec![1, 0, 2, 0, 3, 0]));
        assert_eq!(t.take(&mut taken), None);
    }

    #[test]
    fn static_is_told_from_music_and_silence() {
        let (n, mut said) = (Noise::default(), 0);
        // tones of 440 Hz and 3 kHz
        let tone = |i: usize| ((i as f64 * 0.0576).sin() * 8000.0 + (i as f64 * 0.3927).sin() * 2000.0) as i16;
        play(&n, 5, tone);
        assert_eq!(n.news(&mut said), None);
        let mut s = 1u32;
        let mut hiss = |_: usize| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 16) as i16 / 8
        };
        play(&n, 2, &mut hiss);
        assert_eq!(n.news(&mut said), None);
        play(&n, 2, &mut hiss);
        assert!(n.news(&mut said).unwrap().starts_with("plays static: 4 s"));
        play(&n, 6, &mut hiss);
        assert_eq!(n.news(&mut said), None);
        play(&n, 1, |_| 0);
        assert_eq!(n.news(&mut said).as_deref(), Some("static over after about 10 s"));
        // hiss too quiet to hear
        play(&n, 5, |i| if i % 2 == 0 { 40 } else { -40 });
        assert_eq!(n.news(&mut said), None);
    }
}
