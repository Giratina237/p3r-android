//! What is kept by texture serial goes with its texture. The game does not finalize every texture it makes:
//! its particle effects make new buffer textures each frame and let the objects' memory go instead. Without
//! a Finalize nothing took such a serial out of the serial map, the owners, the family descriptions and the
//! marks of CPU writes. An image over the same storage and shape is shared by all of them, so where the game
//! uses the same memory each frame it never became unused, and its serials piled up for as long as it was.
//!
//! A buffer texture whose object was initialized again is over ([`super::keep::Owners`]). It is let go as by
//! a Finalize once no texture ID names it, and not before [`QUIET`] frames: the replay runs behind the game.
//! Should one still be used after that, it is made again from its memory, which is where its content is.

use super::cache::Cache;
use super::sys;
use std::collections::HashSet;

/// Frames between two walks, so at least so many a serial is kept.
const QUIET: u64 = 240;
/// The room a table keeps whatever it holds.
const FEW: usize = 8192;

#[derive(Default)]
pub struct Forget {
    /// The frame of the last walk, and the serials that were over then.
    at: u64,
    over: Vec<u64>,
    walks: u64,
    said: u64,
    gone: u64,
}

/// Frames between two lines of the tables' sizes.
const SAY: u64 = 3000;

/// Called once a frame or less.
pub fn step(c: &mut Cache, cur: u64) {
    if cur >= c.forget.said.wrapping_add(SAY) {
        c.forget.said = cur;
        let slots: usize = c.own.0.capacity();
        sys::log(&format!(
            "texture tables: {} serials with an image in {} slots, {} owners (room for {slots}), {} + {} written before their image, {} waiting, {} let go in {} walks",
            c.smap.live(),
            c.smap.cap(),
            c.own.0.len(),
            c.cpuw.len(),
            c.tfcpuw.len(),
            c.forget.over.len() + c.own.2.len(),
            c.forget.gone,
            c.forget.walks
        ));
    }
    if cur < c.forget.at.wrapping_add(QUIET) || (c.forget.over.is_empty() && c.own.2.is_empty()) {
        return;
    }
    c.forget.at = cur;
    if crate::vka_env!("DM_VK_TEX_FORGET", 1) == 0 {
        // off, to compare: they wait
        return;
    }
    let over = std::mem::take(&mut c.forget.over);
    c.forget.over = std::mem::take(&mut c.own.2);
    if over.is_empty() {
        return;
    }
    // the textures the IDs name, and the images their slots still show: a slot is not written while the ID's new
    // texture has no image
    let waits: HashSet<u64> = over.iter().copied().collect();
    // SAFETY: a mapped image is live.
    let image = |c: &Cache, s: u64| c.map_get(s).filter(|im| !im.is_null()).map(|im| unsafe { ((*im).serial, (*im).smap_n) });
    let images: HashSet<u64> = over.iter().filter_map(|&s| image(c, s)).map(|(serial, _)| serial).collect();
    let (mut named, mut shown): (HashSet<u64>, HashSet<u64>) = Default::default();
    for i in 0..c.reg.pages.count() {
        let serial = c.reg.pages.at(i).t.serial;
        if waits.contains(&serial) {
            named.insert(serial);
        }
        if let Ok(id) = u32::try_from(c.reg.pages.id(i)) {
            shown.extend(c.slots.iter().filter_map(|s| s.get(id)).map(|(_, serial)| serial).filter(|s| images.contains(s)));
        }
    }
    let mut gone = 0;
    for s in over {
        let last = image(c, s).is_some_and(|(serial, textures)| textures <= 1 && shown.contains(&serial));
        if last || named.contains(&s) {
            // looked at again
            c.forget.over.push(s);
            continue;
        }
        c.over(s);
        gone += 1;
    }
    // the room of a long stay is given back
    if c.own.0.capacity() > 4 * c.own.0.len().max(FEW) {
        c.own.0.shrink_to(2 * c.own.0.len());
    }
    for t in [&mut c.cpuw, &mut c.tfcpuw] {
        if t.capacity() > 4 * t.len().max(FEW) {
            t.shrink_to(2 * t.len());
        }
    }
    let f = &mut c.forget;
    f.walks += 1;
    f.gone += gone;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::tex::registry::TexObj;
    use crate::gfx::vka::tex::Img;

    /// `n` buffer textures the game makes in the same objects and never finalizes. Those of `shared` take the
    /// image of the same storage, as [`super::super::get::get`] does.
    fn effects(c: &mut Cache, from: u64, n: u64, shared: *mut Img) {
        for s in from..from + n {
            c.init(s, 0x4000 + (s % 1000) as usize * 0x80, None, true);
            c.cpuw_take(s, true);
            // SAFETY: shared is live.
            unsafe { (*shared).refs += 1 };
            c.map_put(s, shared);
        }
    }

    #[test]
    fn textures_over_one_image_in_use_do_not_pile_up() {
        let _g = sys::test_lock();
        let mut c = Cache::new();
        let im = Cache::img_new();
        // SAFETY: im is this test's own.
        unsafe { (*im).refs = 1 };
        let mut serial = 1;
        let mut most = 0;
        // an hour of the effects at 25 frames a second
        for frame in 1..90_000u64 {
            effects(&mut c, serial, 48, im);
            serial += 48;
            step(&mut c, frame);
            most = most.max(c.own.0.len() + c.cpuw.len() + c.smap.live());
        }
        assert!(most < 90_000, "{most} entries");
        assert!(c.smap.cap() <= 1 << 18, "{} slots", c.smap.cap());
        assert!(c.forget.over.len() + c.own.2.len() < 25_000);
        // the image stays, with a reference for each serial left and its own
        // SAFETY: im is live.
        assert_eq!(unsafe { (*im).refs } as usize, c.smap.live() + 1);
        assert_eq!(c.map_get(serial - 1), Some(im));
    }

    #[test]
    fn a_serial_still_in_use_is_kept() {
        let _g = sys::test_lock();
        let mut c = Cache::new();
        // 1: its object stands; 2: not a buffer texture; 3: a texture ID names it; 4: nothing does, and its
        // format was refused
        c.init(1, 0x9000, None, true);
        c.init(2, 0x9100, None, false);
        c.init(3, 0x9100, None, true);
        c.init(4, 0x9100, None, true);
        c.map_put(4, std::ptr::null_mut());
        c.init(5, 0x9100, None, true);
        for s in 1..=5 {
            c.cpuw_take(s, true);
        }
        c.reg.pages.add(5).unwrap().t = TexObj { serial: 3, ..Default::default() };
        // over since the first walk, taken at the second
        step(&mut c, 300);
        assert_eq!(c.own.0.len(), 5);
        step(&mut c, 400);
        assert_eq!(c.own.0.len(), 5, "too soon after the last walk");
        step(&mut c, 600);
        let left = |c: &Cache| (1..=5).filter(|s| c.own.0.contains_key(s)).collect::<Vec<u64>>();
        assert_eq!(left(&c), [1, 2, 3, 5]);
        assert!(c.cpuw.contains(&3) && !c.cpuw.contains(&4) && c.map_get(4).is_none());
        // the texture ID goes to another texture: the serial is let go at the next walk
        c.reg.pages.add(5).unwrap().t = TexObj { serial: 5, ..Default::default() };
        step(&mut c, 900);
        assert_eq!(left(&c), [1, 2, 5]);
    }

    #[test]
    fn a_finalized_texture_is_not_over_a_second_time() {
        let _g = sys::test_lock();
        let mut c = Cache::new();
        c.init(1, 0x9000, None, true);
        assert!(c.release(1, 0x9000, 0, |_, _| true));
        c.init(2, 0x9000, None, true);
        assert!(c.own.2.is_empty());
    }

    #[test]
    fn an_image_a_slot_still_shows_stays() {
        let _g = sys::test_lock();
        let mut c = Cache::new();
        let im = Cache::img_new();
        // SAFETY: im is this test's own.
        unsafe { ((*im).refs, (*im).serial) = (1, 5) };
        c.map_put(5, im);
        // texture ID 7 has a new texture, 6, that has no image yet: its slot shows 5's
        let t = TexObj { serial: 6, ..Default::default() };
        c.reg.register(7, Some(&t), None, false, 0);
        c.slots[0].put(7, 0x21, 5);
        c.init(5, 0x4000, None, true);
        c.init(6, 0x4000, None, true);
        for frame in 1..2000 {
            step(&mut c, frame);
        }
        assert_eq!(c.map_get(5), Some(im));
        c.slots[0].put(7, 0x22, 6);
        for frame in 2000..3000 {
            step(&mut c, frame);
        }
        assert_eq!(c.map_get(5), None);
    }
}
