//! The tables of a wide machine, whose halves have 48 bits of address each (docs/interfaces.md, section 8).
//!
//! Each half has a top table with all of its 512 parts of 512 GiB, in ARM's order: a set's root for the low half, and `high_root`. The
//! CPU has one top table for both, and each of its parts belongs to one: the monitor, the kernel once it has had a page there or in
//! the one before, or else the programs. What another has there is done by hand. So a set has a third one, its **top**, which has the entries of whoever
//! a part belongs to, and which the CPU uses.

use alloc::boxed::Box;

use el1::wide::{HIGH, PART, to_x86};

use super::{Hardware, LINE, PRESENT, SETS, Shadow, WORDS, is_high, ones};

#[derive(Debug)]
pub(super) struct Wide {
    /// Of each part of x86's: whether it is the kernel's.
    kernels: [bool; WORDS],
    /// How often that has changed.
    changes: u64,
    /// The frame of each set's top.
    tops: [usize; SETS],
}

/// The part of x86's that has this ARM address, if there is one.
fn part(va: u64) -> Option<usize> {
    to_x86(va).map(|at| (at >> PART) as usize % WORDS)
}

/// The ARM address where a part begins, of the low half or of the high one.
const fn start(high: bool, index: usize) -> u64 {
    let start = (index as u64) << PART;
    if high { HIGH | start } else { start }
}

impl Wide {
    /// Whether an access to `va`, with EL0's rights or not, can be the CPU's once it is mapped: the constant that is added leads there,
    /// and the part is not another's. One that is nobody's yet goes to the kernel if it asks.
    pub(super) fn has(&self, reserved: Option<(usize, u64)>, va: u64, user: bool) -> bool {
        let Some(part) = part(va).filter(|_| user != is_high(va)) else {
            return false;
        };
        !reserved.is_some_and(|(index, _)| index == part) && (is_high(va) || !self.kernels[part])
    }
}

impl Shadow {
    /// Has the tables be those of a wide machine, before any address space is entered.
    pub fn widen<H: Hardware>(&mut self, h: &H) {
        assert!(self.sets.iter().all(|set| set.key.is_none()), "in use");
        self.halves.bits = 48;
        self.wide = Some(Box::new(Wide {
            kernels: [false; WORDS],
            changes: 0,
            tops: [0; SETS],
        }));
        // It is in each top.
        self.clear(h, self.high_root, !0);
    }

    /// How often it has changed what [`Shadow::parts_of`] gives, from 1 on, or 0 if the machine isn't wide.
    pub fn parts_changed(&self) -> u64 {
        self.wide.as_ref().map_or(0, |wide| wide.changes + 1)
    }

    /// For the part of so many of each half: whether units may do accesses with the rights of EL0 there, and whether they may do EL1's to
    /// the high half with the pages of programs open. Both from any address of the part to 4 KiB on.
    pub fn parts_of(&self, index: usize) -> [bool; 2] {
        let Some(wide) = &self.wide else {
            return [false; 2];
        };
        let is_reserved = |part| self.reserved.is_some_and(|(index, _)| index == part);
        let is_programs =
            |index| part(start(false, index)).is_some_and(|p| !is_reserved(p) && !wide.kernels[p]);
        let is_kernels = |index| part(start(true, index)).is_some_and(|p| wide.kernels[p]);
        [
            // Behind the half's end is no address of x86's.
            is_programs(index) && (index + 1 == WORDS || is_programs(index + 1)),
            is_kernels(index) && index + 1 < WORDS && is_kernels(index + 1),
        ]
    }

    /// Whether the kernel's pages are where x86's address `at` is, and not a program's or the monitor's.
    pub fn is_kernels(&self, at: u64) -> bool {
        let part = (at >> PART) as usize % WORDS;
        self.wide.as_ref().is_some_and(|wide| wide.kernels[part])
    }

    /// Which part of the high half is there, if one is.
    fn high_part(&self, part: usize) -> Option<usize> {
        (0..WORDS).find(|&index| self::part(start(true, index)) == Some(part))
    }

    /// The frame of a set's top, in a wide machine.
    pub(super) fn top(&self, set: usize) -> Option<usize> {
        self.wide.as_ref().map(|wide| wide.tops[set])
    }

    pub(super) fn set_top(&mut self, set: usize, frame: usize) {
        if let Some(wide) = &mut self.wide {
            wide.tops[set] = frame;
        }
    }

    /// Takes all out of a set's root, and out of its top. The TLB is the caller's to see to.
    pub(super) fn empty_wide<H: Hardware>(&mut self, h: &H, set: usize) {
        let (Some(wide), root) = (&self.wide, self.sets[set].root) else {
            return;
        };
        for line in ones(h.load(self.filled(root))) {
            for index in line * LINE..(line + 1) * LINE {
                if h.load(self.word(root, index)) & PRESENT == 0 {
                    continue;
                }
                if let Some(part) = part(start(false, index)).filter(|&part| !wide.kernels[part]) {
                    h.store(self.word(wide.tops[set], part), 0);
                }
            }
        }
        self.clear(h, root, !0);
    }

    /// Makes a set's top anew from the two roots.
    pub(super) fn renew_top<H: Hardware>(&mut self, h: &H, set: usize) {
        let (Some(wide), root) = (&self.wide, self.sets[set].root) else {
            return;
        };
        let top = wide.tops[set];
        let mut now = [0; WORDS];
        for (high, table) in [(false, root), (true, self.high_root)] {
            for line in ones(h.load(self.filled(table))) {
                for index in line * LINE..(line + 1) * LINE {
                    if let Some(part) =
                        part(start(high, index)).filter(|&part| wide.kernels[part] == high)
                    {
                        now[part] = h.load(self.word(table, index));
                    }
                }
            }
        }
        if let Some((part, value)) = self.reserved {
            now[part] = value;
        }
        for (part, &entry) in now.iter().enumerate() {
            if h.load(self.word(top, part)) != entry {
                self.put(h, top, part, entry);
            }
        }
    }

    /// A root has a new entry, which leads to `va`: the top in use gets it too.
    pub(super) fn put_top<H: Hardware>(&mut self, h: &H, va: u64, entry: u64) {
        let now = self.now;
        let (Some(wide), Some(part)) = (&mut self.wide, part(va)) else {
            return;
        };
        let is_new = is_high(va) && !wide.kernels[part];
        // With the one behind it, so that one test does for all of a page from an address on.
        let behind = Some((part + 1) % WORDS)
            .filter(|&next| is_new && self.reserved.is_none_or(|(index, _)| index != next));
        if is_new {
            wide.changes += 1;
            for part in [Some(part), behind].into_iter().flatten() {
                wide.kernels[part] = true;
            }
        }
        let top = wide.tops[now];
        let mut had = h.load(self.word(top, part)) & PRESENT != 0;
        self.put(h, top, part, entry);
        if let Some(next) = behind {
            let index = self.high_part(next);
            let entry = index.map_or(0, |index| h.load(self.word(self.high_root, index)));
            had |= h.load(self.word(top, next)) & PRESENT != 0;
            self.put(h, top, next, entry);
        }
        if is_high(va) {
            self.high_time += 1;
            self.sets[now].high = self.high_time;
        }
        if is_new {
            // Programs may have had pages there.
            if had {
                h.forget_space();
            }
            for (n, set) in self.sets.iter_mut().enumerate() {
                set.stale |= n != now;
            }
        }
    }
}
