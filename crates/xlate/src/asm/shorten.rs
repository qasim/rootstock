//! The last pass over a unit's code: a jump that goes no more than 127 bytes takes two bytes.
//!
//! An emitter doesn't know how far it is to a place whose code comes later, so each jump begins with four bytes for the
//! distance. Here those that need one lose the others, and all behind them moves up: once, at the end. The other distances
//! follow, and so do the prefixes that align an exit's displacement. [`Moves`] is for whoever has noted places in the code.
//!
//! Hot path: a walk over the unit's jumps and exits, and one copy of the code between them.

use alloc::vec::Vec;
use core::ops::Range;

use unit::BEGINS_AT;

use super::{Asm, CS};

/// A unit with so many pieces stays as it is, and later ones are not noted. A few hundred are usual; a page full of
/// switches has twenty thousand, and lists of them are not worth their memory.
pub(super) const MOST: usize = 2048;

/// A piece of code that depends on where things are.
#[derive(Clone, Copy, Debug)]
pub(super) struct Loose {
    /// Where it ends.
    pub(super) end: u32,
    pub(super) kind: Kind,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    /// A jump inside the unit, with four bytes for the distance. If that is 0, a relocation gives it.
    Jump,
    /// A call, which has no shorter form, or a jump whose distance the cache writes.
    Long,
    /// A jump with one byte for the distance.
    Skip,
    /// So many prefixes in front of an instruction with a displacement that has to be 4-aligned, which is so many bytes
    /// `behind` the instruction's start.
    Prefixes { count: u8, behind: u8 },
    /// So many bytes of NOPs in front of a jump, whose last byte is to lie in this quarter of 16 bytes: [`Asm::jump_in`].
    Quarter { count: u8, quarter: u8 },
    /// So many bytes of NOPs in front of a loop of a few instructions, which is to lie in one line: [`Asm::head`].
    Head { count: u8 },
}

/// Places from `from` on are now `by` bytes nearer to the start.
#[derive(Clone, Copy, Debug)]
struct Cut {
    from: u32,
    by: u32,
}

/// Where the places in the code are now.
#[derive(Clone, Debug, Default)]
pub(crate) struct Moves {
    cuts: Vec<Cut>,
    /// How many cuts are before the last place that was asked for. The next one is mostly close to it.
    before: usize,
}

impl Moves {
    /// Whether anything moved.
    pub(crate) fn any(&self) -> bool {
        !self.cuts.is_empty()
    }

    /// Where a place is now: the start of an instruction, or its end.
    pub(crate) fn to(&mut self, place: u32) -> u32 {
        let is_before = |cut: Option<&Cut>| cut.is_some_and(|cut| cut.from <= place);
        let mut before = self.before;
        if is_before(self.cuts.get(before)) {
            before += 1;
        }
        let last = before.checked_sub(1);
        if is_before(self.cuts.get(before))
            || last.is_some_and(|last| !is_before(self.cuts.get(last)))
        {
            before = self.cuts.partition_point(|cut| cut.from <= place);
        }
        self.before = before;
        let last = before.checked_sub(1).and_then(|last| self.cuts.get(last));
        place - last.map_or(0, |cut| cut.by)
    }

    fn clear(&mut self) {
        self.cuts.clear();
        self.before = 0;
    }
}

/// The opcode of the jump without a condition. The others have two bytes, and the second is another one.
const JMP: u8 = 0xe9;

/// What a jump loses.
fn spare(code: &[u8], end: usize) -> u32 {
    if code[end - 5] == JMP { 3 } else { 4 }
}

fn distance(code: &[u8], end: usize) -> i32 {
    code[..end]
        .last_chunk()
        .map_or(0, |bytes| i32::from_le_bytes(*bytes))
}

impl Asm {
    /// The pass. All jumps and calls have been aimed that are to go somewhere in the unit, and its constants and tables are
    /// not there yet.
    pub(super) fn shorten(&mut self, moves: &mut Moves) {
        moves.clear();
        if self.loose.len() == MOST {
            return;
        }
        self.find_cuts(&mut moves.cuts);
        if moves.any() {
            self.move_up(moves);
        }
    }

    fn find_cuts(&self, cuts: &mut Vec<Cut>) {
        let mut by = 0;
        for (at, piece) in self.loose.iter().enumerate() {
            match piece.kind {
                Kind::Jump if self.is_short(at) => {
                    by += spare(&self.code, piece.end as usize);
                    cuts.push(Cut {
                        from: piece.end,
                        by,
                    });
                }
                Kind::Prefixes { count, behind } => {
                    let wanted = prefixes(piece.end - u32::from(count) - by, behind);
                    if wanted != count {
                        // Never negative: with a displacement that is aligned before and after, it stays a multiple of 4.
                        by = by + u32::from(count) - u32::from(wanted);
                        // The instruction starts with its prefixes, how many there may be.
                        let from = piece.end + 1;
                        cuts.push(Cut { from, by });
                    }
                }
                Kind::Quarter { count, quarter } => {
                    let is_short = self.loose.get(at + 1).is_some() && self.is_short(at + 1);
                    let start = piece.end - u32::from(count) - by;
                    // As many as there are at most, so this is never negative either.
                    let wanted = before_quarter(start + if is_short { 1 } else { 4 }, quarter);
                    if let Some(fewer @ 1..) = count.checked_sub(wanted) {
                        by += u32::from(fewer);
                        cuts.push(Cut {
                            from: piece.end,
                            by,
                        });
                    }
                }
                Kind::Head { count } => {
                    let start = piece.end - u32::from(count) - by;
                    let wanted = before_loop(start, self.loop_bytes(at));
                    if let Some(fewer @ 1..) = count.checked_sub(wanted) {
                        by += u32::from(fewer);
                        cuts.push(Cut {
                            from: piece.end,
                            by,
                        });
                    }
                }
                // More prefixes could take a jump further than its byte reaches. None is that long that the emitter makes.
                Kind::Skip if !self.is_short(at) => return cuts.clear(),
                Kind::Jump | Kind::Long | Kind::Skip => {}
            }
        }
    }

    /// How many bytes the loop will have at most that begins behind this piece, up to its last jump back. More than [`SHORT_LOOP`] says
    /// that it has more, or that there is none.
    fn loop_bytes(&self, at: usize) -> u32 {
        let head = self.loose[at].end;
        let (mut less, mut bytes) = (0, u32::MAX);
        for (at, piece) in self.loose.iter().enumerate().skip(at + 1) {
            let so_far = piece.end - head - less;
            if so_far > SHORT_LOOP + 4 {
                break;
            }
            if let Kind::Jump = piece.kind {
                let spare = if self.is_short(at) {
                    spare(&self.code, piece.end as usize)
                } else {
                    0
                };
                less += spare;
                let target = distance(&self.code, piece.end as usize);
                if piece.end.wrapping_add_signed(target) == head {
                    bytes = so_far - spare;
                }
            }
        }
        bytes
    }

    /// Whether this jump's distance will fit into one byte. What lies in between only gets shorter, but for the prefixes.
    fn is_short(&self, at: usize) -> bool {
        const MOST_PREFIXES: u8 = 3;
        let Loose { end, kind } = self.loose[at];
        let distance = match kind {
            Kind::Skip => i32::from(self.code[end as usize - 1]),
            _ => distance(&self.code, end as usize),
        };
        if !(-128 - 4..128).contains(&distance) {
            return false;
        }
        if distance == 0 {
            return matches!(kind, Kind::Skip);
        }
        let grows = |piece: &Loose| match piece.kind {
            Kind::Prefixes { count, .. } => i32::from(MOST_PREFIXES - count),
            _ => 0,
        };
        let target = end.wrapping_add_signed(distance);
        if distance >= 0 {
            let between = self.loose[at + 1..]
                .iter()
                .take_while(|piece| piece.end <= target);
            distance + between.map(grows).sum::<i32>() < 128
        } else {
            let between = self.loose[..at]
                .iter()
                .rev()
                .take_while(|piece| piece.end >= target);
            let own = spare(&self.code, end as usize) as i32;
            distance + own - between.map(grows).sum::<i32>() >= -128
        }
    }

    fn move_up(&mut self, moves: &mut Moves) {
        let mut up = Up::default();
        let mut cut = 0;
        for piece in &self.loose {
            let end = piece.end as usize;
            let old = up.by;
            let is_cut = moves.cuts.get(cut).is_some_and(|cut| {
                let prefixes = matches!(piece.kind, Kind::Prefixes { .. });
                cut.from == piece.end + u32::from(prefixes)
            });
            if is_cut {
                up.by = moves.cuts[cut].by;
                cut += 1;
            }
            match piece.kind {
                Kind::Prefixes { count, .. } if is_cut => {
                    let start = end - usize::from(count);
                    let wanted = (u32::from(count) + old - up.by) as usize;
                    up.replace(&mut self.code, start..end, &[CS; 3][..wanted]);
                }
                Kind::Quarter { count, .. } | Kind::Head { count } if is_cut => {
                    let mut start = end - usize::from(count);
                    let wanted = (u32::from(count) + old - up.by) as usize;
                    for nop in nops(wanted) {
                        up.replace(&mut self.code, start..start, nop);
                        start = up.from;
                    }
                    up.replace(&mut self.code, start..end, &[]);
                }
                Kind::Prefixes { .. } | Kind::Quarter { .. } | Kind::Head { .. } => {}
                Kind::Jump | Kind::Long => {
                    let target = piece.end.wrapping_add_signed(distance(&self.code, end));
                    let distance = moves.to(target).wrapping_sub(piece.end - up.by) as i32;
                    if is_cut {
                        let (opcode, start) = match self.code[end - 5] {
                            JMP => (0xeb, end - 5),
                            condition => (condition - 0x10, end - 6),
                        };
                        let short = i8::try_from(distance);
                        assert!(short.is_ok(), "a short jump over {distance} bytes");
                        let jump = [opcode, short.unwrap_or(0) as u8];
                        up.replace(&mut self.code, start..end, &jump);
                    } else {
                        self.code[end - 4..end].copy_from_slice(&distance.to_le_bytes());
                    }
                }
                Kind::Skip => {
                    let target = moves.to(piece.end + u32::from(self.code[end - 1]));
                    self.code[end - 1] = (target - (piece.end - up.by)) as u8;
                }
            }
        }
        let end = self.code.len();
        up.replace(&mut self.code, end..end, &[]);
        self.code.truncate(up.to);
    }
}

/// How far [`Asm::move_up`] is.
#[derive(Default)]
struct Up {
    /// What is before `from` is there already, and ends at `to`, which is never behind it.
    from: usize,
    to: usize,
    /// The last cut's.
    by: u32,
}

impl Up {
    /// Moves what comes before `piece`, and puts `new` in place of that.
    fn replace(&mut self, code: &mut [u8], piece: Range<usize>, new: &[u8]) {
        code.copy_within(self.from..piece.start, self.to);
        self.to += piece.start - self.from;
        code[self.to..][..new.len()].copy_from_slice(new);
        (self.from, self.to) = (piece.end, self.to + new.len());
    }
}

/// How many prefixes an instruction at `start` gets, so that what is `behind` bytes from the start of the rest is 4-aligned.
pub(super) fn prefixes(start: u32, behind: u8) -> u8 {
    ((start + u32::from(behind)).wrapping_neg() % 4) as u8
}

/// The most of [`before_quarter`].
pub(super) const MOST_BEFORE_A_QUARTER: u8 = 12;

/// How many bytes a jump moves whose last byte would be at `last`, so that it lies in this quarter of 16 bytes.
pub(super) fn before_quarter(last: u32, quarter: u8) -> u8 {
    let [last, first] = [(last % 16) as u8, quarter % 4 * 4];
    if last / 4 == first / 4 {
        0
    } else {
        first.wrapping_sub(last) % 16
    }
}

/// A CPU takes no instructions from two cache lines in one cycle. So a loop that it goes round in one or two cycles takes one more if it
/// lies in two: on a Zen 4, 1.56 for 0.80 with the one that clears memory. From some 12 instructions on it makes no difference. 48 here
/// has units grow by 0.6 % and not by 0.2, for loops that gain less.
pub(super) const SHORT_LOOP: u32 = 32;
const LINE: u32 = 64;

/// The most of [`before_loop`].
pub(super) const MOST_BEFORE_A_LOOP: u8 = (SHORT_LOOP - 1) as u8;

/// How many bytes a loop of so many moves that would begin at `start` of a unit, so that it lies in one line. 0 for a longer one.
pub(super) fn before_loop(start: u32, bytes: u32) -> u8 {
    let place = (start + BEGINS_AT) % LINE;
    if bytes <= SHORT_LOOP && place + bytes > LINE {
        (LINE - place) as u8
    } else {
        0
    }
}

/// So many bytes that do nothing.
pub(super) fn nops(count: usize) -> impl Iterator<Item = &'static [u8]> {
    const NOPS: [&[u8]; 8] = [
        &[0x90],
        &[0x66, 0x90],
        &[0x0f, 0x1f, 0x00],
        &[0x0f, 0x1f, 0x40, 0x00],
        &[0x0f, 0x1f, 0x44, 0x00, 0x00],
        &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
        &[0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ];
    (0..count)
        .step_by(NOPS.len())
        .map(move |at| NOPS[(count - at).min(NOPS.len()) - 1])
}
