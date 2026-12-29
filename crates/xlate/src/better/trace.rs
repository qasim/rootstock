//! From ARM code along one way through it to operations on values.

use alloc::boxed::Box;
use alloc::vec::Vec;

use a64::{
    Addr, AtomicOp, BitfieldOp, BranchOp, Cond, Extend, Fill, Flow, HintOp, Inst, LogicOp, MovOp,
    Order, Reg, SelOp, Size, UnaryOp, Wb, decode,
};
use unit::Ctx;

use super::Turns;
use super::chain::{Chain, is_always, not, with};
use super::quick::{self, Quick};
use crate::asm::{Ahead, Asm, Cc, Width};
use crate::memory::is_stack;
use crate::vector::Zeros;

/// A value that the region's code makes, or that a register has as it begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct V(pub(super) u32);

/// A value plus a number, or a number alone. With a value the number fits in 32 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sum {
    pub(super) of: Option<V>,
    pub(super) add: i64,
    /// The number is an address, in bytes from the first word.
    pub(super) pc: bool,
}

impl Sum {
    pub(super) const ZERO: Sum = Sum::number(0);

    pub(super) const fn number(add: i64) -> Sum {
        Sum {
            of: None,
            add,
            pc: false,
        }
    }

    pub(super) const fn address(add: i64) -> Sum {
        Sum {
            of: None,
            add,
            pc: true,
        }
    }

    pub(super) const fn of(value: V) -> Sum {
        Sum {
            of: Some(value),
            add: 0,
            pc: false,
        }
    }

    /// `None`: that is no sum of this kind.
    fn fits(self) -> Option<Sum> {
        (self.of.is_none() || i32::try_from(self.add).is_ok()).then_some(self)
    }

    /// The same with this added.
    pub(super) fn plus(self, by: i64) -> Option<Sum> {
        let add = self.add.wrapping_add(by);
        Sum { add, ..self }.fits()
    }
}

/// What a comparison does with its two operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum How {
    Sub,
    Add,
    And,
    /// Only for a branch: whether the bit of the first with the second's number is set.
    Bit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Compare {
    pub(super) how: How,
    pub(super) wide: bool,
    pub(super) a: Sum,
    pub(super) b: Sum,
}

/// Where NZCV comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Flags {
    /// `Cpu.flags`.
    Saved,
    Of(Compare),
    Chain(Chain),
    /// These they are.
    Known(u8),
}

impl How {
    /// As a row says it.
    pub(super) fn of_rows(self) -> unit::How {
        match self {
            How::Sub | How::Bit => unit::How::Sub,
            How::Add => unit::How::Add,
            How::And => unit::How::And,
        }
    }
}

impl Flags {
    /// The values of the comparisons that they come from.
    pub(super) fn sums(self) -> impl Iterator<Item = Sum> {
        let chain = match self {
            Flags::Chain(chain) => Some(chain),
            _ => None,
        };
        let one = match self {
            Flags::Of(compare) => Some(compare),
            _ => None,
        };
        let some = chain.map(|chain| chain.compares().copied().collect::<Vec<Compare>>());
        let all = one.into_iter().chain(some.into_iter().flatten());
        all.flat_map(|compare| [compare.a, compare.b])
    }

    /// The same with other values, by those there are, in order.
    pub(super) fn with_sums(self, mut to: impl FnMut(Sum) -> Sum) -> Flags {
        let mut with = |compare: &mut Compare| {
            compare.a = to(compare.a);
            compare.b = to(compare.b);
        };
        match self {
            Flags::Of(mut compare) => {
                with(&mut compare);
                Flags::Of(compare)
            }
            Flags::Chain(mut chain) => {
                chain.compares_mut().for_each(with);
                Flags::Chain(chain)
            }
            other => other,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Two {
    Add,
    Sub,
    And,
    /// The first and not the second.
    AndNot,
    Or,
    Xor,
    Mul,
    /// By a number, or by a register, but for `Ror`.
    Shl,
    Shr,
    Sar,
    Ror,
}

/// An address: a sum, and perhaps a value shifted left by up to 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Place {
    pub(super) base: Sum,
    pub(super) index: Option<(V, u8)>,
}

/// What is known where a way may be left.
#[derive(Clone, Debug)]
pub(super) struct State {
    pub(super) arm: [Sum; 32],
    pub(super) flags: Flags,
    known: Vec<(Sum, Sum)>,
    aligned: Vec<(Sum, u32)>,
    untagged: Vec<(V, Sum)>,
    /// The word to go on at, and how far it is from the first one, in bytes. If it is of no page here, `word` is that of the branch.
    pub(super) word: u32,
    pub(super) target: i64,
    /// How many words of the turn came before that one, and which turns went on there.
    met: usize,
    pub(super) turns: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(super) enum Do {
    /// The ARM register has this from here on. All of an instruction come last.
    Set {
        register: u8,
        to: Sum,
    },
    Flags(Flags),
    Two {
        op: Two,
        wide: bool,
        a: Sum,
        b: Sum,
        out: V,
    },
    /// The low half, with zeros above.
    Low {
        a: Sum,
        out: V,
    },
    /// The sign of the low `from` up to 64 bits, or to 32 with zeros above.
    Sign {
        from: Width,
        wide: bool,
        a: Sum,
        out: V,
    },
    /// The bytes the other way round, or the count of leading zeros.
    Unary {
        op: UnaryOp,
        wide: bool,
        a: Sum,
        out: V,
    },
    Load {
        at: Place,
        width: Width,
        fill: Fill,
        out: V,
    },
    /// 16 bytes in one access.
    LoadTwo {
        at: Place,
        out: [V; 2],
    },
    Store {
        at: Place,
        width: Width,
        value: Sum,
    },
    StoreTwo {
        at: Place,
        values: [Sum; 2],
    },
    /// `out` is what was there; the sum goes there.
    FetchAdd {
        at: Sum,
        wide: bool,
        value: Sum,
        out: V,
    },
    /// `out` is what was there; `new` goes there if that is `old`.
    Exchange {
        at: Sum,
        wide: bool,
        old: Sum,
        new: Sum,
        out: V,
    },
    Select {
        cc: Cc,
        flags: Flags,
        wide: bool,
        a: Sum,
        b: Sum,
        out: V,
    },
    /// Leaves in front of the instruction if the 8 bytes there are not this.
    Same {
        at: Sum,
        value: Sum,
    },
    /// Leaves in front of the instruction if the address is no multiple of so many bytes. The quick version knows whether that faults.
    Aligned {
        at: Sum,
        bytes: u32,
    },
    /// Leaves in front of the instruction if this pointer has a signature. Without one, taking that off gives the pointer.
    Plain(Sum),
    /// Goes to another way on a condition.
    If {
        flags: Flags,
        cc: Cc,
        then: Box<State>,
    },
    /// The quick version's code.
    Quick(Box<Quick>),
    /// The same on what a chain of comparisons makes.
    Tests {
        chain: Chain,
        cond: Cond,
        then: Box<State>,
    },
    /// Goes to another way if the value is not this address.
    Is {
        value: Sum,
        to: i64,
        then: Box<State>,
    },
}

#[derive(Clone, Debug)]
pub(super) struct Op {
    pub(super) word: u32,
    /// Which ARM instruction of the way it belongs to.
    pub(super) turn: u32,
    pub(super) what: Do,
}

/// What is known of each value.
#[derive(Clone, Debug, Default)]
pub(super) struct Values {
    /// Bits 32 to 63 are zero.
    narrow: Vec<bool>,
}

impl Values {
    pub(super) fn new_one(&mut self, narrow: bool) -> V {
        self.narrow.push(narrow);
        V(self.narrow.len() as u32 - 1)
    }

    pub(super) fn count(&self) -> usize {
        self.narrow.len()
    }

    pub(super) fn is_narrow(&self, value: V) -> bool {
        self.narrow[value.0 as usize]
    }
}

/// The instruction is not known here, or not in this form.
pub(super) struct Unknown;

/// What a way does.
#[derive(Debug)]
pub(super) struct Way {
    pub(super) arm: [Sum; 32],
    pub(super) flags: Flags,
    pub(super) ops: Vec<Op>,
    /// It ends where the region begins.
    pub(super) closes: bool,
    /// Where it ends: the word, and how far that is from the first one, in bytes. What ends it is not a part of it.
    pub(super) end: (u32, i64),
    /// The words of its instructions.
    pub(super) met: Vec<u32>,
    /// Others that its code relies on.
    pub(super) looked_at: Vec<u32>,
}

impl Way {
    /// The last word that it came to.
    pub(super) fn last(&self) -> u32 {
        self.met.last().copied().unwrap_or_default()
    }
}

/// Follows the code from `from` until it is at `head` again, or leaves.
#[inline(never)]
pub(super) fn follow(
    words: &[u32],
    place: quick::Place<'_>,
    turns: &Turns<'_>,
    values: &mut Values,
    from: &State,
) -> Box<Way> {
    let mut trace = Trace::new(words, place, turns, values, from);
    let closes = trace.run();
    let end = (trace.word, trace.place.byte(trace.word));
    forget_unread(words, &trace.met, &mut trace.ops);
    Box::new(Way {
        end,
        arm: trace.arm,
        flags: trace.flags,
        ops: trace.ops,
        closes,
        met: trace.met,
        looked_at: trace.looked_at,
    })
}

/// NZCV that is written again before anything reads it need not be right in between, as in a quick unit: a row may say that it is saved.
/// Whoever leaves the way there comes to the same instructions.
fn forget_unread(words: &[u32], met: &[u32], ops: &mut [Op]) {
    let mut live = quick::NZCV;
    // The last one first.
    let mut unread = Vec::new();
    for (at, &word) in met.iter().enumerate().rev() {
        let inst = decode(words.get(word as usize).copied().unwrap_or(0));
        if live == 0 {
            unread.push(at as u32 + 1);
        }
        live = match inst.flow() {
            Flow::Next | Flow::Jump(_) | Flow::Call(_) => {
                inst.uses().nzcv | live & !inst.defs().nzcv
            }
            // It may go elsewhere.
            _ => quick::NZCV,
        };
    }
    for op in ops {
        if let Do::Flags(flags) = &mut op.what
            && unread.binary_search_by(|turn| op.turn.cmp(turn)).is_ok()
        {
            *flags = Flags::Saved;
        }
    }
}

pub(super) struct Trace<'a> {
    pub(super) place: quick::Place<'a>,
    pub(super) words: &'a [u32],
    all: &'a Turns<'a>,
    pub(super) values: &'a mut Values,
    pub(super) arm: [Sum; 32],
    pub(super) flags: Flags,
    ops: Vec<Op>,
    /// The words of its instructions.
    met: Vec<u32>,
    /// See [`Way::looked_at`].
    pub(super) looked_at: Vec<u32>,
    /// How many words of the turn there were before the way, and which turns go this way.
    before: usize,
    turns: Vec<usize>,
    /// What was stored where, 8 bytes each: likely still there, which is compared.
    known: Vec<(Sum, Sum)>,
    /// The addresses that are multiples of so many bytes, as the way goes on.
    aligned: Vec<(Sum, u32)>,
    /// Values that are addresses with a tag, and each without it.
    untagged: Vec<(V, Sum)>,
    pub(super) word: u32,
    /// How many of the instructions that come are done already.
    pub(super) done: usize,
    /// What the quick version's code would know of the vector registers here, and the assembler for trying it.
    pub(super) zeros: Zeros,
    pub(super) trial: Option<Asm>,
}

impl<'a> Trace<'a> {
    fn new(
        words: &'a [u32],
        place: quick::Place<'a>,
        all: &'a Turns<'a>,
        values: &'a mut Values,
        from: &State,
    ) -> Trace<'a> {
        Trace {
            place,
            words,
            all,
            values,
            arm: from.arm,
            flags: from.flags,
            ops: Vec::new(),
            met: Vec::new(),
            looked_at: Vec::new(),
            before: from.met,
            turns: from.turns.clone(),
            known: from.known.clone(),
            aligned: from.aligned.clone(),
            untagged: from.untagged.clone(),
            word: from.word,
            done: 0,
            zeros: Zeros::default(),
            trial: None,
        }
    }

    pub(super) fn head(&self) -> u32 {
        self.all.head
    }

    // ------------------------------------------------------------------ values

    pub(super) fn op(&mut self, what: Do) {
        self.ops.push(Op {
            word: self.word,
            turn: self.met.len() as u32,
            what,
        });
    }

    pub(super) fn make(&mut self, narrow: bool, what: impl FnOnce(V) -> Do) -> Sum {
        let out = self.values.new_one(narrow);
        self.op(what(out));
        Sum::of(out)
    }

    pub(super) fn read(&self, register: Reg) -> Sum {
        self.arm
            .get(usize::from(register.0))
            .copied()
            .unwrap_or(Sum::ZERO)
    }

    /// Bits 0 to 31 of it, with zeros above.
    fn low(&mut self, a: Sum) -> Sum {
        match a.of {
            // An address differs from run to run, so its half is no number.
            None if !a.pc => Sum::number(a.add & 0xffff_ffff),
            Some(value) if a.add == 0 && self.values.is_narrow(value) => a,
            _ => self.make(true, |out| Do::Low { a, out }),
        }
    }

    pub(super) fn sized(&mut self, a: Sum, wide: bool) -> Sum {
        if wide { a } else { self.low(a) }
    }

    /// Two operands to one. With `wide` off only their low halves count.
    fn two(&mut self, op: Two, wide: bool, a: Sum, b: Sum) -> Sum {
        let number = |sum: Sum| (sum.of.is_none() && !sum.pc).then_some(sum.add);
        if let (Some(a), Some(b)) = (number(a), number(b)) {
            let bits = if wide { 64 } else { 32 };
            let (first, by) = (if wide { a } else { a & 0xffff_ffff }, b as u32 % bits);
            let all = match op {
                Two::Add => a.wrapping_add(b),
                Two::Sub => a.wrapping_sub(b),
                Two::And => a & b,
                Two::AndNot => a & !b,
                Two::Or => a | b,
                Two::Xor => a ^ b,
                Two::Mul => a.wrapping_mul(b),
                Two::Shl => a.wrapping_shl(by),
                Two::Shr => first.cast_unsigned().wrapping_shr(by).cast_signed(),
                Two::Sar if wide => a >> by,
                Two::Sar => i64::from(a as i32 >> by),
                Two::Ror if wide => a.rotate_right(by),
                Two::Ror => i64::from((a as u32).rotate_right(by)),
            };
            return Sum::number(if wide { all } else { all & 0xffff_ffff });
        }
        let none = b == Sum::ZERO;
        if none && !matches!(op, Two::And | Two::Mul) {
            return self.sized(a, wide);
        }
        if a == Sum::ZERO && matches!(op, Two::Add | Two::Or | Two::Xor) {
            return self.sized(b, wide);
        }
        if wide && let Some(sum) = self.apart(op, a, b) {
            return sum;
        }
        let turns = matches!(op, Two::Add | Two::And | Two::Or | Two::Xor | Two::Mul);
        let (a, b) = if a.of.is_none() && turns {
            (b, a)
        } else {
            (a, b)
        };
        self.make(!wide, |out| Do::Two {
            op,
            wide,
            a,
            b,
            out,
        })
    }

    /// The numbers of 64-bit sums taken out of an operation, so that they end in the address of an access or meet others.
    fn apart(&mut self, op: Two, a: Sum, b: Sum) -> Option<Sum> {
        let by = match op {
            Two::Add => a.add.wrapping_add(b.add),
            Two::Sub => a.add.wrapping_sub(b.add),
            Two::Shl if b.of.is_none() && !b.pc => a.add.wrapping_shl(b.add as u32),
            _ => return None,
        };
        let only = |sum: Sum| Sum { add: 0, ..sum };
        match (op, a.of, b.of) {
            // What is left is of one value.
            (Two::Add | Two::Sub, _, None) if !b.pc => Sum { add: by, ..a }.fits(),
            (Two::Add, None, _) if !a.pc => Sum { add: by, ..b }.fits(),
            (Two::Sub, Some(first), Some(second)) if first == second => Some(Sum::number(by)),
            // Nothing to take out.
            _ if a.add == 0 && (b.add == 0 || op == Two::Shl) => None,
            (Two::Add | Two::Sub, Some(_), Some(_)) => {
                i32::try_from(by).ok()?;
                let both = self.two(op, true, only(a), only(b));
                both.plus(by)
            }
            (Two::Shl, Some(_), _) => {
                i32::try_from(by).ok()?;
                self.two(op, true, only(a), b).plus(by)
            }
            _ => None,
        }
    }

    fn shifted(&mut self, register: Reg, shift: a64::Shift, amount: u8, wide: bool) -> Sum {
        let value = self.read(register);
        if amount == 0 {
            return value;
        }
        let op = match shift {
            a64::Shift::Lsl => Two::Shl,
            a64::Shift::Lsr => Two::Shr,
            a64::Shift::Asr => Two::Sar,
            a64::Shift::Ror => Two::Ror,
        };
        self.two(op, wide, value, Sum::number(amount.into()))
    }

    fn sign(&mut self, a: Sum, from: Width, wide: bool) -> Sum {
        if a.of.is_none() && !a.pc {
            let all = match from {
                Width::B8 => i64::from(a.add as i8),
                Width::B16 => i64::from(a.add as i16),
                Width::B32 => i64::from(a.add as i32),
                Width::B64 => a.add,
            };
            return Sum::number(if wide { all } else { all & 0xffff_ffff });
        }
        self.make(!wide, |out| Do::Sign { from, wide, a, out })
    }

    fn extended(&mut self, register: Reg, extend: Extend) -> Sum {
        let value = self.read(register);
        let and =
            |trace: &mut Trace<'_>, mask| trace.two(Two::And, false, value, Sum::number(mask));
        match extend {
            Extend::Uxtb => and(self, 0xff),
            Extend::Uxth => and(self, 0xffff),
            Extend::Uxtw => self.low(value),
            Extend::Sxtb => self.sign(value, Width::B8, true),
            Extend::Sxth => self.sign(value, Width::B16, true),
            Extend::Sxtw => self.sign(value, Width::B32, true),
            Extend::Uxtx | Extend::Sxtx => value,
        }
    }

    /// The instruction's results, all at once.
    pub(super) fn set(&mut self, results: &[(Reg, Sum)]) {
        for &(register, to) in results {
            if let Some(now) = self.arm.get_mut(usize::from(register.0)) {
                *now = to;
                let register = register.0;
                self.op(Do::Set { register, to });
            }
        }
    }

    fn set_flags(&mut self, how: How, wide: bool, a: Sum, b: Sum) {
        self.flags = Flags::Of(Compare { how, wide, a, b });
        self.op(Do::Flags(self.flags));
    }

    /// ADD, SUB and the forms that set the flags.
    fn add(&mut self, sf: bool, sub: bool, s: bool, rd: Reg, a: Sum, b: Sum) {
        let result = if s && rd == Reg::ZR {
            Sum::ZERO
        } else {
            self.two(if sub { Two::Sub } else { Two::Add }, sf, a, b)
        };
        if s {
            self.set_flags(if sub { How::Sub } else { How::Add }, sf, a, b);
        }
        self.set(&[(rd, result)]);
    }

    fn logic(&mut self, sf: bool, op: LogicOp, rd: Reg, a: Sum, b: Sum) {
        let two = match op {
            LogicOp::And | LogicOp::Ands => Two::And,
            LogicOp::Orr => Two::Or,
            LogicOp::Eor => Two::Xor,
        };
        if op == LogicOp::Ands {
            if rd != Reg::ZR {
                let result = self.two(two, sf, a, b);
                self.set_flags(How::And, sf, result, result);
                self.set(&[(rd, result)]);
            } else {
                self.set_flags(How::And, sf, a, b);
            }
            return;
        }
        let result = self.two(two, sf, a, b);
        self.set(&[(rd, result)]);
    }

    fn bitfield(&mut self, sf: bool, op: BitfieldOp, rd: Reg, rn: Reg, immr: u8, imms: u8) {
        let bits = if sf { 64 } else { 32 };
        let (r, s) = (i64::from(immr), i64::from(imms));
        let value = self.read(rn);
        let mask = |count: i64| {
            if count >= 64 { -1 } else { !(-1 << count) }
        };
        // Where the field is, how wide, and where it goes.
        let (from, count, to) = if s >= r {
            (r, s - r + 1, 0)
        } else {
            (0, s + 1, bits - r)
        };
        let number = Sum::number;
        let result = match op {
            BitfieldOp::Ubfm => {
                let low = self.two(Two::Shr, sf, value, number(from));
                if from + count == bits {
                    low
                } else if to + count == bits {
                    self.two(Two::Shl, sf, value, number(to))
                } else {
                    let field = self.two(Two::And, sf, low, number(mask(count)));
                    self.two(Two::Shl, sf, field, number(to))
                }
            }
            BitfieldOp::Sbfm => {
                let width = match count {
                    8 => Some(Width::B8),
                    16 => Some(Width::B16),
                    32 => Some(Width::B32),
                    _ => None,
                };
                if from + count == bits {
                    self.two(Two::Sar, sf, value, number(from))
                } else if let (Some(width), 0) = (width, from) {
                    let field = self.sign(value, width, sf);
                    self.two(Two::Shl, sf, field, number(to))
                } else {
                    let high = self.two(Two::Shl, sf, value, number(bits - from - count));
                    self.two(Two::Sar, sf, high, number(bits - count - to))
                }
            }
            BitfieldOp::Bfm => {
                let low = self.two(Two::Shr, sf, value, number(from));
                let field = self.two(Two::And, sf, low, number(mask(count)));
                let field = self.two(Two::Shl, sf, field, number(to));
                let around = !(mask(count) << to) & mask(bits);
                let old = self.read(rd);
                let rest = self.two(Two::And, sf, old, number(around));
                self.two(Two::Or, sf, rest, field)
            }
        };
        self.set(&[(rd, result)]);
    }

    fn select(
        &mut self,
        sf: bool,
        op: SelOp,
        rd: Reg,
        [a, b]: [Sum; 2],
        cond: Cond,
    ) -> Result<(), Unknown> {
        let one = Sum::number(1);
        let b = match op {
            SelOp::Csel => b,
            SelOp::Csinc => self.two(Two::Add, sf, b, one),
            SelOp::Csinv => self.two(Two::Xor, sf, b, Sum::number(-1)),
            SelOp::Csneg => self.two(Two::Sub, sf, Sum::ZERO, b),
        };
        let result = self.selected(self.flags, cond, sf, [a, b])?;
        self.set(&[(rd, result)]);
        Ok(())
    }

    // ------------------------------------------------------------------ memory

    fn plus(&mut self, a: Sum, by: i64) -> Sum {
        self.two(Two::Add, true, a, Sum::number(by))
    }

    /// The address, and what is written back.
    pub(super) fn place(&mut self, addr: Addr) -> (Place, Option<(Reg, Sum)>) {
        let (place, back) = self.with_tag(addr);
        let place = if self.has_tag(place.base) {
            let base = match place.index {
                None => place.base,
                Some((index, shift)) => {
                    let by = Sum::number(shift.into());
                    let index = self.two(Two::Shl, true, Sum::of(index), by);
                    self.two(Two::Add, true, place.base, index)
                }
            };
            Place {
                base: self.without_tag(base),
                index: None,
            }
        } else {
            place
        };
        (place, back)
    }

    /// The address in a register.
    fn base(&mut self, rn: Reg) -> Sum {
        let base = self.read(rn);
        if self.has_tag(base) {
            self.without_tag(base)
        } else {
            base
        }
    }

    /// Whether an address has a tag here, or one of this value had before.
    pub(super) fn has_tag(&self, address: Sum) -> bool {
        // The words are the page's, and in another context of its code ARM may take the tag for a part of the address.
        let here = self.place.ctx.has(Ctx::TBI)
            && u16::try_from(self.word).is_ok_and(|word| self.all.tagged.contains(&word));
        let before = self
            .untagged
            .iter()
            .any(|known| Some(known.0) == address.of);
        address.of.is_some() && (here || before)
    }

    /// The address as an access takes it: as [`Emitter::base`](crate::emit::Emitter) has it for the quick version.
    fn without_tag(&mut self, address: Sum) -> Sum {
        let Some(value) = address.of else {
            return address;
        };
        // Below the start of the low half is the high one, but not for an address with a tag.
        let (from, by) = if address.add < 0 {
            (address, 0)
        } else {
            (Sum::of(value), address.add)
        };
        let known = self.untagged.iter().find(|known| Sum::of(known.0) == from);
        let clean = known.map(|known| known.1).unwrap_or_else(|| {
            let up = self.two(Two::Shl, true, from, Sum::number(8));
            let down = self.two(Two::Sar, true, up, Sum::number(8));
            let clean = self.two(Two::And, true, down, from);
            if from.add == 0 {
                self.untagged.push((value, clean));
            }
            clean
        });
        clean.plus(by).unwrap_or(clean)
    }

    fn with_tag(&mut self, addr: Addr) -> (Place, Option<(Reg, Sum)>) {
        match addr {
            Addr::Imm { rn, wb, off } => {
                let base = self.read(rn);
                let there = self.plus(base, off.into());
                let (base, back) = match wb {
                    Wb::No => (there, None),
                    Wb::Pre => (there, Some((rn, there))),
                    Wb::Post => (base, Some((rn, there))),
                };
                (Place { base, index: None }, back)
            }
            Addr::Reg { rn, rm, ext, shift } => {
                let base = self.read(rn);
                let mut index = self.extended(rm, ext);
                let mut shift = shift;
                if shift > 3 {
                    index = self.two(Two::Shl, true, index, Sum::number(shift.into()));
                    shift = 0;
                }
                let more = index.add << shift;
                let place = match (index.of, base.plus(more)) {
                    (None, Some(base)) if !index.pc => Place { base, index: None },
                    (Some(value), Some(base)) => Place {
                        base,
                        index: Some((value, shift)),
                    },
                    _ => {
                        let scaled = self.two(Two::Shl, true, index, Sum::number(shift.into()));
                        let base = self.two(Two::Add, true, base, scaled);
                        Place { base, index: None }
                    }
                };
                (place, None)
            }
        }
    }

    /// What is likely there. A number is to be compared anyway, if it is a return address. Any other value that no register has
    /// would have to wait somewhere for the comparison, which is no better than the load alone, but for one that a loop goes
    /// round with.
    fn known(&self, at: Sum) -> Option<Sum> {
        let known = self.known.iter().find(|known| known.0 == at);
        let value = known.map(|known| known.1)?;
        let is_at_hand = value.of.is_none() || self.arm.contains(&value);
        if !is_at_hand {
            self.all.met_far.set(true);
        }
        (is_at_hand || self.all.takes_far).then_some(value)
    }

    fn keep(&mut self, at: Sum, value: Sum) {
        self.known.retain(|known| known.0 != at);
        self.known.push((at, value));
    }

    fn load(&mut self, at: Place, width: Width, fill: Fill) -> Sum {
        if width == Width::B64
            && at.index.is_none()
            && let Some(value) = self.known(at.base)
        {
            self.op(Do::Same { at: at.base, value });
            return value;
        }
        let narrow = fill != Fill::Sign64 && width != Width::B64;
        self.make(narrow, |out| Do::Load {
            at,
            width,
            fill,
            out,
        })
    }

    fn store(&mut self, at: Place, width: Width, value: Sum) {
        self.op(Do::Store { at, width, value });
        if at.index.is_none() {
            let near = |known: &(Sum, Sum)| {
                known.0.of == at.base.of && known.0.add.wrapping_sub(at.base.add).unsigned_abs() < 8
            };
            self.known.retain(|known| !near(known));
            if width == Width::B64 {
                self.keep(at.base, value);
            }
        }
    }

    fn above(&mut self, at: Place, by: i64) -> Place {
        Place {
            base: self.plus(at.base, by),
            ..at
        }
    }

    // ------------------------------------------------------------------ instructions

    /// All but branches.
    fn plain(&mut self, inst: Inst) -> Result<(), Unknown> {
        let here = self.place.byte(self.word);
        match inst {
            Inst::Adr { rd, off } => self.set(&[(rd, Sum::address(here + i64::from(off)))]),
            Inst::Adrp { rd, off } => self.set(&[(rd, Sum::address((here & !0xfff) + off))]),
            Inst::AddSubImm {
                sf,
                sub,
                s,
                rd,
                rn,
                imm,
            } => {
                let a = self.read(rn);
                self.add(sf, sub, s, rd, a, Sum::number(imm.into()));
            }
            Inst::AddSubReg {
                sf,
                sub,
                s,
                rd,
                rn,
                rm,
                shift,
                amount,
            } => {
                let b = self.shifted(rm, shift, amount, sf);
                let a = self.read(rn);
                self.add(sf, sub, s, rd, a, b);
            }
            Inst::AddSubExt {
                sf,
                sub,
                s,
                rd,
                rn,
                rm,
                ext,
                amount,
            } => {
                let b = self.extended(rm, ext);
                let b = self.two(Two::Shl, sf, b, Sum::number(amount.into()));
                let a = self.read(rn);
                self.add(sf, sub, s, rd, a, b);
            }
            Inst::LogicImm {
                sf,
                op,
                rd,
                rn,
                imm,
            } => {
                let a = self.read(rn);
                self.logic(sf, op, rd, a, Sum::number(imm.cast_signed()));
            }
            Inst::LogicReg {
                sf,
                op,
                invert,
                rd,
                rn,
                rm,
                shift,
                amount,
            } => {
                let mut b = self.shifted(rm, shift, amount, sf);
                let a = self.read(rn);
                if invert && matches!(op, LogicOp::And) {
                    let result = self.two(Two::AndNot, sf, a, b);
                    self.set(&[(rd, result)]);
                    return Ok(());
                }
                if invert {
                    b = self.two(Two::Xor, sf, b, Sum::number(-1));
                }
                self.logic(sf, op, rd, a, b);
            }
            Inst::MovWide {
                sf,
                op,
                rd,
                imm,
                shift,
            } => {
                let value = i64::from(imm) << shift;
                let result = match op {
                    MovOp::Movz => Sum::number(value),
                    MovOp::Movn => Sum::number(if sf { !value } else { !value & 0xffff_ffff }),
                    MovOp::Movk => {
                        let old = self.read(rd);
                        let around = Sum::number(!(0xffff << shift));
                        let rest = self.two(Two::And, sf, old, around);
                        self.two(Two::Or, sf, rest, Sum::number(value))
                    }
                };
                self.set(&[(rd, result)]);
            }
            Inst::Bitfield {
                sf,
                op,
                rd,
                rn,
                immr,
                imms,
            } => self.bitfield(sf, op, rd, rn, immr, imms),
            Inst::Extr {
                sf,
                rd,
                rn,
                rm,
                lsb,
            } if rn == rm => {
                let result = self.shifted(rn, a64::Shift::Ror, lsb, sf);
                let result = self.sized(result, sf);
                self.set(&[(rd, result)]);
            }
            Inst::ShiftReg { sf, op, rd, rn, rm } if op != a64::Shift::Ror => {
                let op = match op {
                    a64::Shift::Lsl => Two::Shl,
                    a64::Shift::Lsr => Two::Shr,
                    _ => Two::Sar,
                };
                let (a, b) = (self.read(rn), self.read(rm));
                let result = self.two(op, sf, a, b);
                self.set(&[(rd, result)]);
            }
            Inst::MulAdd {
                sf,
                sub,
                rd,
                rn,
                rm,
                ra,
            } => {
                let (a, b, c) = (self.read(rn), self.read(rm), self.read(ra));
                self.multiply(sf, sub, rd, a, b, c);
            }
            Inst::MulAddLong {
                signed,
                sub,
                rd,
                rn,
                rm,
                ra,
            } => {
                let [a, b] = [rn, rm].map(|register| {
                    self.extended(register, if signed { Extend::Sxtw } else { Extend::Uxtw })
                });
                let c = self.read(ra);
                self.multiply(true, sub, rd, a, b, c);
            }
            Inst::Unary { sf, op, rd, rn } => {
                if !matches!(op, UnaryOp::Rev | UnaryOp::Clz) {
                    return self.quick(inst);
                }
                let a = self.read(rn);
                let result = self.make(!sf || op == UnaryOp::Clz, |out| Do::Unary {
                    op,
                    wide: sf,
                    a,
                    out,
                });
                self.set(&[(rd, result)]);
            }
            Inst::CondSel {
                sf,
                op,
                rd,
                rn,
                rm,
                cond,
            } => {
                let both = [self.read(rn), self.read(rm)];
                self.select(sf, op, rd, both, cond)?;
            }
            Inst::CondCmpReg { .. } | Inst::CondCmpImm { .. } => return self.compare_if(inst),
            Inst::Prefetch { op, .. } if Ahead::of(op).is_some() => return self.quick(inst),
            // Signing a pointer gives the pointer, and checking one gives it back.
            Inst::Pac { .. } | Inst::Prefetch { .. } | Inst::PrefetchLit { .. } => {}
            Inst::Xpac { rd, .. } if self.read(rd).of.is_some() => {
                let pointer = self.read(rd);
                self.op(Do::Plain(pointer));
            }
            Inst::Hint { op, .. }
                if !matches!(
                    op,
                    HintOp::Yield | HintOp::Wfe | HintOp::Wfi | HintOp::Sev | HintOp::Sevl
                ) => {}
            _ => {
                return match self.access(inst) {
                    Err(Unknown) => self.quick(inst),
                    done => done,
                };
            }
        }
        Ok(())
    }

    fn multiply(&mut self, sf: bool, sub: bool, rd: Reg, a: Sum, b: Sum, c: Sum) {
        let product = self.two(Two::Mul, sf, a, b);
        let result = self.two(if sub { Two::Sub } else { Two::Add }, sf, c, product);
        self.set(&[(rd, result)]);
    }

    fn access(&mut self, inst: Inst) -> Result<(), Unknown> {
        let width = |size| crate::memory::width(size).map_err(|_| Unknown);
        match inst {
            Inst::Load {
                size,
                fill,
                user: false,
                rt,
                addr,
                ..
            } => {
                let width = width(size)?;
                let (at, back) = self.place(addr);
                let value = self.load(at, width, fill);
                self.written(back, &[(rt, value)]);
            }
            Inst::LoadAuth {
                rt, rn, wb, off, ..
            } => {
                let (at, back) = self.place(Addr::Imm { rn, wb, off });
                let value = self.load(at, Width::B64, Fill::Zero);
                self.written(back, &[(rt, value)]);
            }
            Inst::LoadLit {
                size,
                fill,
                rt,
                off,
            } => {
                let width = width(size)?;
                let base = Sum::address(self.place.byte(self.word) + i64::from(off));
                let value = self.load(Place { base, index: None }, width, fill);
                self.set(&[(rt, value)]);
            }
            Inst::Store {
                size,
                order: Order::No,
                user: false,
                rt,
                addr,
            } => {
                let width = width(size)?;
                let value = self.read(rt);
                let (at, back) = self.place(addr);
                self.store(at, width, value);
                self.written(back, &[]);
            }
            Inst::LoadPair {
                size,
                fill,
                rt,
                rt2,
                rn,
                wb,
                off,
                ..
            } => {
                let (at, back) = self.place(Addr::Imm { rn, wb, off });
                let values = match size {
                    Size::D if is_stack(rn) => {
                        let above = self.above(at, 8);
                        [at, above].map(|at| self.load(at, Width::B64, fill))
                    }
                    Size::D => {
                        let out = [self.values.new_one(false), self.values.new_one(false)];
                        self.op(Do::LoadTwo { at, out });
                        out.map(Sum::of)
                    }
                    Size::S => {
                        let both = self.make(false, |out| Do::Load {
                            at,
                            width: Width::B64,
                            fill: Fill::Zero,
                            out,
                        });
                        if fill == Fill::Zero {
                            let high = self.two(Two::Shr, true, both, Sum::number(32));
                            [self.low(both), high]
                        } else {
                            let high = self.two(Two::Sar, true, both, Sum::number(32));
                            [self.sign(both, Width::B32, true), high]
                        }
                    }
                    _ => return Err(Unknown),
                };
                self.written(back, &[(rt, values[0]), (rt2, values[1])]);
            }
            Inst::StorePair {
                size,
                rt,
                rt2,
                rn,
                wb,
                off,
                ..
            } => {
                let values = [self.read(rt), self.read(rt2)];
                let (at, back) = self.place(Addr::Imm { rn, wb, off });
                let above = self.above(at, 8);
                match size {
                    Size::D if is_stack(rn) => {
                        self.store(at, Width::B64, values[0]);
                        self.store(above, Width::B64, values[1]);
                    }
                    Size::D => {
                        self.op(Do::StoreTwo { at, values });
                        self.keep(at.base, values[0]);
                        self.keep(above.base, values[1]);
                    }
                    Size::S => {
                        let low = self.low(values[0]);
                        let high = self.two(Two::Shl, true, values[1], Sum::number(32));
                        let both = self.two(Two::Or, true, low, high);
                        self.store(at, Width::B64, both);
                    }
                    _ => return Err(Unknown),
                }
                self.written(back, &[]);
            }
            Inst::Atomic {
                op: AtomicOp::Add,
                size: size @ (Size::S | Size::D),
                rs,
                rt,
                rn,
                ..
            } => {
                let (at, value, wide) = (self.base(rn), self.read(rs), size == Size::D);
                self.aligned(at, size.bytes())?;
                let old = self.make(!wide, |out| Do::FetchAdd {
                    at,
                    wide,
                    value,
                    out,
                });
                self.known.retain(|known| known.0 != at);
                self.set(&[(rt, old)]);
            }
            Inst::Cas {
                size: size @ (Size::S | Size::D),
                rs,
                rt,
                rn,
                ..
            } => {
                let (at, old, new) = (self.base(rn), self.read(rs), self.read(rt));
                self.aligned(at, size.bytes())?;
                let wide = size == Size::D;
                let was = self.make(!wide, |out| Do::Exchange {
                    at,
                    wide,
                    old,
                    new,
                    out,
                });
                self.known.retain(|known| known.0 != at);
                self.set(&[(rs, was)]);
            }
            _ => return Err(Unknown),
        }
        Ok(())
    }

    /// An atomic access of these bytes comes, which ARM refuses if 16 aligned ones don't have all of it.
    fn aligned(&mut self, at: Sum, bytes: u32) -> Result<(), Unknown> {
        let is = |far: i64| far & (i64::from(bytes) - 1) == 0;
        if at.of.is_none() && !at.pc {
            return is(at.add).then_some(()).ok_or(Unknown);
        }
        let is_it = |(one, its): &(Sum, u32)| {
            (one.of, one.pc) == (at.of, at.pc) && *its >= bytes && is(one.add.wrapping_sub(at.add))
        };
        if !self.aligned.iter().any(is_it) {
            self.op(Do::Aligned { at, bytes });
            self.aligned.push((at, bytes));
        }
        Ok(())
    }

    /// The new base, and what was loaded: that is there in the end if it is the same register.
    fn written(&mut self, back: Option<(Reg, Sum)>, loaded: &[(Reg, Sum)]) {
        let mut all = [(Reg::ZR, Sum::ZERO); 3];
        let count = usize::from(back.is_some()) + loaded.len();
        for (to, &from) in all.iter_mut().zip(back.iter().chain(loaded)) {
            *to = from;
        }
        self.set(&all[..count]);
    }

    // ------------------------------------------------------------------ the way

    /// Follows the turns until they are over, and says whether that is at the head.
    fn run(&mut self) -> bool {
        /// ARM instructions in a way that is no loop, at most.
        const MOST: usize = 256;
        let state = |of: &Self| (of.word, of.arm, of.flags, of.ops.len(), of.met.len());
        let mut before = state(self);
        loop {
            // Where the last ones were done together, the way ends in front of all of them or behind.
            if self.done == 0 {
                before = state(self);
            }
            (self.place.breathe)();
            self.met.push(self.word);
            let Ok(next) = self.step() else {
                // Nothing of this one is done.
                (self.word, self.arm, self.flags) = (before.0, before.1, before.2);
                self.ops.truncate(before.3);
                self.met.truncate(before.4);
                return false;
            };
            let from = self.word;
            self.word = next.unwrap_or(self.all.head);
            if next.is_none() {
                return true;
            }
            // It doesn't follow a loop inside.
            let word = self.words.get(from as usize).copied().unwrap_or(0);
            let calls = matches!(decode(word), Inst::Bl { .. } | Inst::BranchReg { .. });
            let again = self.word <= from && !calls && self.met.contains(&self.word);
            let is_long = self.met.len() >= MOST && self.done == 0;
            if !self.all.loops && (again || is_long) {
                return false;
            }
        }
    }

    /// Which word most of the turns went to from here, and the state for those that went elsewhere. `None`: they are over.
    fn choose(&mut self) -> (Option<u32>, Box<State>) {
        let at = self.before + self.met.len();
        let next = |turn: usize| self.all.word(turn, at);
        let count = |word: Option<u32>| {
            self.turns
                .iter()
                .filter(|&&turn| next(turn) == word)
                .count()
        };
        let words = self.turns.iter().map(|&turn| next(turn));
        let most = words.max_by_key(|&word| count(word)).flatten();
        let others: Vec<usize> = self
            .turns
            .iter()
            .copied()
            .filter(|&turn| next(turn) != most)
            .collect();
        self.turns.retain(|turn| !others.contains(turn));
        let then = State {
            arm: self.arm,
            flags: self.flags,
            known: self.known.clone(),
            aligned: self.aligned.clone(),
            untagged: self.untagged.clone(),
            word: self.word,
            target: self.place.byte(self.word),
            met: at,
            turns: others,
        };
        (most, Box::new(then))
    }

    /// One instruction, and the word that comes behind it. `None`: the turn is over.
    fn step(&mut self) -> Result<Option<u32>, Unknown> {
        let word = self.word;
        let inst = decode(*self.words.get(word as usize).ok_or(Unknown)?);
        // A turn that is over goes to the head.
        let head = self.all.head;
        let (next, then) = self.choose();
        let to = self.place.byte(next.unwrap_or(head));
        let here = self.place.byte(word);
        let on = here + 4;
        // Where it goes, or the condition for the jump and its target.
        let (flags, cc, target) = match inst {
            Inst::B { off } => {
                return if to == here + i64::from(off) {
                    Ok(next)
                } else {
                    Err(Unknown)
                };
            }
            Inst::Bl { off } => {
                self.set(&[(Reg::LR, Sum::address(on))]);
                return if to == here + i64::from(off) {
                    Ok(next)
                } else {
                    Err(Unknown)
                };
            }
            Inst::BCond { cond, off, .. } => {
                let target = here + i64::from(off);
                if let (Flags::Chain(chain), false) = (self.flags, is_always(cond)) {
                    return self.branch_on(&chain, cond, [to, on, target], *then, next);
                }
                match condition(self.flags, cond)? {
                    Is::On(cc) => (self.flags, cc, target),
                    Is::Always if to == target => return Ok(next),
                    Is::Never if to == on => return Ok(next),
                    _ => return Err(Unknown),
                }
            }
            Inst::Cbz { sf, nz, rt, off } => {
                let target = here + i64::from(off);
                let a = self.read(rt);
                if a.of.is_none() && !a.pc {
                    let zero = if sf { a.add == 0 } else { a.add as u32 == 0 };
                    let known = if zero == nz { on } else { target };
                    return if to == known { Ok(next) } else { Err(Unknown) };
                }
                let compare = Compare {
                    how: How::Sub,
                    wide: sf,
                    a,
                    b: Sum::ZERO,
                };
                (Flags::Of(compare), if nz { Cc::Ne } else { Cc::E }, target)
            }
            Inst::Tbz { nz, rt, bit, off } => {
                let target = here + i64::from(off);
                let a = self.read(rt);
                if a.of.is_none() && !a.pc {
                    let known = if (a.add >> bit & 1 != 0) == nz {
                        target
                    } else {
                        on
                    };
                    return if to == known { Ok(next) } else { Err(Unknown) };
                }
                let compare = Compare {
                    how: How::Bit,
                    wide: bit >= 32,
                    a,
                    b: Sum::number(bit.into()),
                };
                (Flags::Of(compare), if nz { Cc::B } else { Cc::Ae }, target)
            }
            Inst::BranchReg { op, rn, .. } => {
                let value = self.read(rn);
                if value.of.is_some() {
                    if op == BranchOp::Ret && !self.all.loops {
                        // It goes back to whoever has called this, by the quick version's stack of the host.
                        return Err(Unknown);
                    }
                    // The others do it once more.
                    let met = then.met - 1;
                    let then = Box::new(State { met, ..*then });
                    self.op(Do::Is { value, to, then });
                    self.replace(value, Sum::address(to));
                } else if value != Sum::address(to) {
                    return Err(Unknown);
                }
                if op == BranchOp::Blr {
                    self.set(&[(Reg::LR, Sum::address(on))]);
                }
                return Ok(next);
            }
            _ => {
                if self.done != 0 {
                    self.done -= 1;
                } else {
                    self.plain(inst)?;
                }
                return if to == on { Ok(next) } else { Err(Unknown) };
            }
        };
        let (cc, other) = match to {
            _ if target == on => return if to == on { Ok(next) } else { Err(Unknown) },
            _ if to == target => (cc.not(), on),
            _ if to == on => (cc, target),
            _ => return Err(Unknown),
        };
        let then = self.other(*then, other);
        self.op(Do::If { flags, cc, then });
        self.learn(flags, cc);
        Ok(next)
    }

    /// B.cond on a chain. The way goes to the first of these, and the others are behind the branch and its target.
    fn branch_on(
        &mut self,
        chain: &Chain,
        cond: Cond,
        [to, on, target]: [i64; 3],
        then: State,
        next: Option<u32>,
    ) -> Result<Option<u32>, Unknown> {
        let (leaves, other) = match to {
            _ if target == on => return if to == on { Ok(next) } else { Err(Unknown) },
            _ if to == target => (not(cond), on),
            _ if to == on => (cond, target),
            _ => return Err(Unknown),
        };
        Trace::knows(chain, leaves)?;
        let then = self.other(then, other);
        self.op(Do::Tests {
            chain: *chain,
            cond: leaves,
            then,
        });
        self.stays(chain, leaves);
        Ok(next)
    }

    /// What the other side of a branch goes on with, so far from the first word.
    fn other(&self, then: State, target: i64) -> Box<State> {
        let word = self.place.word(target);
        let word = word.filter(|&word| (word as usize) < self.words.len());
        // No turn that went there can be followed.
        let turns = if word.is_some() {
            then.turns
        } else {
            Vec::new()
        };
        Box::new(State {
            word: word.unwrap_or(self.word),
            target,
            turns,
            ..then
        })
    }

    /// What is known where the way goes on, which is where `cc` does not hold.
    pub(super) fn learn(&mut self, flags: Flags, cc: Cc) {
        if let Flags::Of(Compare {
            how: How::Sub,
            wide: true,
            a,
            b,
        }) = flags
            && cc == Cc::Ne
        {
            match (a.of, b.of) {
                (Some(_), None) => self.replace(a, b),
                (None, Some(_)) => self.replace(b, a),
                _ => {}
            }
        }
    }

    /// Whatever has this value has this number.
    fn replace(&mut self, value: Sum, number: Sum) {
        for register in 0..32 {
            if self.arm[usize::from(register)] == value {
                self.arm[usize::from(register)] = number;
                self.op(Do::Set {
                    register,
                    to: number,
                });
            }
        }
    }
}

impl State {
    /// As a turn begins.
    pub(super) fn new(arm: &[Sum; 32], flags: Flags, turns: &Turns<'_>) -> Box<State> {
        Box::new(State {
            arm: *arm,
            flags,
            known: Vec::new(),
            aligned: Vec::new(),
            untagged: Vec::new(),
            word: turns.head,
            target: 0,
            met: 0,
            turns: (0..turns.count()).collect(),
        })
    }
}

/// Whether a condition holds.
#[derive(Clone, Copy)]
pub(super) enum Is {
    Always,
    Never,
    On(Cc),
}

/// A condition of ARM's by the flags that an x86 comparison sets, or that `ax_to_flags` has restored.
pub(super) fn condition(flags: Flags, cond: Cond) -> Result<Is, Unknown> {
    let how = match flags {
        _ if is_always(cond) => return Ok(Is::Always),
        Flags::Saved => How::Sub,
        Flags::Of(compare) => compare.how,
        Flags::Known(nzcv) if with(cond, nzcv) => return Ok(Is::Always),
        Flags::Known(_) => return Ok(Is::Never),
        // It has a condition for each comparison.
        Flags::Chain(_) => return Err(Unknown),
    };
    Ok(Is::On(match (cond, how) {
        (Cond::Eq, _) => Cc::E,
        (Cond::Ne, _) => Cc::Ne,
        (Cond::Mi, _) => Cc::S,
        (Cond::Pl, _) => Cc::Ns,
        (Cond::Vs, _) => Cc::O,
        (Cond::Vc, _) => Cc::No,
        (Cond::Ge, _) => Cc::Ge,
        (Cond::Lt, _) => Cc::L,
        (Cond::Gt, _) => Cc::G,
        (Cond::Le, _) => Cc::Le,
        // C and V are 0.
        (Cond::Cs | Cond::Hi, How::And) => return Ok(Is::Never),
        (Cond::Cc | Cond::Ls, How::And) => return Ok(Is::Always),
        (Cond::Cs, How::Sub) => Cc::Ae,
        (Cond::Cc, How::Sub) => Cc::B,
        (Cond::Hi, How::Sub) => Cc::A,
        (Cond::Ls, How::Sub) => Cc::Be,
        (Cond::Cs, How::Add) => Cc::B,
        (Cond::Cc, How::Add) => Cc::Ae,
        (Cond::Al | Cond::Nv, _) | (Cond::Hi | Cond::Ls, How::Add) | (_, How::Bit) => {
            return Err(Unknown);
        }
    }))
}
