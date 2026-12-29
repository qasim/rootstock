//! Rounds of AES.
//!
//! ARM adds a round's key before the round, x86 behind it. So one round costs an XOR more here; of rounds that follow each other each
//! takes the next one's key in, and only the first has that XOR. What the register then has in between is not what it has on ARM, so
//! the rounds are one instruction for everybody else. Code has the rounds of several blocks in turns.

use a64::{Crypto2Op, Inst, Lanes, V, V3Op};

use crate::asm::Vop;
use crate::emit::{Done, Emitter, Uncovered};
use crate::vop::*;

/// How many instructions are taken together at most: ten rounds of eight blocks, with room to spare.
const MOST: usize = 192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    /// AESE or AESD, and the mixing of columns behind it.
    Round { decrypts: bool, mixes: bool },
    /// EOR.
    Sum,
}

/// `d = d op with`, and a sum's other operand is `n`.
#[derive(Clone, Copy, Debug)]
struct Step {
    what: What,
    d: V,
    n: V,
    with: V,
}

impl Step {
    fn new(inst: &Inst) -> Option<Step> {
        let (what, d, n, with) = match *inst {
            Inst::Crypto2 {
                op: op @ (Crypto2Op::Aese | Crypto2Op::Aesd),
                vd,
                vn,
            } => {
                let what = What::Round {
                    decrypts: op == Crypto2Op::Aesd,
                    mixes: false,
                };
                (what, vd, vd, vn)
            }
            Inst::V3 {
                op: V3Op::Eor,
                lanes: Lanes::Full,
                vd,
                vn,
                vm,
                ..
            } => (What::Sum, vd, vn, vm),
            _ => return None,
        };
        Some(Step { what, d, n, with })
    }

    fn is_round(self) -> bool {
        self.what != What::Sum
    }

    /// What this one adds to `to` before anything else, if it is that and leaves the result in `to` too.
    fn adds_to(self, to: V) -> Option<V> {
        match (self.d == to, self.n == to, self.with == to) {
            (true, true, false) => Some(self.with),
            (true, false, true) => Some(self.n),
            _ => None,
        }
    }

    fn touches(self, register: V) -> bool {
        [self.d, self.n, self.with].contains(&register)
    }
}

/// The next step that has to do with what the first of these leaves, if all it does is to add another register to that; and that one,
/// if it has by then what it has now.
fn next_key(steps: &[Step]) -> Option<(usize, V)> {
    let (first, behind) = steps.split_first()?;
    let at = behind.iter().position(|step| step.touches(first.d))?;
    let key = behind[at].adds_to(first.d)?;
    let changes = behind[..at].iter().any(|step| step.d == key);
    (!changes).then_some((at + 1, key))
}

impl Emitter<'_> {
    /// This round, and those behind it that can take their keys from the ones before.
    pub(super) fn rounds_of_aes(&mut self, inst: &Inst) -> Done {
        let first = Step::new(inst).ok_or(Uncovered)?;
        let mut steps = [first; MOST];
        // Behind how many instructions each step ends, counted from the first.
        let mut ends = [1; MOST];
        let (mut count, mut taken) = (0, 1);
        let mut step = Some(first);
        while let Some(mut one) = step {
            if let What::Round { decrypts, .. } = one.what {
                let mixing = if decrypts {
                    Crypto2Op::Aesimc
                } else {
                    Crypto2Op::Aesmc
                };
                let mixes = self.ahead(taken - 1).is_some_and(|(next, _)| {
                    matches!(next, Inst::Crypto2 { op, vd, vn } if op == mixing && [vd, vn] == [one.d; 2])
                });
                one.what = What::Round { decrypts, mixes };
                taken += u8::from(mixes);
            }
            (steps[count], ends[count]) = (one, taken);
            count += 1;
            if count == MOST || usize::from(taken) + 2 > MOST {
                break;
            }
            step = (self.ahead(taken - 1)).and_then(|(next, _)| Step::new(&next));
            taken += 1;
        }
        // Up to the last that takes something from one before.
        let mut last = 0;
        for at in 0..count {
            if steps[at].is_round()
                && let Some((by, _)) = next_key(&steps[at..count])
            {
                last = last.max(at + by);
            }
        }
        for _ in 1..ends[last] {
            self.fuse();
        }
        self.these_steps(&steps[..=last]);
        Ok(())
    }

    fn these_steps(&mut self, steps: &[Step]) {
        let [t0, ..] = self.vector_scratch();
        // Steps whose sum is in their register already.
        let mut summed = [false; MOST];
        for (at, step) in steps.iter().enumerate() {
            let What::Round { decrypts, mixes } = step.what else {
                if !summed[at] {
                    let (a, b) = self.vector_either(step.n, step.with, t0);
                    let to = self.vector_dest(step.d, t0);
                    self.asm.vector(VPXOR, to, a, b);
                    self.vector_write(step.d, to);
                }
                continue;
            };
            let from = if summed[at] {
                self.vector_read(step.d, t0)
            } else {
                let (a, b) = self.vector_either(step.d, step.with, t0);
                self.asm.vector(VPXOR, t0, a, b);
                t0
            };
            let key = if let Some((by, key)) = next_key(&steps[at..]) {
                summed[at + by] = true;
                self.vector_operand(key)
            } else {
                self.asm.constant(0)
            };
            let op: Vop = match (decrypts, mixes) {
                (false, true) => VAESENC,
                (false, false) => VAESENCLAST,
                (true, true) => VAESDEC,
                (true, false) => VAESDECLAST,
            };
            let to = self.vector_dest(step.d, t0);
            self.asm.vector(op, to, from, key);
            self.vector_write(step.d, to);
        }
    }
}
