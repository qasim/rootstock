//! Half precision on vectors: in single precision and back.
//!
//! The way there is exact, and traps for a signaling NaN. A single has more than twice the digits of a
//! half, and two over: so a sum, difference, product, quotient or root that is rounded to a single and
//! then to a half is the exact one rounded once, in every direction, and it is inexact if either step is.
//! No result between is a denormal single, so FPCR.FZ changes nothing, as it does not on ARM. For a
//! product with a sum the digits do not suffice; `accumulate_halves` sees to that.
//!
//! With FPCR.FZ16 or AHP the runtime does all of this, and with DN too, for the NaNs.

use a64::{Inst, Lanes, Size, V, V2Op, V3Op};
use unit::Ctx;

use super::{AS_MXCSR, DOWN, QUIET, TO_EVEN, TO_ZERO, UP, power};
use crate::asm::{Cc, Mem, Vop, Xmm};
use crate::emit::{Done, Emitter, Uncovered};
use crate::vector::{SRAD, SRLD, SRLDQ, SRLQ, splat};
use crate::vop::*;

/// The predicates of `VCMPPS`: the first lets a quiet NaN pass, the others trap for it.
const EQUAL: u8 = 0;
const LESS: u8 = 1;
const LESS_OR_EQUAL: u8 = 2;
const GREATER_OR_EQUAL: u8 = 13;
const GREATER: u8 = 14;

/// All bits of a single but its sign.
const DIGITS: u64 = 0x7fff_ffff;
const SIGN: u64 = 0x8000_0000;

/// How a number becomes an integer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Nearest {
    /// As `VROUNDPS` does it with this immediate.
    By(u8),
    /// Ties go away from zero.
    Away,
}

/// Whether the instruction takes the upper half of its registers.
const fn is_upper(op: V3Op) -> bool {
    matches!(op, V3Op::Fmlal2 | V3Op::Fmlsl2)
}

impl Emitter<'_> {
    /// The instructions of this module.
    pub(crate) fn half_float(&mut self, inst: &Inst) -> Done {
        if self.ctx.has(Ctx::FP_HALF) || self.ctx.has(Ctx::FP_ONE_NAN) {
            return Err(Uncovered);
        }
        let [_, u, _] = self.vector_scratch();
        match *inst {
            Inst::V3 {
                op,
                esz: Size::H,
                lanes,
                vd,
                vn,
                vm,
            } => match op {
                V3Op::Fadd | V3Op::Fsub | V3Op::Fmul | V3Op::Fmulx | V3Op::Fdiv | V3Op::Fabd => {
                    self.widen_halves(u, vm, lanes);
                    self.calculate_halves(op, lanes, vd, vn);
                }
                V3Op::Fmla | V3Op::Fmls => {
                    self.widen_halves(u, vm, lanes);
                    self.accumulate_halves(op == V3Op::Fmls, lanes, vd, vn);
                }
                V3Op::Fmax | V3Op::Fmaxnm => self.extreme_halves(true, lanes, vd, vn, vm),
                V3Op::Fmin | V3Op::Fminnm => self.extreme_halves(false, lanes, vd, vn, vm),
                V3Op::Faddp if lanes != Lanes::One => self.add_pairs_of_halves(lanes, vd, vn, vm),
                V3Op::Fcmeq | V3Op::Fcmge | V3Op::Fcmgt | V3Op::Facge | V3Op::Facgt => {
                    self.widen_halves(u, vm, lanes);
                    let predicate = match op {
                        V3Op::Fcmeq => EQUAL,
                        V3Op::Fcmge | V3Op::Facge => GREATER_OR_EQUAL,
                        _ => GREATER,
                    };
                    let magnitudes = matches!(op, V3Op::Facge | V3Op::Facgt);
                    self.compare_halves(predicate, magnitudes, lanes, vd, vn);
                }
                _ => return Err(Uncovered),
            },
            Inst::VElem {
                op: op @ (V3Op::Fmul | V3Op::Fmulx | V3Op::Fmla | V3Op::Fmls),
                esz: Size::H,
                lanes,
                vd,
                vn,
                vm,
                idx,
            } => {
                self.spread_lane(Size::H, u, vm, idx);
                if lanes == Lanes::One {
                    let one = self.asm.constant(0xffff);
                    self.asm.vector(VPAND, u, u, one);
                }
                self.vector1(VCVTPH2PS.wide_if(lanes == Lanes::Full), u, u);
                if matches!(op, V3Op::Fmla | V3Op::Fmls) {
                    self.accumulate_halves(op == V3Op::Fmls, lanes, vd, vn);
                } else {
                    self.calculate_halves(op, lanes, vd, vn);
                }
            }
            Inst::V3 {
                op: op @ (V3Op::Fmlal | V3Op::Fmlal2 | V3Op::Fmlsl | V3Op::Fmlsl2),
                lanes,
                vd,
                vn,
                vm,
                ..
            } if !self.flushes() => {
                self.widen_part(u, vm, lanes, is_upper(op));
                self.accumulate_widened(op, lanes, vd, vn);
            }
            Inst::VElem {
                op: op @ (V3Op::Fmlal | V3Op::Fmlal2 | V3Op::Fmlsl | V3Op::Fmlsl2),
                lanes,
                vd,
                vn,
                vm,
                idx,
                ..
            } if !self.flushes() => {
                self.spread_lane(Size::H, u, vm, idx);
                if lanes == Lanes::Low {
                    let two = self.asm.constant(u32::MAX.into());
                    self.asm.vector(VPAND, u, u, two);
                }
                self.vector1(VCVTPH2PS, u, u);
                self.accumulate_widened(op, lanes, vd, vn);
            }
            Inst::V2 {
                op,
                esz: Size::H,
                lanes,
                vd,
                vn,
            } => return self.one_vector_of_halves(op, lanes, vd, vn),
            Inst::VFixed {
                to_int,
                signed,
                esz: Size::H,
                lanes,
                vd,
                vn,
                fbits,
            } => {
                if to_int {
                    self.halves_to_integers(signed, Nearest::By(TO_ZERO), fbits, lanes, vd, vn);
                } else {
                    self.halves_from_integers(signed, fbits, lanes, vd, vn);
                }
            }
            _ => return Err(Uncovered),
        }
        Ok(())
    }

    // ------------------------------------------------------------------ there and back

    /// `to` = the halves as singles: eight, four, or one with zeros beside it.
    fn widen_halves(&mut self, to: Xmm, from: V, lanes: Lanes) {
        if lanes == Lanes::One {
            return self.widen_half(to, from);
        }
        let from = self.vector_operand(from);
        self.vector1(VCVTPH2PS.wide_if(lanes == Lanes::Full), to, from);
    }

    /// `to` = the lower or the upper half of the halves of a register as singles: four, or two with zeros beside them.
    fn widen_part(&mut self, to: Xmm, from: V, lanes: Lanes, upper: bool) {
        let n = self.vector_read(from, to);
        match (lanes, upper) {
            (Lanes::Full, false) => return self.vector1(VCVTPH2PS, to, n),
            (Lanes::Full, true) => self.vector_shift(SRLDQ, to, n, 8),
            (_, false) => {
                let two = self.asm.constant(u32::MAX.into());
                self.asm.vector(VPAND, to, n, two);
            }
            (_, true) => {
                // What is above goes, and then what is below.
                self.vector1(VMOVQ, to, n);
                self.vector_shift(SRLQ, to, to, 32);
            }
        }
        self.vector1(VCVTPH2PS, to, to);
    }

    /// The register = the singles rounded to halves.
    fn write_halves(&mut self, vd: V, lanes: Lanes, from: Xmm) {
        let (size, wide) = match lanes {
            Lanes::Full => (Size::Q, true),
            Lanes::Low => (Size::D, false),
            Lanes::One => (Size::H, false),
        };
        let to = self.vector_dest(vd, from);
        let narrow = VCVTPS2PH.wide_if(wide);
        self.asm.vector_into(narrow, to, from, Some(AS_MXCSR));
        self.vector_write_low(vd, size, to);
    }

    /// The register = the lower halves of the 32-bit elements of `t`, as `pack` narrows them. Overwrites
    /// the second scratch register.
    fn write_packed(&mut self, pack: Vop, vd: V, lanes: Lanes) {
        let [t, u, _] = self.vector_scratch();
        if lanes == Lanes::Full {
            self.asm.vector_into(VEXTRACTI128, u, t, Some(1));
        }
        let to = self.vector_target(vd, lanes, t);
        self.asm.vector(pack, to, t, u);
        self.vector_finish(vd, lanes, Size::H, to);
    }

    /// `to = op(from, value)`, with the value in every single.
    fn with_each(&mut self, op: Vop, lanes: Lanes, to: Xmm, from: Xmm, value: u64) {
        let wide = lanes == Lanes::Full;
        let value = splat(Size::S, value);
        let value = if wide {
            self.asm.constant_twice(value)
        } else {
            self.asm.constant(value)
        };
        self.asm.vector(op.wide_if(wide), to, from, value);
    }

    // ------------------------------------------------------------------ arithmetic

    /// The second factor or term is in the second scratch register.
    fn calculate_halves(&mut self, op: V3Op, lanes: Lanes, vd: V, vn: V) {
        let [t, u, _] = self.vector_scratch();
        self.widen_halves(t, vn, lanes);
        let (one, all) = match op {
            V3Op::Fadd => (VADDSS, VADDPS),
            V3Op::Fsub | V3Op::Fabd => (VSUBSS, VSUBPS),
            V3Op::Fdiv => (VDIVSS, VDIVPS),
            // Zero times infinity is invalid for x86, and FMULX's 2 is the runtime's.
            _ => (VMULSS, VMULPS),
        };
        if lanes == Lanes::One {
            self.asm.vector(one, t, t, u);
        } else {
            let wide = lanes == Lanes::Full;
            self.asm.vector(all.wide_if(wide), t, t, u);
        }
        if op != V3Op::Fabd {
            return self.write_halves(vd, lanes, t);
        }
        // The sign goes when all is rounded, as it may say in which direction.
        let narrow = VCVTPS2PH.wide_if(lanes == Lanes::Full);
        self.asm.vector_into(narrow, t, t, Some(AS_MXCSR));
        let to = self.vector_target(vd, lanes, t);
        let bits = self.asm.constant(splat(Size::H, 0x7fff));
        self.asm.vector(VPAND, to, t, bits);
        self.vector_finish(vd, lanes, Size::H, to);
    }

    /// FMLA and FMLS, with the second factor in the second scratch register.
    ///
    /// The product is exact. If the sum is not, it has been rounded to a single, and rounding that to a
    /// half can only go wrong where it is halfway between two halves, or below the least normal half, where
    /// these are further apart. Then [`Emitter::make_odd`] looks at what was lost. A sum of zero is exact, and
    /// frequent: networks of neurons multiply many zeros.
    fn accumulate_halves(&mut self, minus: bool, lanes: Lanes, vd: V, vn: V) {
        let [t, u, w] = self.vector_scratch();
        let wide = lanes == Lanes::Full;
        let product = Self::waiting(0);
        self.widen_halves(t, vn, lanes);
        if minus && lanes == Lanes::One {
            // The zeros beside it stay as they are: rounding down, one of each sign would make a negative one.
            let sign = self.asm.constant(SIGN.into());
            self.asm.vector(VXORPS, t, t, sign);
        } else if minus {
            self.with_each(VXORPS, lanes, t, t, SIGN);
        }
        self.asm.vector(VMULPS.wide_if(wide), t, t, u);
        self.widen_halves(u, vd, lanes);
        // ARM takes the sum's NaN before those of the factors, as x86 takes the first source's.
        self.asm.vector(VADDPS.wide_if(wide), w, u, t);
        self.asm
            .vector_store(VMOVUPS_STORE.wide_if(wide), product, t);
        // u: negative where the size is over zero and up to the least normal half. The sum may have been rounded up to that.
        self.with_each(VPAND, lanes, u, w, DIGITS);
        self.with_each(VPSUBD, lanes, t, u, power(Size::S, -14) + 1);
        self.with_each(VPSUBD, lanes, u, u, 1);
        self.asm.vector(VPANDN.wide_if(wide), u, u, t);
        // t: that, or ones where it is halfway.
        self.with_each(VPAND, lanes, t, w, 0x1fff);
        self.with_each(VPCMPEQD, lanes, t, t, 0x1000);
        self.asm.vector(VPOR.wide_if(wide), t, t, u);
        self.with_each_flags(lanes, t, SIGN);
        let ordinary = self.asm.skip_if(Cc::E);
        self.widen_halves(u, vd, lanes);
        self.make_odd(wide, product);
        self.tell_underflow(wide, t, w);
        self.asm.land(ordinary);
        self.write_halves(vd, lanes, w);
    }

    /// The last scratch register has the sum of the second one and of `product`, rounded to singles. Changes it to the other single
    /// next to the exact sum where it is not exact and its last bit is not set.
    ///
    /// No half and no number halfway between two has that bit, so the one that has it is on the same side of
    /// each of these as the exact sum. Rounding it to a half is then as rounding the exact sum once, in every
    /// direction, and where halves are denormal too.
    ///
    /// Taking first the one term away from the sum and then the other says on which side of the exact sum it
    /// is. Neither order says the wrong side, as rounding keeps the order of numbers, and the one that begins
    /// with the larger term is exact. If the sum is exact, both say zero.
    fn make_odd(&mut self, wide: bool, product: Mem) {
        /// `VCMPPS`: other than, but not for a NaN, which does not trap either and stays as it is.
        const OTHER: u8 = 12;
        let [t, u, w] = self.vector_scratch();
        let subtract = VSUBPS.wide_if(wide);
        // t: the sum less the exact one, by its sign, or zero.
        self.asm.vector(subtract, t, w, product);
        self.asm.vector(subtract, t, t, u);
        self.asm.vector(subtract, u, w, u);
        self.asm.vector(subtract, u, u, product);
        self.asm.vector(VADDPS.wide_if(wide), t, t, u);
        // u: zeros where the exact sum is nearer to zero.
        self.asm.vector(VPXOR.wide_if(wide), u, t, w);
        self.vector_shift(SRAD.wide_if(wide), u, u, 31);
        // t: ones where the sum is not exact.
        let zero = if wide {
            self.asm.constant_twice(0)
        } else {
            self.asm.constant(0)
        };
        self.asm.vector_imm(VCMPPS.wide_if(wide), t, t, zero, OTHER);
        // Cut off towards zero, with the last bit set for what was lost.
        self.asm.vector(VPANDN.wide_if(wide), u, u, t);
        self.asm.vector(VPADDD.wide_if(wide), w, w, u);
        self.vector_shift(SRLD.wide_if(wide), t, t, 31);
        self.asm.vector(VPOR.wide_if(wide), w, w, t);
    }

    /// FMLAL, FMLSL and those of the upper half, with the second factor in the second scratch register.
    ///
    /// A single has the product as it is, so the sum is rounded once. The NaNs are as in `accumulate_halves`. With FPCR.FZ set the
    /// runtime does them, as x86 says nothing of a denormal addend beside a NaN.
    fn accumulate_widened(&mut self, op: V3Op, lanes: Lanes, vd: V, vn: V) {
        let [t, u, _] = self.vector_scratch();
        self.widen_part(t, vn, lanes, is_upper(op));
        if matches!(op, V3Op::Fmlsl | V3Op::Fmlsl2) {
            // Those of the zeros beside two stay as they are, as in `accumulate_halves`.
            let counted = if lanes == Lanes::Full { 0 } else { 64 };
            let signs = self
                .asm
                .constant(splat(Size::S, SIGN) & u128::MAX >> counted);
            self.asm.vector(VXORPS, t, t, signs);
        }
        self.asm.vector(VMULPS, t, t, u);
        let mut addend = self.vector_read(vd, u);
        if lanes == Lanes::Low {
            self.vector1(VMOVQ, u, addend);
            addend = u;
        }
        let to = self.vector_dest(vd, t);
        self.asm.vector(VADDPS, to, addend, t);
        let size = if lanes == Lanes::Full {
            Size::Q
        } else {
            Size::D
        };
        self.vector_write_low(vd, size, to);
    }

    /// The Z flag = no single of `value` has any of these bits.
    fn with_each_flags(&mut self, lanes: Lanes, value: Xmm, bits: u64) {
        let wide = lanes == Lanes::Full;
        let bits = splat(Size::S, bits);
        let bits = if wide {
            self.asm.constant_twice(bits)
        } else {
            self.asm.constant(bits)
        };
        self.asm.vector_flags(VPTEST.wide_if(wide), value, bits);
    }

    /// Both ways round, for two zeros. Any NaN traps.
    fn extreme_halves(&mut self, largest: bool, lanes: Lanes, vd: V, vn: V, vm: V) {
        let [t, u, w] = self.vector_scratch();
        let wide = lanes == Lanes::Full;
        self.widen_halves(t, vn, lanes);
        self.widen_halves(u, vm, lanes);
        let (op, both) = if largest {
            (VMAXPS, VANDPS)
        } else {
            (VMINPS, VORPS)
        };
        self.asm.vector(op.wide_if(wide), w, t, u);
        self.asm.vector(op.wide_if(wide), t, u, t);
        self.asm.vector(both.wide_if(wide), t, t, w);
        self.write_halves(vd, lanes, t);
    }

    /// FADDP.
    fn add_pairs_of_halves(&mut self, lanes: Lanes, vd: V, vn: V, vm: V) {
        let [t, u, w] = self.vector_scratch();
        let wide = lanes == Lanes::Full;
        self.widen_halves(t, vn, lanes);
        self.widen_halves(u, vm, lanes);
        self.each_second_of(wide, w, t, u);
        self.asm.vector(VADDPS.wide_if(wide), t, w, t);
        if wide {
            // It took two pairs of each in turn.
            self.vector1_imm(VPERMQ, t, t, 0b11_01_10_00);
        }
        self.write_halves(vd, lanes, t);
    }

    // ------------------------------------------------------------------ comparison

    /// With what the second scratch register has.
    fn compare_halves(&mut self, predicate: u8, magnitudes: bool, lanes: Lanes, vd: V, vn: V) {
        let [t, u, _] = self.vector_scratch();
        let wide = lanes == Lanes::Full;
        self.widen_halves(t, vn, lanes);
        if magnitudes {
            self.with_each(VANDPS, lanes, t, t, DIGITS);
            self.with_each(VANDPS, lanes, u, u, DIGITS);
        }
        self.asm
            .vector_imm(VCMPPS.wide_if(wide), t, t, u, predicate);
        self.write_packed(VPACKSSDW, vd, lanes);
    }

    // ------------------------------------------------------------------ one vector

    fn one_vector_of_halves(&mut self, op: V2Op, lanes: Lanes, vd: V, vn: V) -> Done {
        let [t, u, _] = self.vector_scratch();
        let wide = lanes == Lanes::Full;
        let nearest = match op {
            V2Op::Fcvtzs | V2Op::Fcvtzu | V2Op::Frintz => Nearest::By(TO_ZERO),
            V2Op::Fcvtns | V2Op::Fcvtnu | V2Op::Frintn => Nearest::By(TO_EVEN | QUIET),
            V2Op::Fcvtms | V2Op::Fcvtmu | V2Op::Frintm => Nearest::By(DOWN | QUIET),
            V2Op::Fcvtps | V2Op::Fcvtpu | V2Op::Frintp => Nearest::By(UP | QUIET),
            V2Op::Frintx => Nearest::By(AS_MXCSR),
            V2Op::Frinti => Nearest::By(AS_MXCSR | QUIET),
            _ => Nearest::Away,
        };
        match op {
            V2Op::Fcmeq | V2Op::Fcmge | V2Op::Fcmgt | V2Op::Fcmle | V2Op::Fcmlt => {
                let predicate = match op {
                    V2Op::Fcmeq => EQUAL,
                    V2Op::Fcmge => GREATER_OR_EQUAL,
                    V2Op::Fcmgt => GREATER,
                    V2Op::Fcmle => LESS_OR_EQUAL,
                    _ => LESS,
                };
                self.asm.vector(VXORPS, u, u, u);
                self.compare_halves(predicate, false, lanes, vd, vn);
            }
            // No arithmetic: a NaN is like any other number.
            V2Op::Fabs | V2Op::Fneg => {
                let n = self.vector_read(vn, t);
                let to = self.vector_target(vd, lanes, t);
                let (op, bits) = if op == V2Op::Fabs {
                    (VPAND, 0x7fff)
                } else {
                    (VPXOR, 0x8000)
                };
                let bits = self.asm.constant(splat(Size::H, bits));
                self.asm.vector(op, to, n, bits);
                self.vector_finish(vd, lanes, Size::H, to);
            }
            V2Op::Fsqrt => {
                self.widen_halves(t, vn, lanes);
                self.vector1(VSQRTPS.wide_if(wide), t, t);
                self.write_halves(vd, lanes, t);
            }
            V2Op::Frintn
            | V2Op::Frintm
            | V2Op::Frintp
            | V2Op::Frintz
            | V2Op::Frinta
            | V2Op::Frintx
            | V2Op::Frinti => {
                self.widen_halves(t, vn, lanes);
                self.round_singles(nearest, lanes, t, t);
                self.write_halves(vd, lanes, t);
            }
            V2Op::Fcvtzs | V2Op::Fcvtns | V2Op::Fcvtms | V2Op::Fcvtps | V2Op::Fcvtas => {
                self.halves_to_integers(true, nearest, 0, lanes, vd, vn);
            }
            V2Op::Fcvtzu | V2Op::Fcvtnu | V2Op::Fcvtmu | V2Op::Fcvtpu | V2Op::Fcvtau => {
                self.halves_to_integers(false, nearest, 0, lanes, vd, vn);
            }
            V2Op::Scvtf => self.halves_from_integers(true, 0, lanes, vd, vn),
            V2Op::Ucvtf => self.halves_from_integers(false, 0, lanes, vd, vn),
            _ => return Err(Uncovered),
        }
        Ok(())
    }

    /// `to` = the integers next to `from`, which were halves. Changes the last scratch register.
    fn round_singles(&mut self, nearest: Nearest, lanes: Lanes, to: Xmm, from: Xmm) {
        let [_, _, w] = self.vector_scratch();
        let wide = lanes == Lanes::Full;
        let round = VROUNDPS.wide_if(wide);
        match nearest {
            Nearest::By(how) => self.vector1_imm(round, to, from, how),
            Nearest::Away => {
                // A half added on the number's side, which is exact, and cut off.
                self.with_each(VANDPS, lanes, w, from, SIGN);
                self.with_each(VORPS, lanes, w, w, power(Size::S, -1));
                self.asm.vector(VADDPS.wide_if(wide), w, w, from);
                self.vector1_imm(round, to, w, TO_ZERO);
            }
        }
    }

    // ------------------------------------------------------------------ integers

    fn halves_to_integers(
        &mut self,
        signed: bool,
        nearest: Nearest,
        fbits: u8,
        lanes: Lanes,
        vd: V,
        vn: V,
    ) {
        let [t, u, w] = self.vector_scratch();
        let wide = lanes == Lanes::Full;
        let convert = VCVTTPS2DQ.wide_if(wide);
        self.widen_halves(u, vn, lanes);
        if fbits != 0 {
            self.with_each(VMULPS, lanes, u, u, power(Size::S, fbits.into()));
        }
        // An infinity or a NaN traps in the first conversion.
        self.round_singles(nearest, lanes, t, u);
        self.vector1(convert, t, t);
        // Out of range is invalid, and not also inexact.
        if signed {
            self.with_each(VPADDD, lanes, w, t, 0x8000);
            self.with_each_flags(lanes, w, 0xffff_0000);
        } else {
            self.with_each_flags(lanes, t, 0xffff_0000);
        }
        self.rare_if(Cc::Ne);
        // This one is for what it tells of digits lost.
        self.vector1(convert, u, u);
        let pack = if signed { VPACKSSDW } else { VPACKUSDW };
        self.write_packed(pack, vd, lanes);
    }

    fn halves_from_integers(&mut self, signed: bool, fbits: u8, lanes: Lanes, vd: V, vn: V) {
        let [t, ..] = self.vector_scratch();
        let wide = lanes == Lanes::Full;
        let mut from = self.vector_operand(vn);
        if lanes == Lanes::One {
            let n = self.vector_read(vn, t);
            let one = self.asm.constant(0xffff);
            self.asm.vector(VPAND, t, n, one);
            from = t.into();
        }
        let extend = if signed { VPMOVSXWD } else { VPMOVZXWD };
        self.vector1(extend.wide_if(wide), t, from);
        self.vector1(VCVTDQ2PS.wide_if(wide), t, t);
        if fbits != 0 {
            self.with_each(VMULPS, lanes, t, t, power(Size::S, -i32::from(fbits)));
        }
        self.write_halves(vd, lanes, t);
    }
}
