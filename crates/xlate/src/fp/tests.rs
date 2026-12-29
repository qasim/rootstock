//! What the code does on this CPU, against `soft`, which is held to an ARM chip's answers.
extern crate std;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use alloc::{format, vec};
use std::{is_x86_feature_detected, println};

use a64::{Cond, Fp1Op, Fp2Op, Inst, Lanes, Reg, Size, V, V2Op, V3Op, VNarrowOp, decode};
use a64_tests::random::Random;
use a64_tests::values::{Pair, float, integer, partner, product};
use a64_tests::{CODE_AT, Machine, Outcome, State, WINDOW_AT, WINDOW_BYTES, Window};
use run_user::{Error, Tester};
use runtime::{Host, Reach, Translate, Undone};
use state::{Cpu, Features, Flags, Plan, Vcpu, to_arm};
use unit::{Ctx, FlagsAt, Hints, NoPeek, Peek, Unit};

use by_hand::{Translator, operate};

use crate::Request;

const FZ16: u32 = 1 << 19;
const FZ: u32 = 1 << 24;
const DN: u32 = 1 << 25;
const AHP: u32 = 1 << 26;

const UNDERFLOW: u32 = 1 << 3;
const INEXACT: u32 = 1 << 4;
const INPUT_DENORMAL: u32 = 1 << 7;

/// The fields of an instruction's word that name registers, by their lowest bits.
#[derive(Clone, Copy)]
enum Field {
    Vector(u32),
    /// Of the lower half of the registers.
    LowVector(u32),
    General(u32),
}

impl Field {
    /// The field with the register's number in it.
    fn with(self, register: u32) -> u32 {
        match self {
            Field::Vector(at) | Field::General(at) => register << at,
            Field::LowVector(at) => (register & 15) << at,
        }
    }
}

/// The register fields of a scalar floating-point instruction. `None`: it is another one.
fn fields(inst: &Inst) -> Option<Vec<Field>> {
    use Field::{General as X, Vector as D};
    Some(match inst {
        Inst::FmovToGp { .. } | Inst::FpToInt { .. } | Inst::Fjcvtzs { .. } => vec![X(0), D(5)],
        Inst::FmovFromGp { .. } | Inst::IntToFp { .. } => vec![D(0), X(5)],
        Inst::Fp1 { .. } | Inst::Fcvt { .. } | Inst::Bfcvt { .. } => vec![D(0), D(5)],
        Inst::Fp2 { .. } | Inst::Fcsel { .. } => vec![D(0), D(5), D(16)],
        Inst::Fp3 { .. } => vec![D(0), D(5), D(16), D(10)],
        Inst::Fcmp { .. } | Inst::Fccmp { .. } => vec![D(5), D(16)],
        Inst::FcmpZero { .. } => vec![D(5)],
        Inst::FmovImm { .. } => vec![D(0)],
        _ => return None,
    })
}

/// Every form of every scalar floating-point instruction, with all registers 0, by its name.
fn forms() -> BTreeMap<String, Vec<u32>> {
    let mut forms = BTreeMap::<String, Vec<u32>>::new();
    for bits in 0..1u32 << 21 {
        // Bits 31 and 24 to 10, and the lowest 5, which are not a register everywhere.
        let word = bits >> 20 << 31 | 0xf << 25 | (bits >> 5 & 0x7fff) << 10 | bits & 31;
        let inst = decode(word);
        let Some(fields) = fields(&inst) else {
            continue;
        };
        let register = fields.iter().fold(0, |all, field| all | field.with(31));
        if word & register == 0 {
            let name = inst.to_string();
            let name = name.split(' ').next().unwrap_or_default();
            let fixed = matches!(
                inst,
                Inst::FpToInt { fbits: 1.., .. } | Inst::IntToFp { fbits: 1.., .. }
            );
            forms
                .entry(format!("{name}{}", if fixed { " fixed" } else { "" }))
                .or_default()
                .push(word);
        }
    }
    forms
}

/// The same of the instructions of the vector group, by their names and sizes. Those are the ones that
/// `soft` knows.
fn vector_forms() -> BTreeMap<String, Vec<u32>> {
    let mut forms = BTreeMap::<String, Vec<u32>>::new();
    for bits in 0..1u32 << 18 {
        // Bits 30 to 28 and 24 to 10.
        let word = (bits >> 15) << 28 | 7 << 25 | (bits & 0x7fff) << 10;
        let inst = decode(word);
        let Some(fields) = vector_fields(&inst) else {
            continue;
        };
        let register = fields.iter().fold(0, |all, field| all | field.with(31));
        if word & register == 0 && operate(&mut Cpu::RESET.clone(), 0, word) {
            let name = inst.to_string();
            let name = name.split(' ').next().unwrap_or_default();
            let (size, lanes) = lanes_of(&inst);
            forms
                .entry(format!("{name} {size:?} {lanes:?}"))
                .or_default()
                .push(word);
        }
    }
    forms
}

/// The register fields of an instruction of the vector group.
fn vector_fields(inst: &Inst) -> Option<Vec<Field>> {
    use Field::{LowVector, Vector as D};
    Some(match inst {
        Inst::V3 { .. } | Inst::Fcadd { .. } | Inst::Fcmla { .. } => vec![D(0), D(5), D(16)],
        Inst::VElem { esz: Size::H, .. } => vec![D(0), D(5), LowVector(16)],
        Inst::VElem { .. } | Inst::FcmlaElem { .. } => vec![D(0), D(5), D(16)],
        Inst::V2 { .. }
        | Inst::VAcross { .. }
        | Inst::VPair { .. }
        | Inst::VNarrow { .. }
        | Inst::VFixed { .. }
        | Inst::Fcvtl { .. } => vec![D(0), D(5)],
        _ => return None,
    })
}

/// The size of the lanes that an instruction of the vector group reads, or the narrower ones that it
/// writes, and which there are.
fn lanes_of(inst: &Inst) -> (Size, Lanes) {
    let full = |q| if q { Lanes::Full } else { Lanes::Low };
    match *inst {
        Inst::V3 { esz, lanes, .. }
        | Inst::VElem { esz, lanes, .. }
        | Inst::V2 { esz, lanes, .. }
        | Inst::VNarrow { esz, lanes, .. }
        | Inst::VFixed { esz, lanes, .. } => (esz, lanes),
        Inst::Fcvtl { esz, q, .. }
        | Inst::Fcadd { esz, q, .. }
        | Inst::Fcmla { esz, q, .. }
        | Inst::FcmlaElem { esz, q, .. } => (esz, full(q)),
        Inst::VAcross { esz, .. } => (esz, Lanes::Full),
        Inst::VPair { esz, .. } => (esz, Lanes::Low),
        _ => (Size::D, Lanes::Low),
    }
}

fn low(cpu: &Cpu, register: V, size: Size) -> u64 {
    cpu.v[usize::from(register.0)][0] & u64::MAX >> (64 - size.bits())
}

fn general(cpu: &Cpu, register: Reg) -> u64 {
    cpu.x
        .get(usize::from(register.0))
        .copied()
        .unwrap_or_default()
}

fn holds(cond: Cond, nzcv: u32) -> bool {
    let [n, z, c, v] = [31, 30, 29, 28].map(|bit| nzcv >> bit & 1 != 0);
    let holds = match cond as u32 / 2 {
        0 => z,
        1 => c,
        2 => n,
        3 => v,
        4 => c && !z,
        5 => n == v,
        6 => n == v && !z,
        _ => return true,
    };
    holds != (cond as u32 % 2 == 1)
}

/// Does an instruction, those that `soft` leaves out included. Gives the bits of FPSR that may be
/// otherwise, as docs/plan.md says.
fn step(cpu: &mut Cpu, word: u32) -> u32 {
    let inst = decode(word);
    let mut write = |vd: V, value| cpu.v[usize::from(vd.0)] = value;
    match inst {
        Inst::FmovToGp {
            size, top, rd, vn, ..
        } => {
            let value = match top {
                true => cpu.v[usize::from(vn.0)][1],
                false => low(cpu, vn, size),
            };
            if let Some(to) = cpu.x.get_mut(usize::from(rd.0)) {
                *to = value;
            }
        }
        Inst::FmovFromGp {
            top: true, vd, rn, ..
        } => {
            cpu.v[usize::from(vd.0)][1] = general(cpu, rn);
        }
        Inst::FmovFromGp { size, vd, rn, .. } => {
            let value = general(cpu, rn) & u64::MAX >> (64 - size.bits());
            cpu.v[usize::from(vd.0)] = [value, 0];
        }
        Inst::FmovImm { vd, bits, .. } => write(vd, [bits, 0]),
        Inst::Fcsel {
            size,
            vd,
            vn,
            vm,
            cond,
        } => {
            let nzcv = to_arm(FlagsAt::Saved, cpu.flags, 0);
            let from = if holds(cond, nzcv) { vn } else { vm };
            cpu.v[usize::from(vd.0)] = [low(cpu, from, size), 0];
        }
        _ => assert!(operate(cpu, 0, word), "{inst}"),
    }
    let flushed = if cpu.fpcr & FZ != 0 {
        INEXACT | INPUT_DENORMAL
    } else {
        0
    };
    let result = match inst {
        Inst::Fp2 {
            op: Fp2Op::Mul | Fp2Op::Nmul,
            size,
            vd,
            ..
        }
        | Inst::Fp3 { size, vd, .. }
        | Inst::Fcvt { to: size, vd, .. } => Some((vd, size)),
        _ => None,
    };
    let least = result.is_some_and(|(vd, size)| {
        let least = match size {
            Size::H => 1 << 10,
            Size::S => 1 << 23,
            _ => 1 << 52,
        };
        low(cpu, vd, size) & u64::MAX >> (65 - size.bits()) == least
    });
    let least = least || vector_fields(&inst).is_some() && has_least(cpu, word);
    flushed | if least { UNDERFLOW } else { 0 }
}

/// Whether a lane of the result is the smallest normal number.
fn has_least(cpu: &Cpu, word: u32) -> bool {
    let (size, _) = lanes_of(&decode(word));
    let digits = match size {
        Size::H => 10,
        Size::S => 23,
        _ => 52,
    };
    let value = cpu.v[word as usize & 31];
    (0..64 / size.bits()).any(|lane| {
        let of = |half: u64| half >> (lane * size.bits()) & u64::MAX >> (65 - size.bits());
        value.map(of).contains(&(1 << digits))
    })
}

/// A few words in a row, on few registers, so that one reads what another wrote.
struct Program {
    words: Vec<u32>,
    vectors: [u8; 4],
    generals: [u8; 3],
    /// The size to make numbers of.
    size: Size,
    /// Numbers in all lanes.
    packed: bool,
    /// Or integers.
    integers: bool,
    /// Or two numbers of 16 bits with the exponent of 32-bit ones in each lane.
    brain: bool,
    /// Numbers are rounded to that format.
    shortened: bool,
}

/// `most` words, or fewer.
fn program(random: &mut Random, forms: &[&Vec<u32>], most: u64) -> Program {
    let (mut packed, mut integers, mut brain, mut shortened) = (false, false, false, false);
    let vectors = [(); 4].map(|()| random.below(32) as u8);
    let generals = [random.below(31) as u8, random.below(31) as u8, 31];
    let mut size = Size::D;
    let words = (0..=random.below(most))
        .map(|_| {
            let form = forms[random.below(forms.len() as u64) as usize];
            let word = form[random.below(form.len() as u64) as usize];
            let inst = decode(word);
            size = match inst {
                Inst::Fp1 { size, .. }
                | Inst::Fp2 { size, .. }
                | Inst::Fp3 { size, .. }
                | Inst::Fcmp { size, .. }
                | Inst::Fccmp { size, .. }
                | Inst::FcmpZero { size, .. }
                | Inst::FpToInt { size, .. }
                | Inst::Fcvt { from: size, .. } => size,
                Inst::Bfcvt { .. } => Size::S,
                _ => size,
            };
            shortened |= matches!(
                inst,
                Inst::Bfcvt { .. }
                    | Inst::VNarrow {
                        op: VNarrowOp::Bfcvtn,
                        ..
                    }
            );
            if vector_fields(&inst).is_some() {
                packed = true;
                size = lanes_of(&inst).0;
                if let Inst::VNarrow { .. } = inst {
                    size = if size == Size::H { Size::S } else { Size::D };
                }
                brain = matches!(
                    inst,
                    Inst::V3 {
                        op: V3Op::Bfdot | V3Op::Bfmmla | V3Op::Bfmlalb | V3Op::Bfmlalt,
                        ..
                    } | Inst::VElem {
                        op: V3Op::Bfdot | V3Op::Bfmlalb | V3Op::Bfmlalt,
                        ..
                    }
                );
                integers = matches!(
                    inst,
                    Inst::VFixed { to_int: false, .. }
                        | Inst::V2 {
                            op: V2Op::Scvtf | V2Op::Ucvtf | V2Op::Urecpe | V2Op::Ursqrte,
                            ..
                        }
                );
            }
            let fields = fields(&inst).or(vector_fields(&inst)).unwrap_or_default();
            fields.into_iter().fold(word, |word, field| {
                let register = match field {
                    Field::General(_) => generals[random.below(3) as usize],
                    _ => vectors[random.below(4) as usize],
                };
                word | field.with(register.into())
            })
        })
        .collect();
    Program {
        words,
        vectors,
        generals,
        size,
        packed,
        integers,
        brain,
        shortened,
    }
}

/// Two numbers of 16 bits whose products are far enough apart that their sum mostly loses something.
fn brains(random: &mut Random) -> u64 {
    brain(random) << 16 | brain(random)
}

fn brain(random: &mut Random) -> u64 {
    let sign = random.below(2) << 15;
    let exponent = [127 - 9 + random.below(18), 127, 0][random.below(8).saturating_sub(5) as usize];
    sign | exponent << 7 | (random.below(1 << 7) * exponent.min(1))
}

/// A number of 32 bits that is one of 16, or half way between two of them, or beside that.
fn between_brains(random: &mut Random) -> u64 {
    let upper = if random.below(16) == 0 {
        // The largest, whose next is infinite.
        0x7f7f
    } else {
        brain(random)
    };
    upper << 16
        | [0, 0x7fff, 0x8000, 0x8000, 0x8001, random.below(1 << 16)][random.below(6) as usize]
}

/// A normal number of a common magnitude.
fn plain(random: &mut Random, size: Size) -> u64 {
    let (digits, bias) = match size {
        Size::H => (10, 15),
        Size::S => (23, 127),
        _ => (52, 1023),
    };
    let sign = random.below(2) << (size.bits() - 1);
    sign | (bias - 3 + random.below(8)) << digits | random.below(1 << digits)
}

/// Numbers for the first registers of the program, in each of the lanes that count.
fn values(random: &mut Random, program: &Program, ordinary: bool) -> [u64; 4] {
    let size = program.size;
    if program.integers && random.below(4) != 0 {
        return [(); 4].map(|()| integer(random, size.bits()));
    }
    if program.brain && (ordinary || random.below(2) == 0) {
        return [(); 4].map(|()| brains(random));
    }
    if program.shortened && random.below(4) != 0 {
        return [(); 4].map(|()| between_brains(random));
    }
    if ordinary {
        return [(); 4].map(|()| plain(random, size));
    }
    let n = float(random, size);
    let m = if random.below(2) == 0 {
        float(random, size)
    } else {
        let pair = [Pair::Sum, Pair::Product, Pair::Quotient][random.below(3) as usize];
        partner(random, size, pair, n)
    };
    [n, m, product(random, size, n, m), float(random, size)]
}

fn fpcr(random: &mut Random) -> u32 {
    let rounding = (random.below(8).saturating_sub(4) as u32) << 22;
    let modes = [FZ, DN, FZ16, AHP];
    let modes = modes.into_iter().filter(|_| random.below(5) == 0);
    rounding | modes.fold(0, |all, mode| all | mode)
}

fn start(random: &mut Random, program: &Program) -> State {
    let mut state = State {
        x: core::array::from_fn(|_| random.bits()),
        sp: random.bits(),
        pc: CODE_AT,
        nzcv: (random.below(16) as u32) << 28,
        v: core::array::from_fn(|_| u128::from(random.bits()) << 64 | u128::from(random.bits())),
        fpcr: fpcr(random),
        // QC, and what lets x86's own modes for denormal numbers be on.
        fpsr: [1 << 27, 1 << 7, 1 << 4, 1 << 3]
            .into_iter()
            .filter(|_| random.below(2) == 0)
            .fold(0, |all, bits| all | bits),
    };
    for register in program.generals {
        if let Some(x) = state.x.get_mut(usize::from(register)) {
            *x = integer(random, 64);
        }
    }
    let size = program.size;
    if program.packed {
        // Few special numbers, as one of them is enough to leave the lanes to the runtime.
        let special = random.below(4);
        for lane in (0..128 / size.bits()).rev() {
            let ordinary = random.below(4) >= special;
            let values = values(random, program, ordinary);
            for (register, value) in program.vectors.into_iter().zip(values) {
                let v = &mut state.v[usize::from(register)];
                *v = *v << size.bits() | u128::from(value);
                if lane == 0 && random.below(4) == 0 {
                    *v &= u128::from(u64::MAX);
                }
            }
        }
        return state;
    }
    let values = values(random, program, false);
    for (register, value) in program.vectors.into_iter().zip(values) {
        // What is beside the number is anything, or zero as behind another scalar instruction.
        let beside = !0 << size.bits();
        let v = &mut state.v[usize::from(register)];
        *v = *v & beside & if random.below(2) == 0 { !0 } else { 0 } | u128::from(value);
    }
    state
}

/// What `soft` makes of the program, and the bits of FPSR that may be otherwise.
fn expected(state: &State, words: &[u32]) -> (State, u32) {
    let mut cpu = Cpu::RESET;
    cpu.x = state.x;
    cpu.v = state.v.map(|v| [v as u64, (v >> 64) as u64]);
    cpu.flags = Flags::from_arm(state.nzcv);
    cpu.fpcr = state.fpcr;
    cpu.set_fpsr(state.fpsr);
    let loose = words
        .iter()
        .fold(0, |all, &word| all | step(&mut cpu, word));
    let after = State {
        x: cpu.x,
        pc: state.pc + 4 * words.len() as u64,
        nzcv: to_arm(FlagsAt::Saved, cpu.flags, 0),
        v: cpu.v.map(|[a, b]| u128::from(b) << 64 | u128::from(a)),
        fpsr: cpu.fpsr(),
        ..*state
    };
    (after, loose)
}

#[test]
fn programs_give_what_arm_arithmetic_gives() {
    let forms = forms();
    let all: Vec<&Vec<u32>> = forms.values().collect();
    assert!(all.len() > 50, "{:?}", forms.keys());
    run(&mut tester(Features::default()).unwrap(), &all, 30_000, 3);
}

#[test]
fn programs_on_vectors_give_what_arm_arithmetic_gives() {
    let (scalar, vector) = (forms(), vector_forms());
    assert!(vector.len() > 200, "{:?}", vector.keys());
    let all: Vec<&Vec<u32>> = scalar.values().chain(vector.values()).collect();
    run(&mut tester(Features::default()).unwrap(), &all, 60_000, 3);
}

/// What is known of an operand from the instructions before spares a look for a NaN.
#[test]
fn sums_of_products_in_a_row_take_the_nan_that_arm_takes() {
    let names = [
        "fmadd", "fmsub", "fnmadd", "fnmsub", "fmla", "fmls", "fmul", "fadd",
    ];
    let (scalar, vector) = (forms(), vector_forms());
    let of = |esz: Size| -> Vec<&Vec<u32>> {
        let kind = |name: &str| names.contains(&name.split(' ').next().unwrap_or_default());
        let vector = vector
            .iter()
            .filter(|(name, _)| kind(name) && name.split(' ').nth(1) == Some(&format!("{esz:?}")));
        let scalar = scalar
            .iter()
            .filter(|(name, _)| esz == Size::D && kind(name));
        scalar.chain(vector).map(|(_, words)| words).collect()
    };
    for features in [Features::default(), run_user::features()] {
        let mut tester = tester(features).unwrap();
        for esz in [Size::S, Size::D] {
            let all = of(esz);
            assert!(all.len() > 10, "{}", all.len());
            run(&mut tester, &all, 6_000, 7);
        }
    }
}

/// A comparison that only a choice reads is done together with it.
#[test]
fn a_choice_behind_a_comparison_takes_the_number_that_arm_takes() {
    let forms = forms();
    for features in [Features::default(), run_user::features()] {
        let mut tester = tester(features).unwrap();
        for size in [Size::S, Size::D] {
            let of = |inst: &Inst| match *inst {
                Inst::Fcmp { size, .. }
                | Inst::FcmpZero { size, .. }
                | Inst::Fcsel { size, .. } => Some(size),
                _ => None,
            };
            let words = |words: &Vec<u32>| -> Vec<u32> {
                let same = |&word: &u32| of(&decode(word)) == Some(size);
                words.iter().copied().filter(same).collect()
            };
            let kinds = forms.values().map(words).filter(|words| !words.is_empty());
            let kinds: Vec<Vec<u32>> = kinds.collect();
            let all: Vec<&Vec<u32>> = kinds.iter().collect();
            assert!(all.len() > 2, "{}", all.len());
            run(&mut tester, &all, 10_000, 7);
        }
    }
}

#[test]
fn sums_of_products_of_short_numbers_are_rounded_as_on_arm() {
    let forms = vector_forms();
    let brain = |name: &&String| ["bfdot", "bfm"].iter().any(|start| name.starts_with(start));
    let all: Vec<&Vec<u32>> = forms
        .keys()
        .filter(brain)
        .map(|name| &forms[name])
        .collect();
    assert_eq!(all.len(), 5);
    run(&mut tester(Features::default()).unwrap(), &all, 10_000, 3);
    if is_x86_feature_detected!("avx512vl") {
        run(&mut tester(Features::AVX512).unwrap(), &all, 10_000, 3);
    }
}

#[test]
fn numbers_are_shortened_to_16_bits_as_on_arm() {
    let (scalar, vectors) = (forms(), vector_forms());
    let named = |forms: &BTreeMap<String, Vec<u32>>| {
        let short = forms.iter().filter(|(name, _)| name.starts_with("bfcvt"));
        short.map(|(_, words)| words.clone()).collect::<Vec<_>>()
    };
    let [one, more] = [named(&scalar), named(&vectors)];
    assert_eq!((one.len(), more.len()), (1, 2));
    for forms in [&one, &more] {
        let forms: Vec<&Vec<u32>> = forms.iter().collect();
        run(&mut tester(Features::default()).unwrap(), &forms, 10_000, 3);
        if is_x86_feature_detected!("avx512vl") {
            run(&mut tester(Features::AVX512).unwrap(), &forms, 10_000, 3);
        }
    }
}

/// As the program that starts the translator finds them.
#[test]
fn programs_on_vectors_with_this_cpus_features_give_the_same() {
    let vector = vector_forms();
    let all: Vec<&Vec<u32>> = vector.values().collect();
    // Of the CPUs with the first, all have the rest of the set.
    let wide = is_x86_feature_detected!("avx512vbmi2") && is_x86_feature_detected!("avx512vl");
    let features = if wide {
        Features::AVX512
    } else {
        Features::default()
    };
    run(&mut tester(features).unwrap(), &all, 30_000, 3);
}

/// FPSR has told of all that denormal numbers can cause, so x86's own modes for them are on. Then nothing traps for a result on the way
/// to an instruction's that is one.
#[test]
fn programs_that_flush_denormal_numbers_give_the_same_once_fpsr_has_told_of_them() {
    let (scalar, vector) = (forms(), vector_forms());
    let all: Vec<&Vec<u32>> = scalar.values().chain(vector.values()).collect();
    let of_results = UNDERFLOW | INEXACT;
    for told in [
        INPUT_DENORMAL | INEXACT,
        of_results,
        INPUT_DENORMAL | of_results,
    ] {
        run_with(
            &mut tester(Features::default()).unwrap(),
            &all,
            60_000 * more(),
            1,
            [FZ, told],
        );
    }
}

/// x86 tells nothing of a denormal operand beside a NaN, nor of a half that it rounds up to the least normal one. Where another lane has
/// something that traps, the runtime tells of these too. It must not be missing once a mode of x86's has taken that trap away.
#[test]
fn a_lane_that_x86_says_nothing_of_is_told_of_whatever_the_others_have() {
    const NAN: [u64; 2] = [0x7fc0_0001, 0x7ff8_0000_0000_0001];
    const DENORMAL: [u64; 2] = [0x1234, 0x1234];
    // One and a half of the least normal number, which less one of them is denormal, as is a quarter of it.
    const SMALL: [u64; 2] = [0x00c0_0000, 0x0018_0000_0000_0000];
    const OTHERS: [[u64; 2]; 3] = [
        [0x0080_0000, 0x0010_0000_0000_0000],
        [0x8080_0000, 0x8010_0000_0000_0000],
        [0x4080_0000, 0x4010_0000_0000_0000],
    ];
    // Of v2, from v0 and v1. By size and Q: FADD, FSUB, FABD, FDIV, FADDP and FCADD both ways.
    let sums = [
        0x0e21_d402,
        0x0ea1_d402,
        0x2ea1_d402,
        0x2e21_fc02,
        0x2e21_d402,
    ];
    let turned = [0x2e81_e402, 0x2e81_f402];
    let both = |word: u32| [(word, 0), (word | 1 << 30, 0), (word | 1 << 30, 1)];
    let of_size = |(word, size)| (word | (size as u32) << 22, size);
    let words = sums
        .iter()
        .chain(&turned)
        .flat_map(|&word| both(word))
        .map(of_size);
    let lanes = |of: &[u64], size: usize| {
        let bits = 32 << size;
        (0..128 / bits).fold(0, |all, n| all | u128::from(of[n % of.len()]) << (n * bits))
    };
    let mut cases = Vec::new();
    for (word, size) in words {
        for other in OTHERS {
            let (n, m) = ([DENORMAL[size], SMALL[size]], [NAN[size], other[size]]);
            for turn in 0..4 {
                let [mut n, mut m] = [n, m];
                if turn & 1 != 0 {
                    n.reverse();
                }
                if turn & 2 != 0 {
                    m.reverse();
                }
                cases.push((word, [lanes(&n, size), lanes(&m, size)]));
                cases.push((word, [lanes(&m, size), lanes(&n, size)]));
            }
        }
    }
    // FCVTN and FCVTN2, of a number just below the least normal half, beside one that traps.
    for word in [0x0e21_6802, 0x4e21_6802] {
        for beside in [DENORMAL[0], 0x3f80_0000, 0x3380_0000] {
            cases.push((word, [lanes(&[0x387f_ffff, beside], 0), 0]));
        }
    }
    for features in [Features::default(), run_user::features()] {
        let mut tester = tester(features).unwrap();
        let mut window = Box::new([0; WINDOW_BYTES]);
        let told = [
            0,
            INPUT_DENORMAL | INEXACT,
            UNDERFLOW | INEXACT,
            INPUT_DENORMAL | UNDERFLOW | INEXACT,
        ];
        let modes = [0, DN].map(|nan| told.map(|told| (nan, told)));
        for &(word, [n, m]) in &cases {
            for &(nan, told) in modes.as_flattened() {
                let mut before = State {
                    x: [0; 31],
                    sp: 0,
                    pc: CODE_AT,
                    nzcv: 0,
                    v: [0; 32],
                    fpcr: FZ | nan,
                    fpsr: told,
                };
                before.v[..2].copy_from_slice(&[n, m]);
                let (mut after, _) = expected(&before, &[word]);
                let mut now = before;
                let mut memory = Window {
                    at: WINDOW_AT,
                    bytes: &mut window,
                };
                let outcome = tester.run(&[word], &mut now, &mut memory);
                // Of a flushed result x86 has noted that before it trapped.
                after.fpsr |= now.fpsr & INEXACT;
                let what = decode(word);
                assert_eq!(
                    (outcome, now),
                    (Outcome::Done, after),
                    "{what} of {n:#x} and {m:#x}, {told:#x}"
                );
            }
        }
    }
}

/// Some at once are seen to by other code than one alone, so every lane has another one.
#[test]
fn conversions_to_integers_end_where_those_of_arm_do() {
    let (scalar, vector) = (forms(), vector_forms());
    let all = scalar.iter().chain(&vector);
    let words = all
        .filter(|(name, _)| {
            ["fcvt", "fjcvt", "frint32", "frint64"]
                .iter()
                .any(|of| name.starts_with(of))
        })
        .flat_map(|(_, words)| words)
        .filter(|&&word| match decode(word) {
            Inst::FpToInt { .. } | Inst::Fjcvtzs { .. } | Inst::Fp1 { .. } => true,
            Inst::VFixed { to_int, .. } => to_int,
            Inst::V2 { .. } => true,
            _ => false,
        });
    let mut tester = tester(Features::default()).unwrap();
    let mut random = Random(7);
    let mut window = Box::new([0; WINDOW_BYTES]);
    let mut wrong = String::new();
    for &word in words {
        let inst = decode(word);
        let (size, fbits) = match inst {
            Inst::FpToInt { size, fbits, .. } => (size, fbits),
            Inst::VFixed { esz, fbits, .. } => (esz, fbits),
            Inst::Fjcvtzs { .. } => (Size::D, 0),
            Inst::Fp1 { size, .. } => (size, 0),
            _ => (lanes_of(&inst).0, 0),
        };
        // Vd or Rd is 2, and the source V1.
        let word = word | 1 << 5 | 2;
        let program = Program {
            words: vec![word],
            vectors: [1, 2, 1, 2],
            generals: [2, 2, 31],
            size,
            packed: true,
            integers: false,
            brain: false,
            shortened: false,
        };
        let numbers = borders(size, fbits.into());
        for turn in 0..numbers.len() {
            let mut before = start(&mut random, &program);
            before.fpcr = 0;
            before.v[1] = (0..128 / size.bits()).fold(0, |all, lane| {
                let number = match lane {
                    // Mostly beside an ordinary one.
                    0 => power_of_two(size, 3),
                    _ => numbers[(turn + lane as usize * 5) % numbers.len()],
                };
                all << size.bits() | u128::from(number)
            });
            let (after, loose) = expected(&before, &program.words);
            let mut now = before;
            let mut memory = Window {
                at: WINDOW_AT,
                bytes: &mut window,
            };
            let outcome = tester.run(&program.words, &mut now, &mut memory);
            now.fpsr = now.fpsr & !loose | after.fpsr & loose;
            if outcome != Outcome::Done || now != after {
                wrong += &format!("{outcome:?}\n{}", describe(&program, &before, &after, &now));
                break;
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
}

fn power_of_two(size: Size, exponent: i32) -> u64 {
    match size {
        Size::H => ((15 + exponent) as u64) << 10,
        Size::S => ((127 + exponent) as u64) << 23,
        _ => ((1023 + exponent) as u64) << 52,
    }
}

/// The ends of the integers that have `fbits` bits behind the point, with their neighbours, what rounds to them, and
/// what is no number.
fn borders(size: Size, fbits: i32) -> Vec<u64> {
    let bias = match size {
        Size::H => 15,
        Size::S => 127,
        _ => 1023,
    };
    let mut numbers = vec![0, 1];
    for whole in [0, 15, 16, 31, 32, 63, 64, 84] {
        let exponent = whole - fbits;
        if exponent.abs() >= bias {
            continue;
        }
        let end = power_of_two(size, exponent);
        numbers.extend([end - 1, end, end + 1]);
        if size == Size::D && whole <= 32 {
            // A half and one before and behind it.
            let half = 1 << (51 - whole);
            numbers.extend([
                end - half,
                end - half / 2,
                end + half,
                end + half + 1,
                end + 2 * half,
            ]);
        }
    }
    let infinite = power_of_two(size, bias + 1);
    let quiet = infinite | infinite >> 1 & !infinite;
    numbers.extend([infinite - 1, infinite, infinite + 1, quiet, quiet + 1]);
    let sign = 1 << (size.bits() - 1);
    numbers.iter().flat_map(|&n| [n, n | sign]).collect()
}

/// x86's estimates, which this starts from, differ between CPUs. ARM's depend on the sign, the exponent and
/// the first 8 digits: these are all of them, with anything behind.
#[test]
fn estimates_are_those_of_arm_for_all_digits() {
    let mut tester = tester(Features::default()).unwrap();
    let mut random = Random(5);
    let mut window = Box::new([0; WINDOW_BYTES]);
    // FRECPE V0.4S, V1.4S; FRSQRTE V2.4S, V1.4S; FRECPE S3, S1; FRSQRTE V4.2S, V1.2S
    let words = [0x4ea1_d820, 0x6ea1_d822, 0x5ea1_d823, 0x2ea1_d824];
    let program = Program {
        words: words.to_vec(),
        vectors: [1; 4],
        generals: [31; 3],
        size: Size::S,
        packed: true,
        integers: false,
        brain: false,
        shortened: false,
    };
    for first in (0..1u32 << 17).step_by(4) {
        let mut before = start(&mut random, &program);
        before.fpcr = 0;
        // Few are special in one vector, and most are in none.
        before.v[1] = (0..4).fold(0, |all, n| {
            let number = u64::from(first + n) << 15 | random.below(1 << 15);
            all << 32 | u128::from(number)
        });
        let (after, _) = expected(&before, &words);
        let mut now = before;
        let mut memory = Window {
            at: WINDOW_AT,
            bytes: &mut window,
        };
        assert_eq!(tester.run(&words, &mut now, &mut memory), Outcome::Done);
        assert_eq!(now, after, "{:x}", before.v[1]);
    }
}

/// For a host with these features: with AVX-512, 32 vector registers instead of 16.
fn tester(features: Features) -> Result<Tester<Translator>, Error> {
    let plan = Plan::new(features);
    Tester::new(Translator::new(plan.clone()), plan)
}

/// How many times as many programs as usual, by the environment, after a change to what this is about.
fn more() -> usize {
    let more = std::env::var("PROGRAMS_TIMES").ok();
    more.and_then(|more| more.parse().ok()).unwrap_or(1)
}

/// Runs random programs of the `forms`.
fn run(tester: &mut Tester<Translator>, all: &[&Vec<u32>], programs: usize, most: u64) {
    run_with(tester, all, programs, most, [0; 2]);
}

/// The same with these bits of FPCR and FPSR set in each.
fn run_with(
    tester: &mut Tester<Translator>,
    all: &[&Vec<u32>],
    programs: usize,
    most: u64,
    set: [u32; 2],
) {
    let mut random = Random(1);
    let mut window = Box::new([0; WINDOW_BYTES]);
    let mut failed = BTreeMap::new();
    for _ in 0..programs {
        let program = program(&mut random, all, most);
        for _ in 0..6 {
            let mut before = start(&mut random, &program);
            before.fpcr |= set[0];
            before.fpsr |= set[1];
            let (after, loose) = expected(&before, &program.words);
            let mut now = before;
            let mut memory = Window {
                at: WINDOW_AT,
                bytes: &mut window,
            };
            let outcome = tester.run(&program.words, &mut now, &mut memory);
            now.fpsr = now.fpsr & !loose | after.fpsr & loose;
            if outcome != Outcome::Done || now != after {
                let last = program.words.last().map_or(0, |word| word & 0xffff_fc00);
                let wrong = failed.entry(last).or_insert((0, String::new()));
                wrong.0 += 1;
                if wrong.1.is_empty() {
                    wrong.1 = format!("{outcome:?}\n{}", describe(&program, &before, &after, &now));
                }
            }
        }
    }
    for (cases, first) in failed.values().take(12) {
        println!("{cases} wrong, the first:\n{first}");
    }
    assert!(failed.is_empty(), "{} kinds are wrong", failed.len());
}

/// What went in and came out, of the registers that matter.
fn describe(program: &Program, before: &State, expected: &State, came: &State) -> String {
    let mut text = String::new();
    for &word in &program.words {
        text += &format!("  {word:08x} {}\n", decode(word));
    }
    let short = |state: &State| {
        let vectors = program.vectors.map(|v| state.v[usize::from(v)]);
        let generals = [0, 1].map(|n| state.x[usize::from(program.generals[n])]);
        let State {
            nzcv, fpcr, fpsr, ..
        } = state;
        format!("v {vectors:x?} x {generals:x?} nzcv {nzcv:x} fpcr {fpcr:x} fpsr {fpsr:x}")
    };
    for (name, state) in [("before", before), ("expected", expected), ("came", came)] {
        text += &format!("  {name} {}\n", short(state));
    }
    text
}

/// The plan with 32 vector registers knows fewer instructions, and the assembler says so.
#[test]
fn every_form_has_code_for_every_register_and_mode() {
    let mut forms = forms();
    forms.extend(vector_forms());
    for features in [Features::default(), Features::AVX512] {
        let plan = Plan::new(features);
        for word in forms.values().flatten() {
            let inst = decode(*word);
            let fields = fields(&inst).or(vector_fields(&inst)).unwrap_or_default();
            // V8 to V15 are the last to get a register: 31 is in one, and 15 in memory without AVX-512.
            for register in [0, 15, 31] {
                let word = fields
                    .iter()
                    .fold(*word, |word, field| word | field.with(register));
                for ctx in [Ctx(0), Ctx::FP_FLUSH, Ctx::FP_ONE_NAN, Ctx::FP_HALF] {
                    let unit = alone(word, ctx, &plan);
                    let undefined = |reloc: &unit::Reloc| {
                        matches!(
                            reloc,
                            unit::Reloc::Stub {
                                id: unit::Stub::Undefined,
                                ..
                            }
                        )
                    };
                    assert!(!unit.relocs.iter().any(undefined), "{}", decode(word));
                }
            }
        }
    }
}

/// Counts what is left to the runtime.
struct Counting(Translator, u32);

impl Translate for Counting {
    fn translate(
        &mut self,
        words: &[u32],
        entry: u32,
        ctx: Ctx,
        hints: &Hints<'_>,
        peek: &mut dyn Peek,
        out: &mut Unit,
    ) -> bool {
        self.0.translate(words, entry, ctx, hints, peek, out)
    }

    fn learns(&self, word: u32) -> bool {
        self.0.learns(word)
    }

    fn operate(&mut self, number: u16, cpu: &mut Cpu, word: u32) {
        self.1 += 1;
        self.0.operate(number, cpu, word);
    }

    fn access(
        &mut self,
        number: u16,
        vcpu: &mut Vcpu,
        word: u32,
        host: &mut dyn Host,
    ) -> Result<(), Undone> {
        self.0.access(number, vcpu, word, host)
    }

    fn reach(&mut self, vcpu: &Vcpu, word: u32) -> Option<Reach> {
        self.0.reach(vcpu, word)
    }
}

/// As it is where a colour is divided by an opacity of zero, in every image with a border that is seen through: once it has met that
/// often, a step gives the right answer by itself for each pair of them and of a number.
#[test]
fn steps_to_a_quotient_and_a_root_learn_of_zero_and_infinity() {
    let forms = vector_forms();
    let steps = forms.iter().filter(|(name, _)| {
        let is_step = name.starts_with("frecps") || name.starts_with("frsqrts");
        is_step && !name.contains(" H ")
    });
    let words: Vec<u32> = steps.flat_map(|(_, words)| words.clone()).collect();
    assert!(words.len() >= 10, "{words:x?}");
    let mut window = Box::new([0; WINDOW_BYTES]);
    for features in [Features::default(), Features::AVX512] {
        let plan = Plan::new(features);
        if plan.features.has(Features::AVX512) && !is_x86_feature_detected!("avx512vl") {
            continue;
        }
        for (&word, registers) in words.iter().flat_map(|word| {
            [[0, 1, 2], [1, 1, 2], [2, 1, 2], [30, 17, 31]].map(|registers| (word, registers))
        }) {
            let translator = Counting(Translator::new(plan.clone()), 0);
            let mut tester = Tester::new(translator, plan.clone()).unwrap();
            let [d, n, m] = registers;
            let step = word | m << 16 | n << 5 | d;
            // mov vn, v20 and mov vm, v21 before it, subs x1, x1, #1 and b.ne to the first behind it.
            let copy = |from: u32, to: u32| 0x4ea0_1c00 | from << 16 | from << 5 | to;
            let words = [copy(20, n), copy(21, m), step, 0xf100_0421, 0x54ff_ff81];
            let size = lanes_of(&decode(word)).0;
            let infinity = if size == Size::S {
                0x7f80_0000
            } else {
                0x7ff0 << 48
            };
            let mut run = |rounds: u64, pair: &dyn Fn(usize) -> [u64; 2]| {
                let mut before = State {
                    x: [0; 31],
                    sp: 0,
                    pc: CODE_AT,
                    nzcv: 0,
                    v: [0; 32],
                    fpcr: 0,
                    fpsr: 0,
                };
                before.x[1] = rounds;
                for lane in 0..128 / size.bits() as usize {
                    for (register, number) in [20, 21].into_iter().zip(pair(lane)) {
                        let v = &mut before.v[register];
                        *v = *v << size.bits() | u128::from(number);
                    }
                }
                let mut moved = before;
                moved.v[n as usize] = before.v[20];
                moved.v[m as usize] = before.v[21];
                let (after, _) = expected(&moved, &[step]);
                let mut now = before;
                let mut memory = Window {
                    at: WINDOW_AT,
                    bytes: &mut window,
                };
                let outcome = tester.run(&words, &mut now, &mut memory);
                let what = decode(step);
                assert_eq!(
                    (outcome, now.v, now.fpsr),
                    (Outcome::Done, after.v, after.fpsr),
                    "{what}: {before:x?}"
                );
                assert_eq!(tester.translator().1, 100, "{what}: {before:x?}");
            };
            run(1000, &|_| [0, infinity]);
            let one = |positive: u64| [positive, positive | 1 << (size.bits() - 1)];
            let numbers = [0, infinity, power_of_two(size, 1)].map(one).concat();
            for turn in 0..numbers.len() * numbers.len() {
                // Another pair in each lane.
                run(1, &|lane| {
                    let turn = turn + lane * 7;
                    [turn, turn / numbers.len()].map(|at| numbers[at % numbers.len()])
                });
            }
        }
    }
}

/// Of a loop that divides zero by zero only the first rounds need help.
#[test]
fn a_quotient_of_zeros_does_without_help_once_there_were_many() {
    // fdiv of D or S 0 = 1 / 2, subs x1, x1, #1, b.ne to the first.
    let quotients = [
        (0x1e62_1820, 1 << 63, 0x7ff8_0000_0000_0000),
        (0x1e22_1820, 1 << 31, 0x7fc0_0000),
    ];
    for (word, minus_zero, nan) in quotients {
        // Over zeros of both signs, and over a number.
        for (n, m, asks, quotient) in [
            (0, 0, 100, nan),
            (0, minus_zero, 100, nan),
            (0, power_of_two(Size::D, 1) | 0x4000_0000, 0, 0),
        ] {
            let plan = Plan::new(Features::default());
            let translator = Counting(Translator::new(plan.clone()), 0);
            let mut tester = Tester::new(translator, plan).unwrap();
            let mut now = State {
                x: [0; 31],
                sp: 0,
                pc: CODE_AT,
                nzcv: 0,
                v: [0; 32],
                fpcr: 0,
                fpsr: 0,
            };
            now.x[1] = 1000;
            (now.v[0], now.v[1], now.v[2]) = (!0, n, u128::from(m));
            let mut window = Box::new([0; WINDOW_BYTES]);
            let mut memory = Window {
                at: WINDOW_AT,
                bytes: &mut window,
            };
            let words = [word, 0xf100_0421, 0x54ff_ffc1];
            assert_eq!(tester.run(&words, &mut now, &mut memory), Outcome::Done);
            assert_eq!((now.v[0], now.x[1]), (quotient, 0), "{n:x} / {m:x}");
            assert_eq!(now.fpsr & 1, u32::from(asks != 0));
            assert_eq!(tester.translator().1, asks, "{n:x} / {m:x}");
        }
    }
}

/// FMLA and FMLS of halves, and FMLAL and its kind, which add to singles.
fn halves_multiplied_and_added() -> Vec<u32> {
    let forms = vector_forms();
    let of = |(name, words): (&String, &Vec<u32>)| {
        let starts = ["fmla H", "fmls H", "fmlal", "fmlsl"];
        let named = starts.iter().any(|start| name.starts_with(start));
        named.then(|| words.clone())
    };
    forms.iter().filter_map(of).flatten().collect()
}

/// They did where a sum lies halfway between two halves, or below the least normal one, and by mistake where it is of a zero of
/// each sign: a loop over zeros with negative weights left its unit half a microsecond for each.
#[test]
fn sums_of_products_of_halves_never_ask_the_runtime() {
    for word in halves_multiplied_and_added() {
        for features in [Features::default(), Features::AVX512] {
            let unit = alone(word, Ctx(0), &Plan::new(features));
            assert!(unit.relocs.is_empty(), "{}", decode(word));
        }
    }
}

/// Nor does a single tell it from that number: the least normal half less the least product of two halves. The exact model's cases
/// come by it once in millions.
#[test]
fn a_sum_that_a_single_rounds_up_to_the_least_normal_half_is_an_underflow() {
    const LANES: u128 = 0x0001_0001_0001_0001_0001_0001_0001_0001;
    // FMLA V0.8H, V1.8H, V2.8H.
    let word = 0x4e42_0c20;
    for features in [Features::default(), run_user::features()] {
        let mut tester = tester(features).unwrap();
        let mut window = Box::new([0; WINDOW_BYTES]);
        for (sign, rounding) in [0, 0x8000]
            .into_iter()
            .flat_map(|sign| (0..4).map(move |rounding| (sign, rounding)))
        {
            let mut before = State {
                x: [0; 31],
                sp: 0,
                pc: CODE_AT,
                nzcv: 0,
                v: [0; 32],
                fpcr: rounding << 22,
                fpsr: 0,
            };
            before.v[..3].copy_from_slice(&[
                LANES * (0x0400 | sign),
                LANES * (0x8001 ^ sign),
                LANES,
            ]);
            let (after, _) = expected(&before, &[word]);
            assert_eq!(after.fpsr, UNDERFLOW | INEXACT);
            let mut now = before;
            let mut memory = Window {
                at: WINDOW_AT,
                bytes: &mut window,
            };
            let outcome = tester.run(&[word], &mut now, &mut memory);
            assert_eq!((outcome, now), (Outcome::Done, after));
        }
    }
}

/// The code of one instruction.
fn alone(word: u32, ctx: Ctx, plan: &Plan) -> Unit {
    let mut unit = Unit::default();
    let request = Request {
        words: &[word],
        entry: 0,
        ctx,
        tagged: &[],
        ends: &unit::Words::NONE,
        splits: &unit::Words::NONE,
        ways: None,
        plan,
        limit: 1,
    };
    crate::translate(&request, &mut NoPeek, &mut unit);
    unit
}

/// A number that is not special costs a call of the runtime nowhere in FPCR's default state.
#[test]
fn moves_and_signs_never_ask_the_runtime() {
    let plan = Plan::new(Features::default());
    for word in forms().into_values().flatten() {
        let inst = decode(word);
        let plain = matches!(
            inst,
            Inst::FmovToGp { .. }
                | Inst::FmovFromGp { .. }
                | Inst::FmovImm { .. }
                | Inst::Fcsel { .. }
                | Inst::Fp1 {
                    op: Fp1Op::Mov | Fp1Op::Abs | Fp1Op::Neg,
                    ..
                }
        );
        if plain {
            let unit = alone(
                word,
                Ctx::FP_FLUSH.with(Ctx::FP_ONE_NAN).with(Ctx::FP_HALF),
                &plan,
            );
            assert!(unit.relocs.is_empty(), "{inst}");
        }
    }
}

/// JavaScript engines ask with FRINT32Z whether a number is an integer of 32 bits, so what is none is common.
#[test]
fn a_number_out_of_reach_is_rounded_without_help() {
    let words = forms().into_values().flatten().filter(|&word| {
        use Fp1Op::{Rint32X, Rint32Z, Rint64X, Rint64Z};
        matches!(
            decode(word),
            Inst::Fp1 {
                op: Rint32X | Rint32Z | Rint64X | Rint64Z,
                ..
            }
        )
    });
    let words: Vec<u32> = words.collect();
    assert_eq!(words.len(), 8, "{words:x?}");
    let mut window = Box::new([0; WINDOW_BYTES]);
    for word in words {
        let Inst::Fp1 { size, .. } = decode(word) else {
            continue;
        };
        let infinity = power_of_two(size, if size == Size::S { 128 } else { 1024 });
        let numbers = [
            power_of_two(size, 3) + 1,
            power_of_two(size, 63),
            power_of_two(size, 80),
            infinity,
            infinity | infinity >> 1,
        ];
        for number in numbers.map(|n| [n, n | 1 << (size.bits() - 1)]).concat() {
            // The smallest integer of 64 bits is told from its neighbours by the runtime.
            if number == power_of_two(size, 63) | 1 << (size.bits() - 1) {
                continue;
            }
            // Of v2 from v1, and subs x1, x1, #1 and b.ne to it.
            let words = [word | 1 << 5 | 2, 0xf100_0421, 0x54ff_ffc1];
            let plan = Plan::new(Features::default());
            let translator = Counting(Translator::new(plan.clone()), 0);
            let mut tester = Tester::new(translator, plan).unwrap();
            let mut before = State {
                x: [0; 31],
                sp: 0,
                pc: CODE_AT,
                nzcv: 0,
                v: [0; 32],
                fpcr: 0,
                fpsr: 0,
            };
            (before.x[1], before.v[1]) = (1000, number.into());
            let (after, _) = expected(&before, &words[..1]);
            let mut now = before;
            let mut memory = Window {
                at: WINDOW_AT,
                bytes: &mut window,
            };
            let outcome = tester.run(&words, &mut now, &mut memory);
            let what = decode(word);
            assert_eq!(
                (outcome, now.x[1], now.v, now.fpsr),
                (Outcome::Done, 0, after.v, after.fpsr),
                "{what} of {number:x}"
            );
            assert_eq!(tester.translator().1, 0, "{what} of {number:x}");
        }
    }
}

/// Skia has FCVTNU for each colour that it stores, and a decoder of images FCVTZS with bits behind the point. Of numbers that an integer
/// is near enough to no conversion of S asks the runtime, nor one of D to integers with a sign. Numbers with one are 0 without.
#[test]
fn lanes_become_integers_without_help() {
    let forms = vector_forms();
    let words = forms.values().flatten().filter(|&&word| {
        use V2Op::{
            Fcvtas, Fcvtau, Fcvtms, Fcvtmu, Fcvtns, Fcvtnu, Fcvtps, Fcvtpu, Fcvtzs, Fcvtzu,
        };
        match decode(word) {
            Inst::VFixed {
                to_int,
                signed,
                esz,
                ..
            } => to_int && (esz == Size::S || signed && esz == Size::D),
            Inst::V2 { op, esz, .. } => {
                let signed = matches!(op, Fcvtas | Fcvtms | Fcvtns | Fcvtps | Fcvtzs);
                let unsigned = matches!(op, Fcvtau | Fcvtmu | Fcvtnu | Fcvtpu | Fcvtzu);
                esz == Size::S && (signed || unsigned) || esz == Size::D && signed
            }
            _ => false,
        }
    });
    let mut window = Box::new([0; WINDOW_BYTES]);
    let mut words: Vec<u32> = words.copied().collect();
    // By each kind of registers.
    words.extend(words.clone().iter().map(|word| word | 17 << 5 | 31));
    assert!(words.len() > 100, "{}", words.len());
    for word in words {
        // Little enough for 32 bits behind the point.
        for lanes in [
            [0x3e80_0000_u32, 0x3e80_0001, 0, 0x3e7f_ffff],
            [0xbe80_0000, 0x3e80_0001, 0x8000_0000, 0xbe7f_ffff],
        ] {
            let plan = Plan::new(Features::default());
            let translator = Counting(Translator::new(plan.clone()), 0);
            let mut tester = Tester::new(translator, plan).unwrap();
            let mut before = State {
                x: [0; 31],
                sp: 0,
                pc: CODE_AT,
                nzcv: 0,
                v: [0; 32],
                fpcr: 0,
                fpsr: 0,
            };
            let word = if word >> 5 & 31 == 0 {
                word | 1 << 5
            } else {
                word
            };
            before.v[(word >> 5 & 31) as usize] = lanes
                .iter()
                .rev()
                .fold(0, |all, &lane| all << 32 | u128::from(lane));
            let (after, _) = expected(&before, &[word]);
            let mut now = before;
            let mut memory = Window {
                at: WINDOW_AT,
                bytes: &mut window,
            };
            let outcome = tester.run(&[word], &mut now, &mut memory);
            let what = decode(word);
            assert_eq!(
                (outcome, now),
                (Outcome::Done, after),
                "{what} of {lanes:x?}"
            );
            assert_eq!(tester.translator().1, 0, "{what} of {lanes:x?}");
        }
    }
}

/// As compilers count the ones of a general register. With another register anywhere it is no such count.
#[test]
fn a_count_of_ones_is_that_of_all_its_steps() {
    // fmov d or s, x or w; cnt v.8b; addv or uaddlv; fmov w or x, s or d.
    let into = [0x9e67_0000_u32, 0x1e27_0000];
    let sums = [0x0e31_b800, 0x2e30_3800];
    let back = [0x1e26_0000, 0x9e66_0000];
    let mut window = Box::new([0; WINDOW_BYTES]);
    for features in [Features::default(), run_user::features()] {
        let mut tester = tester(features).unwrap();
        for kinds in 0..8 {
            let [into, sum, back] = [into[kinds & 1], sums[kinds >> 1 & 1], back[kinds >> 2]];
            for ([v, c, a, b], [from, to]) in [
                ([0, 0, 0, 0], [3, 3]),
                ([1, 1, 1, 1], [3, 4]),
                ([30, 30, 30, 30], [29, 28]),
                ([2, 2, 2, 2], [31, 5]),
                ([2, 2, 2, 2], [5, 31]),
                ([1, 2, 2, 2], [3, 4]),
                ([1, 1, 2, 2], [3, 4]),
                ([1, 1, 1, 2], [3, 4]),
            ] {
                let words = [
                    into | from << 5 | v,
                    0x0e20_5800 | v << 5 | c,
                    sum | c << 5 | a,
                    back | b << 5 | to,
                ];
                for number in [0, 1, !0, 1 << 63, 0x8000_0001, 0x1234_5678_9abc_def0] {
                    let mut before = State {
                        x: [number; 31],
                        sp: 0,
                        pc: CODE_AT,
                        nzcv: 0x6000_0000,
                        v: [!0; 32],
                        fpcr: 0,
                        fpsr: 0,
                    };
                    before.v[2] = 0x0102_0304_0506_0708;
                    let mut after = State {
                        pc: CODE_AT + 16,
                        ..before
                    };
                    let of_64 = kinds & 1 == 0;
                    let given = if from == 31 { 0 } else { number };
                    after.v[v as usize] = if of_64 { given } else { given & 0xffff_ffff }.into();
                    let bytes = after.v[v as usize].to_le_bytes();
                    let counts = bytes.map(|byte| byte.count_ones() as u8);
                    after.v[c as usize] = u128::from_le_bytes(counts) & u128::from(u64::MAX);
                    let bytes = after.v[c as usize].to_le_bytes();
                    let sum = bytes[..8].iter().map(|&byte| u64::from(byte)).sum::<u64>();
                    // Each has counted ones: ADDV loses nothing in its 8 bits.
                    after.v[a as usize] = if kinds >> 1 & 1 == 0 { sum & 0xff } else { sum }.into();
                    if let Some(x) = after.x.get_mut(to as usize) {
                        let all = after.v[b as usize] as u64;
                        *x = if kinds >> 2 == 0 {
                            all & 0xffff_ffff
                        } else {
                            all
                        };
                    }
                    let mut now = before;
                    let mut memory = Window {
                        at: WINDOW_AT,
                        bytes: &mut window,
                    };
                    let outcome = tester.run(&words, &mut now, &mut memory);
                    assert_eq!(
                        (outcome, now),
                        (Outcome::Done, after),
                        "{words:x?} of {number:x}"
                    );
                }
            }
        }
    }
}

/// Where an instruction before it leaves the top bit clear, a conversion of an integer without a sign doesn't ask for that bit. So this has
/// instructions that do and others that seem to.
#[test]
fn an_integer_without_a_sign_becomes_a_number_whatever_made_it() {
    // Of x3 from x4 or w4 (and w5): ubfx #5, #40; ubfx #0, #63; lsr #1; lsr #0; lsl #1; ubfiz #3, #60; lsl #3; and with all but the top bit,
    // and with the upper half; add of w and of x; mov of w; sbfx #0, #63; csel of w.
    const MAKERS: [u32; 14] = [
        0xd345_b083,
        0xd340_f883,
        0xd341_fc83,
        0xd340_fc83,
        0xd37f_f883,
        0xd37d_ec83,
        0xd37d_f083,
        0x9240_f883,
        0x9260_7c83,
        0x0b04_0083,
        0x8b04_0083,
        0x2a04_03e3,
        0x9340_f883,
        0x1a85_0083,
    ];
    // ucvtf d2 or s2, x3; ucvtf d2, x3, #7; ucvtf d2, w3.
    const CONVERSIONS: [u32; 4] = [0x9e63_0062, 0x9e23_0062, 0x9e43_e462, 0x1e63_0062];
    let made = |maker: u32, x: u64| match maker {
        0xd345_b083 => x >> 5 & 0xff_ffff_ffff,
        0xd340_f883 | 0x9240_f883 => x & u64::MAX >> 1,
        0xd341_fc83 => x >> 1,
        0xd340_fc83 => x,
        0xd37f_f883 | 0x8b04_0083 => x << 1,
        0xd37d_ec83 => x << 4 >> 1,
        0xd37d_f083 => x << 3,
        0x9260_7c83 => x >> 32 << 32,
        0x0b04_0083 => u64::from((x as u32) << 1),
        0x9340_f883 => ((x << 1).cast_signed() >> 1).cast_unsigned(),
        _ => u64::from(x as u32),
    };
    let mut window = Box::new([0; WINDOW_BYTES]);
    for features in [Features::default(), run_user::features()] {
        let mut tester = tester(features).unwrap();
        for (maker, conversion) in MAKERS
            .iter()
            .flat_map(|&maker| CONVERSIONS.map(|conversion| (maker, conversion)))
        {
            for number in [
                0,
                1,
                !0,
                1 << 63,
                1 << 62,
                (1 << 63) - 1,
                0x8000_0000_0000_0401,
                0xffff_ffff,
                0x8000_0000,
                0x4000_0000_0000_0001,
            ] {
                let mut before = State {
                    x: [7; 31],
                    sp: 0,
                    pc: CODE_AT,
                    nzcv: 0x4000_0000,
                    v: [!0; 32],
                    fpcr: 0,
                    fpsr: 0,
                };
                (before.x[4], before.x[5]) = (number, number);
                let words = [maker, conversion];
                let mut between = before;
                between.x[3] = made(maker, number);
                let (mut after, _) = expected(&between, &words[1..]);
                after.pc += 4;
                let mut now = before;
                let mut memory = Window {
                    at: WINDOW_AT,
                    bytes: &mut window,
                };
                let outcome = tester.run(&words, &mut now, &mut memory);
                assert_eq!(
                    (outcome, now),
                    (Outcome::Done, after),
                    "{}; {} of {number:x}",
                    decode(maker),
                    decode(conversion)
                );
            }
        }
    }
}
// TABLE
#[test]
fn table_of_help() {
    use alloc::collections::BTreeSet;
    let mut rows = BTreeMap::<String, BTreeSet<String>>::new();
    let mut window = Box::new([0; WINDOW_BYTES]);
    for (name, words) in forms().into_iter().chain(vector_forms()) {
        for &word in &words {
            let inst = decode(word);
            let Some(fields) = fields(&inst).or_else(|| vector_fields(&inst)) else {
                continue;
            };
            let size = match inst {
                Inst::Fp1 { size, .. }
                | Inst::Fp2 { size, .. }
                | Inst::Fp3 { size, .. }
                | Inst::Fcmp { size, .. }
                | Inst::Fccmp { size, .. }
                | Inst::FcmpZero { size, .. }
                | Inst::FpToInt { size, .. }
                | Inst::IntToFp { size, .. } => size,
                Inst::Fcvt { from, .. } => from,
                Inst::Bfcvt { .. } => Size::S,
                _ => lanes_of(&inst).0,
            };
            if !matches!(size, Size::S | Size::D) {
                continue;
            }
            let mut registers = [2, 1, 3, 4].into_iter();
            let mut run = word;
            for field in &fields {
                run |= field.with(registers.next().unwrap_or(5));
            }
            let general_last = matches!(
                inst,
                Inst::Fcmp { .. } | Inst::Fccmp { .. } | Inst::FcmpZero { .. }
            );
            if general_last {
                run = word | fields[0].with(1) | fields.get(1).map_or(0, |f| f.with(3));
            }
            let sign = 1u64 << (size.bits() - 1);
            let inf = power_of_two(size, if size == Size::S { 128 } else { 1024 });
            let nan = inf | inf >> 1;
            let one = power_of_two(size, 0);
            let kinds = [
                ("2^40", power_of_two(size, 40)),
                ("-2^40", power_of_two(size, 40) | sign),
                ("2^70", power_of_two(size, 70)),
                ("-1", one | sign),
                ("-3.3", power_of_two(size, 1) | sign | 0x3333),
                ("inf", inf),
                ("nan", nan),
                ("0", 0),
                ("1", one),
            ];
            let many = fields.len() > 2 || (general_last && fields.len() > 1);
            for (n_is, n) in kinds {
                for (m_is, m) in if many { &kinds[..] } else { &kinds[..1] } {
                    let words = [run, 0xf100_0421, 0x54ff_ffc1];
                    if fields.iter().any(|f| matches!(f, Field::General(_)))
                        && !matches!(inst, Inst::FpToInt { .. })
                    {
                        continue;
                    }
                    let plan = Plan::new(Features::default());
                    let translator = Counting(Translator::new(plan.clone()), 0);
                    let mut tester = Tester::new(translator, plan).unwrap();
                    let mut now = State {
                        x: [0; 31],
                        sp: 0,
                        pc: CODE_AT,
                        nzcv: 0,
                        v: [0; 32],
                        fpcr: 0,
                        fpsr: 0,
                    };
                    let all = |x: u64| {
                        (0..128 / size.bits()).fold(0u128, |a, _| a << size.bits() | u128::from(x))
                    };
                    // The accumulator of the general form is x2, so x1 counts.
                    now.x[1] = 300;
                    (now.v[1], now.v[3], now.v[4], now.v[2]) =
                        (all(n), all(*m), all(one), all(one));
                    let mut memory = Window {
                        at: WINDOW_AT,
                        bytes: &mut window,
                    };
                    let end = tester.run(&words, &mut now, &mut memory);
                    let asked = tester.translator().1;
                    if asked > 100 || end != Outcome::Done {
                        let with = if many {
                            format!("{n_is}:{m_is}")
                        } else {
                            n_is.to_string()
                        };
                        rows.entry(format!("{name} {size:?}")).or_default().insert(
                            if end == Outcome::Done {
                                with
                            } else {
                                format!("{end:?}")
                            },
                        );
                    }
                }
            }
        }
    }
    for (name, with) in rows {
        println!(
            "ROW {name}\t{}",
            with.into_iter().collect::<Vec<_>>().join(" ")
        );
    }
}
