//! Accesses through pointers with a tag in the top byte, against the same without.
#![cfg(target_arch = "x86_64")]

use std::cell::Cell;
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard, PoisonError};

use a64::{Inst, Reg, decode};
use a64_tests::answers::{Group, recording};
use a64_tests::compare::compare;
use a64_tests::table::Table;
use a64_tests::{CODE_AT, Machine, Outcome, State, WINDOW_AT, WINDOW_BYTES, Window};
use by_hand::Translator;
use run_user::Tester;
use runtime::{Hints, Host, Peek, Reach, Translate, Undone};
use state::{Cpu, Features, Plan, Vcpu};
use unit::{Ctx, Unit};

/// Its top bit and its lowest are set.
const TAG: u64 = 0xa5 << 56;

/// Translates as [`Translator`], and counts.
struct Counting {
    translator: Translator,
    /// Take tags out of every access from the start.
    always: bool,
    counts: Rc<Counts>,
}

#[derive(Default)]
struct Counts {
    made: Cell<u32>,
    by_hand: Cell<u32>,
}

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
        self.counts.made.update(|made| made + 1);
        let all: Vec<u16> = (0..words.len() as u16).collect();
        let hints = &Hints {
            tagged: if self.always { &all } else { hints.tagged },
            ..*hints
        };
        self.translator
            .translate(words, entry, ctx, hints, peek, out)
    }

    fn operate(&mut self, number: u16, cpu: &mut Cpu, word: u32) {
        self.translator.operate(number, cpu, word);
    }

    fn access(
        &mut self,
        number: u16,
        vcpu: &mut Vcpu,
        word: u32,
        host: &mut dyn Host,
    ) -> Result<(), Undone> {
        let done = self.translator.access(number, vcpu, word, host);
        self.counts
            .by_hand
            .update(|by| by + u32::from(done.is_ok()));
        done
    }

    fn reach(&mut self, vcpu: &Vcpu, word: u32) -> Option<Reach> {
        self.translator.reach(vcpu, word)
    }
}

struct Bench {
    tester: Tester<Counting>,
    counts: Rc<Counts>,
}

impl Bench {
    fn new(always: bool, features: Features) -> Result<Bench, run_user::Error> {
        let plan = Plan::new(features);
        let counts = Rc::<Counts>::default();
        let translator = Counting {
            translator: Translator::new(plan.clone()),
            always,
            counts: counts.clone(),
        };
        let tester = Tester::new(translator, plan)?;
        Ok(Bench { tester, counts })
    }

    /// How many units were made and accesses done by hand since the last time.
    fn counted(&self) -> [u32; 2] {
        [self.counts.made.take(), self.counts.by_hand.take()]
    }
}

fn state(x: impl Fn(usize) -> u64) -> State {
    State {
        x: std::array::from_fn(x),
        sp: 0,
        pc: CODE_AT,
        nzcv: 0b0110 << 28,
        v: std::array::from_fn(|n| 0x0123_4567_89ab_cdef_1337_c0de_f00d_5a5a << n),
        fpcr: 0,
        fpsr: 0,
    }
}

/// The base register of an access.
fn base(inst: &Inst) -> Option<Reg> {
    use a64::Addr;
    inst.access()?;
    Some(match *inst {
        Inst::Load { addr, .. }
        | Inst::Store { addr, .. }
        | Inst::VLoad { addr, .. }
        | Inst::VStore { addr, .. } => match addr {
            Addr::Imm { rn, .. } | Addr::Reg { rn, .. } => rn,
        },
        Inst::LoadPair { rn, .. }
        | Inst::StorePair { rn, .. }
        | Inst::VLoadPair { rn, .. }
        | Inst::VStorePair { rn, .. }
        | Inst::LoadAuth { rn, .. }
        | Inst::LoadEx { rn, .. }
        | Inst::StoreEx { rn, .. }
        | Inst::LoadExPair { rn, .. }
        | Inst::StoreExPair { rn, .. }
        | Inst::Cas { rn, .. }
        | Inst::CasPair { rn, .. }
        | Inst::Atomic { rn, .. }
        | Inst::VMulti { rn, .. }
        | Inst::VLane { rn, .. }
        | Inst::VLoadDup { rn, .. } => rn,
        Inst::Sys { rt, .. } => rt,
        _ => return None,
    })
}

/// Runs each case as it is and then again with a tag in its base register. If that ends in the same way,
/// but for the tag, its answer is the one without.
struct Tagged {
    bench: Bench,
    cases: usize,
    by_hand: u32,
}

/// One case in this many is also interrupted after each host instruction, which takes far longer.
const INTERRUPTED: usize = 32;

fn register(state: &mut State, base: Reg) -> &mut u64 {
    match base {
        Reg::SP => &mut state.sp,
        Reg(n) => &mut state.x[usize::from(n)],
    }
}

impl Tagged {
    /// `wanted`: what the base is after the run without a tag.
    fn again(
        &mut self,
        words: &[u32],
        (mut state, base, wanted): (State, Reg, u64),
        mut bytes: [u8; WINDOW_BYTES],
    ) -> (Outcome, State, [u8; WINDOW_BYTES]) {
        *register(&mut state, base) |= TAG;
        let mut memory = Window {
            at: WINDOW_AT,
            bytes: &mut bytes,
        };
        let outcome = self.bench.tester.run(words, &mut state, &mut memory);
        let after = register(&mut state, base);
        // An instruction may load its own base.
        if *after == wanted.wrapping_add(TAG) {
            *after = wanted;
        }
        let outcome = match outcome {
            Outcome::Fault { va, write } if va & TAG == TAG => Outcome::Fault {
                va: va & !TAG,
                write,
            },
            outcome => outcome,
        };
        (outcome, state, bytes)
    }
}

impl Machine for Tagged {
    fn run(&mut self, words: &[u32], state: &mut State, memory: &mut Window<'_>) -> Outcome {
        let (mut from, bytes) = (*state, *memory.bytes);
        let expected = self.bench.tester.run(words, state, memory);
        let inst = decode(words[0]);
        let Some(base) = base(&inst).filter(|&base| base != Reg::ZR && words.len() == 1) else {
            return expected;
        };
        // Where the base is stored, compared or added too, the tag shows elsewhere as well. Its fields are
        // these, and a pair has the next register.
        let is_base = |at: u32| {
            let first = words[0] >> at & 31;
            (first..first + 2).contains(&base.0.into())
        };
        let stores = inst.access().is_some_and(|access| access.store);
        let again = base != Reg::SP && (is_base(16) || stores && (is_base(0) || is_base(10)));
        if again || *register(&mut from, base) >> 55 != 0 {
            return expected;
        }
        let from = (from, base, *register(state, base));
        self.bench.counted();
        let mut result = self.again(words, from, bytes);
        let [_, by_hand] = self.bench.counted();
        self.cases += 1;
        self.by_hand += by_hand;
        if self.cases.is_multiple_of(INTERRUPTED) {
            for instructions in 1.. {
                self.bench.tester.interrupt_after(instructions);
                let interrupted = self.again(words, from, bytes);
                if interrupted != result || !self.bench.tester.was_interrupted() {
                    result = interrupted;
                    break;
                }
            }
        }
        // Whatever differs is the answer to show.
        let (outcome, after, written) = result;
        (*state, *memory.bytes) = (after, written);
        outcome
    }
}

/// A process has room for one tester, and tests may share one.
fn alone() -> MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `judge` of tests/chip.rs has what is known to differ; here nothing may that has no tag.
#[test]
fn an_access_that_takes_the_tag_out_does_what_the_chip_did_without_one() {
    let _alone = alone();
    let table = Table::new();
    for features in [Features::default(), run_user::features()] {
        let mut plain = Bench::new(true, features).unwrap().tester;
        let known = compare(&mut plain, recording(Group::Memory), &table, |_| true).unwrap();
        drop(plain);
        let mut tagged = Tagged {
            bench: Bench::new(true, features).unwrap(),
            cases: 0,
            by_hand: 0,
        };
        let scores = compare(&mut tagged, recording(Group::Memory), &table, |_| true).unwrap();
        for (known, score) in known.iter().zip(&scores) {
            assert_eq!(known.name, score.name);
            if let Some(example) = &score.example
                && known.wrong != score.wrong
            {
                println!(
                    "{}: {} of {} wrong\n{example}",
                    score.name, score.wrong, score.cases
                );
            }
        }
        let wrong = |scores: &[a64_tests::compare::Score]| {
            scores.iter().map(|score| score.wrong).sum::<usize>()
        };
        assert_eq!(wrong(&scores), wrong(&known));
        let Tagged { cases, by_hand, .. } = tagged;
        println!("{cases} cases with a tag, {by_hand} accesses by hand");
        assert!(cases > 13_000);
        assert_eq!(by_hand, 0);
    }
}

/// Runs `words` and says how it ended and what became of X0 to X8, and of the first 64 bytes.
fn run(bench: &mut Bench, words: &[u32], x: [u64; 3]) -> (Outcome, State, [u64; 8]) {
    let mut state = state(|n| x.get(n).copied().unwrap_or(0));
    let mut bytes = [0; WINDOW_BYTES];
    let mut memory = Window {
        at: WINDOW_AT,
        bytes: &mut bytes,
    };
    let outcome = bench.tester.run(words, &mut state, &mut memory);
    let (words, _) = bytes.as_chunks::<8>();
    (
        outcome,
        state,
        std::array::from_fn(|n| u64::from_le_bytes(words[n])),
    )
}

#[test]
fn a_loop_meets_a_tag_twice_and_then_takes_it_out() {
    let _alone = alone();
    let mut bench = Bench::new(false, Features::default()).unwrap();
    // Adds X1 to X1 less 1 and so on down to 1 at X0 + 8, and counts at X0 + 16.
    let words = [
        0xf940_0402, // ldr x2, [x0, #8]
        0x8b01_0042, // add x2, x2, x1
        0xf900_0402, // str x2, [x0, #8]
        0xf940_0803, // ldr x3, [x0, #16]
        0x9100_0463, // add x3, x3, #1
        0xf900_0803, // str x3, [x0, #16]
        0xf100_0421, // subs x1, x1, #1
        0x54ff_ff21, // b.ne -7
    ];
    let x = [WINDOW_AT | TAG, 1000, 0];
    let (outcome, after, memory) = run(&mut bench, &words, x);
    assert_eq!(outcome, Outcome::Done);
    assert_eq!(after.x[0], WINDOW_AT | TAG);
    assert_eq!(memory[..3], [0, 500_500, 1000]);
    let [made, by_hand] = bench.counted();
    println!("{made} units, {by_hand} accesses by hand");
    // Each of the four once, and the first of them again, which stands for all.
    assert_eq!(by_hand, 5);
    assert!(made <= 4);
    // The one for the start of the loop is made again as it is next needed. It is as good without a tag.
    run(&mut bench, &words, x);
    assert_eq!(bench.counted(), [1, 0]);
    for tag in [0, TAG] {
        let (outcome, _, memory) = run(&mut bench, &words, [WINDOW_AT | tag, 1000, 0]);
        assert_eq!((outcome, memory[2]), (Outcome::Done, 1000));
        assert_eq!(bench.counted(), [0, 0]);
    }
}

/// Whether a half of the pair is done by hand or by the unit, both name the same address.
#[test]
fn a_load_exclusive_and_its_store_meet_whoever_does_them() {
    let _alone = alone();
    // The same for one register, for two of 32 bits and for two of 64.
    for [load, store] in [
        [0xc85f_7c02, 0xc803_7c02], // ldxr x2, [x0]; stxr w3, x2, [x0]
        [0x887f_1002, 0x8823_1002], // ldxp w2, w4, [x0]; stxp w3, w2, w4, [x0]
        [0xc87f_1002, 0xc823_1002], // ldxp x2, x4, [x0]; stxp w3, x2, x4, [x0]
    ] {
        let mut bench = Bench::new(false, Features::default()).unwrap();
        let words = [
            load,
            0x9100_0442, // add x2, x2, #1
            store,
            0x35ff_ffa3, // cbnz w3, -3
            0xf100_0421, // subs x1, x1, #1
            0x54ff_ff61, // b.ne -5
        ];
        let (outcome, _, memory) = run(&mut bench, &words, [WINDOW_AT | TAG, 100, 0]);
        assert_eq!((outcome, memory[0]), (Outcome::Done, 100), "{load:#x}");
        let [_, by_hand] = bench.counted();
        assert!(by_hand <= 4, "{by_hand}");
    }
}

#[test]
fn a_fault_tells_the_address_with_its_tag() {
    let _alone = alone();
    const END: u64 = WINDOW_AT + WINDOW_BYTES as u64;
    for always in [false, true] {
        let mut bench = Bench::new(always, Features::default()).unwrap();
        for (word, base, expected) in [
            (0xf940_0002, END, (END, false)),        // ldr x2, [x0]
            (0xf900_0802, END - 8, (END + 8, true)), // str x2, [x0, #16]
            (0xa9bf_0802, END + 16, (END, true)),    // stp x2, x2, [x0, #-16]!
            (0xa940_0802, END - 8, (END, false)),    // ldp x2, x2, [x0]
            (0x3dc0_0002, END - 8, (END, false)),    // ldr q2, [x0]
            (0xf862_6802, END - 16, (END, false)),   // ldr x2, [x0, x2]
            (0x4c40_2002, END - 32, (END, false)),   // ld1 {v2.16b-v5.16b}, [x0]
            (0xf822_0002, END, (END, true)),         // ldadd x2, x2, [x0]
            // The first byte of the low half and those before it, which are none of the high one.
            (0xf85f_8002, 0, (u64::MAX - 7, false)), // ldur x2, [x0, #-8]
        ] {
            let x = [base | TAG, 0, 16];
            let (outcome, after, _) = run(&mut bench, &[word], x);
            let (va, write) = expected;
            let va = va.wrapping_add(TAG);
            assert_eq!(outcome, Outcome::Fault { va, write }, "{word:#x}, {always}");
            assert_eq!(after.x[..3], x);
        }
        // An address of the high half has no tag. This one is none of either.
        let x = [0x00ff_8000_0000_0000, 0, 16];
        let (outcome, ..) = run(&mut bench, &[0xf940_0002], x);
        let va = x[0];
        assert_eq!(outcome, Outcome::Fault { va, write: false });
        assert_eq!(bench.counted()[1], 0);
    }
}

/// Every PRFM of every address, where a page is and where none can be: it does nothing that can be seen.
#[test]
fn a_prefetch_neither_faults_nor_changes_anything() {
    let _alone = alone();
    const END: u64 = WINDOW_AT + WINDOW_BYTES as u64;
    for always in [false, true] {
        let mut bench = Bench::new(always, Features::default()).unwrap();
        for op in 0..32 {
            for form in [
                0xf980_0000, // prfm op, [x0]
                0xf89f_8000, // prfum op, [x0, #-8]
                0xf8a2_7800, // prfm op, [x0, x2, lsl #3]
            ] {
                for base in [
                    WINDOW_AT + 1,
                    END,
                    END | TAG,
                    0,
                    0x00ff_8000_0000_0000,
                    u64::MAX,
                ] {
                    // The flags of 1 less 2 are read behind it.
                    let words = [0xf100_083f, form | op, 0x9a9f_27e3]; // cmp x1, #2; csinc x3, xzr, xzr, cs
                    let x = [base, 1, 16];
                    let (outcome, after, memory) = run(&mut bench, &words, x);
                    assert_eq!(outcome, Outcome::Done, "{form:#x}, {op}, {base:#x}");
                    assert_eq!(after.x[..4], [base, 1, 16, 1], "{form:#x}, {op}, {base:#x}");
                    assert_eq!((after.nzcv, memory), (0x8000_0000, [0; 8]));
                }
            }
        }
        // prfm op, itself; prfm op, 1 MiB less 4 on, where nothing is
        for word in (0..32).flat_map(|op| [0xd800_0000 | op, 0xd87f_ffe0 | op]) {
            let (outcome, after, _) = run(&mut bench, &[word], [1, 2, 3]);
            assert_eq!(
                (outcome, &after.x[..4]),
                (Outcome::Done, &[1, 2, 3, 0][..]),
                "{word:#x}"
            );
        }
        assert_eq!(bench.counted()[1], 0);
    }
}

/// Taking a tag out overwrites EFLAGS.
#[test]
fn flags_outlive_an_access_that_takes_a_tag_out() {
    let _alone = alone();
    let mut bench = Bench::new(true, Features::default()).unwrap();
    // subs x1, x1, #1; ldr x2, [x0, x2]; cset w3, eq; cset w4, cs; ldp x5, x6, [x0], #16; cinc x5, x5, eq
    let words = [
        0xf100_0421,
        0xf862_6802,
        0x9a9f_17e3,
        0x1a9f_37e4,
        0xa8c1_1805,
        0x9a85_14a5,
    ];
    for (x1, flags) in [(1, [1, 1, 1]), (2, [0, 1, 0]), (0, [0, 0, 0])] {
        let (outcome, after, _) = run(&mut bench, &words, [WINDOW_AT | TAG, x1, 8]);
        assert_eq!(outcome, Outcome::Done);
        assert_eq!([after.x[3], after.x[4], after.x[5]], flags);
        assert_eq!(after.x[0], (WINDOW_AT | TAG) + 16);
    }
}
