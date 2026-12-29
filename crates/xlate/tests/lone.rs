//! Loops that sum numbers up in a register whose upper half is zero each time they begin again, against the same instructions one at a
//! time. Each is also interrupted after every host instruction, and goes on there with registers whose upper halves are full.
#![cfg(target_arch = "x86_64")]

use std::sync::atomic::{AtomicU32, Ordering};

use a64_tests::case::Case;
use a64_tests::compare::{compare_changed, compare_program};
use a64_tests::{CODE_AT, State, WINDOW_AT, WINDOW_BYTES};
use by_hand::Translator;
use run_user::{Error, Tester};
use runtime::{Hints, Host, NoPeek, Peek, Reach, Translate, Undone};
use state::{Cpu, Features, Plan, Vcpu};
use unit::{Ctx, Unit};

/// How many units counted on what is so by all ways to a loop's start.
static COUNTED: AtomicU32 = AtomicU32::new(0);

/// Translates as the one in it, and counts.
struct Counting(Translator);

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
        let made = self.0.translate(words, entry, ctx, hints, peek, out);
        COUNTED.fetch_add(u32::from(!out.low.is_empty()), Ordering::Relaxed);
        made
    }

    fn goes_on(&self, word: u32, ctx: Ctx) -> bool {
        self.0.goes_on(word, ctx)
    }

    fn operate(&mut self, number: u16, cpu: &mut Cpu, word: u32) {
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

struct Random(u64);

impl Random {
    fn below(&mut self, end: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 32) % u64::from(end)) as u32
    }

    /// Few registers, so that they often are the same. V8 and V31 are in memory by the smaller plan.
    fn register(&mut self) -> u32 {
        [0, 0, 0, 1, 1, 2, 8, 31][self.below(8) as usize]
    }

    /// Numbers of both sizes, zeros, infinities and NaNs of either kind.
    fn value(&mut self) -> u64 {
        let any = u64::from(self.below(!0)) << 32 | u64::from(self.below(!0));
        match self.below(9) {
            0 => 0,
            1 => 1.5_f64.to_bits(),
            2 => f64::INFINITY.to_bits(),
            // Quiet, and signalling, with something to know them by.
            3 => 0x7ff8 << 48 | any >> 13,
            4 => 0x7ff0 << 48 | any >> 13 | 1,
            5 => u64::from(1.25_f32.to_bits()) << 32 | u64::from(0.5_f32.to_bits()),
            6 => u64::from(0x7fc0_0000 | self.below(1 << 22)) | any << 32,
            7 => u64::from(0x7f80_0001 | self.below(1 << 22)),
            _ => any,
        }
    }
}

/// D0 = D0 + D1 and the like: the sum is its own first source.
fn sum(random: &mut Random) -> u32 {
    let (d, m) = (random.register(), random.register());
    let double = [0, 1 << 22][usize::from(random.below(4) != 0)];
    match random.below(6) {
        // FMUL, FSUB, and FMADD, whose sum is its third source
        0 => 0x1e20_0800 | double | m << 16 | d << 5 | d,
        1 => 0x1e20_3800 | double | m << 16 | d << 5 | d,
        2 => 0x1f00_0000 | double | m << 16 | d << 10 | random.register() << 5 | d,
        _ => 0x1e20_2800 | double | m << 16 | d << 5 | d,
    }
}

/// What gives a register one number, or changes all of it, or reads all of it.
fn other(random: &mut Random) -> u32 {
    let [d, n, m] = [0; 3].map(|_| random.register());
    let one = n << 5 | d;
    let two = m << 16 | one;
    [
        0x1e60_4000 | one,                      // fmov dd, dn
        0x1e20_4000 | one,                      // fmov sd, sn
        0x1e22_c000 | one,                      // fcvt dd, sn
        0x1e62_4000 | one,                      // fcvt sd, dn
        0x1e60_c000 | one,                      // fabs dd, dn
        0x1e60_0c00 | two,                      // fcsel dd, dn, dm, eq
        0x9e67_00c0 | d,                        // fmov dd, x6
        0x9eaf_00c0 | d,                        // fmov vd.d[1], x6
        0x9e62_00a0 | d,                        // scvtf dd, x5
        0x1e6e_1000 | d,                        // fmov dd, #1
        0x2f00_e400 | d,                        // movi dd, #0
        0xfd40_0020 | d,                        // ldr dd, [x1]
        0xbd40_0c20 | d,                        // ldr sd, [x1, #12]
        0x3dc0_0420 | d,                        // ldr qd, [x1, #16]
        0x6d40_0020 | ((d + 1) & 31) << 10 | d, // ldp dd, dd+1, [x1]
        0x3d80_0820 | d,                        // str qd, [x1, #32]
        0x4ea0_1c00 | n << 16 | one,            // mov vd.16b, vn.16b
        0x4ee0_8400 | two,                      // add vd.2d, vn.2d, vm.2d
        0x4e60_d400 | two,                      // fadd vd.2d, vn.2d, vm.2d
        0x0e60_8400 | two,                      // add vd.4h, vn.4h, vm.4h
        0x0ea0_1c00 | n << 16 | one,            // mov vd.8b, vn.8b
        0x0ea0_8400 | two,                      // add vd.2s, vn.2s, vm.2s
        0x6e18_0400 | one,                      // mov vd.d[1], vn.d[0]
        0x4e08_0400 | one,                      // dup vd.2d, vn.d[0]
        0x9100_04c6,                            // add x6, x6, #1
        0x1e60_2010 | n << 5,                   // fcmpe dn, dn
    ][random.below(26) as usize]
}

/// A loop of three rounds with sums in it, some of which may be passed by, and maybe a call.
fn program(random: &mut Random) -> Vec<u32> {
    let some = |random: &mut Random, most: u32, sums: u32| -> Vec<u32> {
        let one = |random: &mut Random| match random.below(8) < sums {
            true => sum(random),
            false => other(random),
        };
        (0..random.below(most + 1)).map(|_| one(random)).collect()
    };
    let mut words = vec![0xd280_0065]; // mov x5, #3
    if random.below(4) == 0 {
        words.clear();
    }
    words.extend(some(random, 3, 0));
    let first = words.len();
    let mut calls = None;
    for _ in 0..1 + random.below(2) {
        words.extend(some(random, 2, 5));
        let passed = some(random, 2, 3);
        if random.below(2) == 0 {
            // tbz x5, #0, over them
            words.push(0x3600_0005 | (passed.len() as u32 + 1) << 5);
        }
        words.extend(passed);
        words.push(sum(random));
    }
    if random.below(6) == 0 {
        calls = Some(words.len());
        words.push(0);
    }
    words.push(0xd100_04a5); // sub x5, x5, #1
    let back = (first as i32 - words.len() as i32) as u32 & 0x7_ffff;
    words.push(0xb500_0005 | back << 5); // cbnz x5, first
    words.extend(some(random, 2, 2));
    if let Some(from) = calls {
        words[from] = 0x9400_0000 | (words.len() - from + 1) as u32;
        // Over the function, and that.
        words.push(0x1400_0003);
        words.extend([other(random), 0xd65f_03c0]);
    }
    words
}

fn case(random: &mut Random, words: Vec<u32>) -> Case {
    let mut memory = Box::new([0; WINDOW_BYTES]);
    for bytes in memory[..64].chunks_mut(8) {
        bytes.copy_from_slice(&random.value().to_le_bytes());
    }
    let mut state = State {
        x: [7; 31],
        sp: WINDOW_AT + 4096,
        pc: CODE_AT,
        nzcv: 0,
        v: std::array::from_fn(|_| {
            let [low, high] = [random.value(), random.value()].map(u128::from);
            high << 64 | low
        }),
        fpcr: 0,
        fpsr: 0,
    };
    state.x[1] = WINDOW_AT;
    state.x[5] = 2;
    Case {
        words,
        state,
        memory,
    }
}

/// Those of any guest: units keep other registers.
const PLANS: [fn(Features) -> Plan; 3] = [Plan::new, Plan::for_macos, Plan::for_wide];

fn tester(plan: fn(Features) -> Plan) -> Result<Tester<Counting>, Error> {
    let plan = plan(Features::default());
    Tester::new(Counting(Translator::new(plan.clone())), plan)
}

#[test]
fn sums_in_a_loop_have_the_upper_half_that_their_instructions_give() {
    for plan in PLANS {
        let mut tester = tester(plan).unwrap();
        COUNTED.store(0, Ordering::Relaxed);
        for number in 0..400 {
            let random = &mut Random(0x9e37_79b9_7f4a_7c15 ^ number << 20);
            let words = program(random);
            let case = case(random, words);
            if let Some(wrong) = compare_program(&mut tester, &case) {
                panic!("{number}: {wrong}");
            }
        }
        let counted = COUNTED.load(Ordering::Relaxed);
        assert!(counted > 200, "only {counted} units knew something");
    }
}

/// The way back from an interrupt goes past what cleared the upper half.
#[test]
fn a_loop_that_is_entered_in_its_middle_with_a_full_upper_half_clears_it() {
    /// The register that all of it is read of behind the loop.
    const READ: u32 = 0x4ea0_1c03;
    let loops = [
        // fmov d0, #1; fadd d0, d0, d1
        vec![0x1e6e_1000, 0xd280_0065, 0x1e61_2800],
        // fmov s0, w6; ldr s1, [x1]; fmadd s0, s1, s1, s0
        vec![0x1e27_00c0, 0xd280_0065, 0xbd40_0021, 0x1f01_0020],
        // The same with V8, which the smaller plan has in memory.
        vec![0x1e6e_1008, 0xd280_0065, 0x1e61_2908],
    ];
    for plan in PLANS {
        let mut tester = tester(plan).unwrap();
        for (number, mut words) in (0..).zip(loops.clone()) {
            let back = 2 - words.len() as i32 - 1;
            let sum = *words.last().unwrap() & 31;
            words.push(0xd100_04a5); // sub x5, x5, #1
            words.push(0xb500_0005 | (back as u32 & 0x7_ffff) << 5); // cbnz x5
            words.push(READ | sum << 16 | sum << 5); // mov v3.16b, v0.16b
            for seed in 1..6 {
                let case = case(&mut Random(seed), words.clone());
                COUNTED.store(0, Ordering::Relaxed);
                assert_eq!(compare_changed(&mut tester, &case), None, "loop {number}");
                let counted = COUNTED.load(Ordering::Relaxed);
                assert!(sum == 8 || counted > 0, "loop {number} clears it each time");
            }
        }
    }
}

/// What a unit says of itself, and where nothing is known.
#[test]
fn a_unit_says_which_upper_halves_it_counts_on() {
    let low = |words: &[u32], entry| {
        let mut page = vec![0; 4096];
        page[..words.len()].copy_from_slice(words);
        let mut translator = Translator::new(Plan::for_macos(Features::default()));
        let mut unit = Unit::default();
        assert!(translator.translate(&page, entry, Ctx(0), &Hints::NONE, &mut NoPeek, &mut unit));
        // For all of it, which is told once.
        let end = unit.side.last().unwrap().host;
        let whole = unit
            .low
            .iter()
            .filter(|low| low.first == 0 && low.last >= end);
        let mut low = [0; 2];
        whole.for_each(|its| low[usize::from(its.from_64)] |= 1 << its.register);
        low
    };
    const BACK: u32 = 0xb5ff_ffe5; // cbnz x5, one back
    const RET: u32 = 0xd65f_03c0;
    // fadd d0, d0, d1, behind fmov d0, #1; ldr d0, [x1]; or mov v0.16b, v1.16b
    for (first, known) in [(0x1e6e_1000, 1), (0xfd40_0020, 1), (0x4ea1_1c20, 0)] {
        assert_eq!(
            low(&[first, 0x1e61_2800, BACK, RET], 0),
            [0, known],
            "{first:x}"
        );
    }
    // The loop is entered where it begins, so anything may be there.
    assert_eq!(low(&[0x1e61_2800, BACK, RET], 0), [0, 0]);
    // fmov s0, #1; fadd s0, s0, s1
    assert_eq!(low(&[0x1e2e_1000, 0x1e21_2800, BACK, RET], 0), [1, 0]);
    // A function may have changed it: bl.
    let calls = [0x1e6e_1000, 0x1e61_2800, 0x9400_0010, 0xb5ff_ffc5, RET];
    assert_eq!(low(&calls, 0), [0, 0]);
    // Another way there leaves something in it: cbz x6, over; mov v0.16b, v1.16b.
    let joins = [
        0x1e6e_1000,
        0x1e61_2800,
        0xb400_0046,
        0x4ea1_1c20,
        0xb5ff_ffa5,
        RET,
    ];
    assert_eq!(low(&joins, 0), [0, 0]);
}

/// A loop over an array, as compilers make it: each number is loaded and used at once. Whoever comes back to its middle goes on there.
#[test]
fn a_loop_can_be_entered_behind_what_clears_an_upper_half() {
    let words = [
        0xfc40_8422, // ldr d2, [x1], #8
        0x1e63_0842, // fmul d2, d2, d3
        0x1e62_2821, // fadd d1, d1, d2
        0xd100_04a5, // sub x5, x5, #1
        0xb5ff_ff85, // cbnz x5, the first
        0xd65f_03c0,
    ];
    let mut page = vec![0; 4096];
    page[..words.len()].copy_from_slice(&words);
    for plan in PLANS {
        let mut translator = Translator::new(plan(Features::default()));
        let mut unit = Unit::default();
        assert!(translator.translate(&page, 0, Ctx(0), &Hints::NONE, &mut NoPeek, &mut unit));
        for word in 0..5 {
            let row = unit.side.iter().find(|row| row.word == word && row.enter);
            let row = row.unwrap_or_else(|| panic!("nobody comes back to word {word}"));
            // It has to have no more than the instruction itself has left there, D2 with zeros above.
            let needs = unit
                .low
                .iter()
                .filter(|low| (low.first..=low.last).contains(&row.host));
            let needs: Vec<_> = needs.map(|low| (low.register, low.from_64)).collect();
            // The sum takes no more than the low half of it.
            assert_eq!(!needs.is_empty(), word < 2, "word {word}");
            assert!(needs.iter().all(|&its| its == (2, true)), "{needs:?}");
        }
    }
}
