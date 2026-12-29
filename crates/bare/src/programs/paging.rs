//! Page tables, with pages of 16 KiB and 47 bits of address, and with 4 KiB and 39: who may do what,
//! blocks and contiguous runs, faults and their level, changes and TLBI, address spaces, SCTLR_EL1.WXN,
//! code at an address with a tag.
//!
//! The program lives in the high half and tries things in the low one, or in another part of the high.
//!
//! **Choices.** A changed entry is only read after a TLBI, and a valid one is made invalid first, as
//! the architecture asks. The hardware does not set access flags, as an M3 does not. PAR_EL1 is told
//! without the page's address, with the attributes as MAIR_EL1 and the entry give them.
use core::arch::{asm, global_asm};
use core::fmt;

use crate::cpu::{Frame, SVC, enter, forget, seen, user};
use crate::mmu::{
    ACCESSED, CONTIGUOUS, DEVICE, Granule, HIGH, MEMORY, NOT_GLOBAL, PXN, READ_ONLY, TABLE, Tables,
    UNCACHED, USER, UXN, VALID, climb, fresh, physical, reach, use_low,
};

/// Where the program tries things.
const LOW: u64 = 0x10_0000_0000;
const HIGHER: u64 = HIGH + 0x10_0000_0000;
/// EL0's code.
const CODE: u64 = 0x20_0000_0000;

pub(crate) fn run(granule: Granule) -> ! {
    match granule {
        Granule::K4 => climb(granule, with_4k),
        Granule::K16 => climb(granule, with_16k),
    }
}

extern "C" fn with_4k() {
    main(Granule::K4);
}

extern "C" fn with_16k() {
    main(Granule::K16);
}

/// The low half, the high one, and a page with EL0's code.
struct Space {
    granule: Granule,
    low: Tables,
    high: Tables,
}

/// EL0's code: two instructions each, then a call to EL1.
const LOAD: u64 = CODE;
const STORE: u64 = CODE + 16;
/// `svc #0xfff`, `ret` and `nop`.
const SVC_DONE: u32 = 0xd401_ffe1;
const RET: u32 = 0xd65f_03c0;
const NOP: u32 = 0xd503_201f;
/// What the pages of code hold: `ldr x0, [x0]`, `str xzr, [x0]`, and then the instructions of
/// [`Space::by_instruction`].
const WORDS: [(&str, [u32; 2]); 16] = [
    ("ldr x0", [NOP, 0xf940_0000]),
    ("str xzr", [NOP, 0xf900_001f]),
    ("ldadd x1, x2", [NOP, 0xf821_0002]),
    ("ldadd x1, xzr", [NOP, 0xf821_001f]),
    ("swp x1, x2", [NOP, 0xf821_8002]),
    ("cas x1, x2", [NOP, 0xc8a1_7c02]),
    ("casp x2, x3, x4, x5", [NOP, 0x4822_7c04]),
    ("ldxr x2", [NOP, 0xc85f_7c02]),
    ("ldxr of x3, stxr w2, x1", [0xc85f_7c64, 0xc802_7c01]),
    ("ldp x2, x4", [NOP, 0xa940_1002]),
    ("dc zva", [NOP, 0xd50b_7420]),
    ("dc civac", [NOP, 0xd50b_7e20]),
    ("dc cvac", [NOP, 0xd50b_7a20]),
    ("dc cvau", [NOP, 0xd50b_7b20]),
    ("ic ivau", [NOP, 0xd50b_7520]),
    ("prfm pldl1keep", [NOP, 0xf980_0000]),
];

fn main(granule: Granule) {
    let low = Tables::new(granule);
    let high = Tables {
        granule,
        root: read!("ttbr1_el1"),
    };
    let space = Space { granule, low, high };
    use_low(low.root);
    let code = fresh(1);
    for (at, (_, [first, second])) in (code..).step_by(16).zip(WORDS) {
        // EL0's, and the same behind the next 1 KiB for EL1.
        for (at, end) in [(at, SVC_DONE), (at + 1024, RET)] {
            mark(at, u64::from(first) | u64::from(second) << 32);
            mark(at + 8, u64::from(end));
        }
    }
    low.map(CODE, 3, code, MEMORY | USER | READ_ONLY);
    maintain!("ic ialluis");
    space.rights();
    space.below();
    space.copied();
    space.sizes();
    space.missing();
    space.returns();
    space.crossing();
    space.by_instruction();
    space.kinds();
    space.changes();
    space.address_spaces();
    space.translate();
    space.strict();
    space.tagged_code();
}

/// What an access came to: nothing, or its ESR_EL1.
struct Came(Option<Frame>);

impl fmt::Display for Came {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self.0 {
            None => f.write_str("ok"),
            Some(frame) => write!(f, "{:08x}", frame.esr),
        }
    }
}

/// An access that EL0 does, by its code above, or a fetch from `pc`.
fn el0(pc: u64, x0: u64) -> Came {
    let mut frame = user(pc, x0, 0);
    enter(&mut frame);
    Came((frame.class() != SVC).then_some(frame))
}

/// Asks for a line to read and to write, which never is an exception, whatever is there.
fn asks_for(va: u64) {
    let came = [
        probe!("prfm pldl1keep, [x0]", va),
        probe!("prfm pldl3strm, [x0]", va),
        probe!("prfm pstl1keep, [x0]", va),
    ];
    assert!(came.iter().all(Option::is_none), "a prefetch of {va:x}");
}

fn load(va: u64) -> Came {
    Came(probe!("ldr x1, [x0]", va))
}

fn store(va: u64) -> Came {
    Came(probe!("str xzr, [x0]", va))
}

/// What is at an address; all ones where a fault came instead.
fn read_through(va: u64) -> u64 {
    let mut value = u64::MAX;
    forget();
    // SAFETY: a page of the program's own, or an exception, whose handler keeps all registers.
    unsafe { asm!("ldr {v}, [{va}]", v = inout(reg) value, va = in(reg) va) };
    if seen().is_some() { u64::MAX } else { value }
}

/// Writes a number at a physical address.
fn mark(at: u64, value: u64) {
    // SAFETY: memory from `fresh`.
    unsafe { reach::<u64>(at).write_volatile(value) };
}

fn marked(at: u64) -> u64 {
    // SAFETY: as in `mark`.
    unsafe { reach::<u64>(at).read_volatile() }
}

impl Space {
    fn half(&self, va: u64) -> &Tables {
        if va >> 63 == 0 { &self.low } else { &self.high }
    }

    /// Every combination of AP, UXN and PXN, in both halves.
    fn rights(&self) {
        let page = fresh(1);
        // `svc #0xfff` for EL0's fetch, `ret` behind it for EL1's.
        mark(page, u64::from(SVC_DONE));
        mark(page + 8, u64::from(RET));
        maintain!("ic ialluis");
        for va in [LOW, HIGHER] {
            for n in 0..16 {
                let pick = |bit: u32, what: u64| if n >> bit & 1 == 0 { 0 } else { what };
                let bits = pick(3, USER) | pick(2, READ_ONLY) | pick(1, UXN) | pick(0, PXN);
                self.half(va).set(va, 3, 0);
                maintain!("tlbi vaae1is", va >> 12);
                self.half(va).map(va, 3, page, MEMORY | bits);
                say!(
                    "{va:x} user {} read-only {} uxn {} pxn {}",
                    n >> 3,
                    n >> 2 & 1,
                    n >> 1 & 1,
                    n & 1
                );
                for pan in [0, 1] {
                    set!("s3_0_c4_c2_3", pan << 22);
                    let as_user = Came(probe!("ldtr x1, [x0]", va + 16));
                    let stores_as_user = Came(probe!("sttr xzr, [x0]", va + 16));
                    let (load, store) = (load(va + 16), store(va + 16));
                    say!(
                        "  pan {pan}: ldr {load} str {store} ldtr {as_user} sttr {stores_as_user}"
                    );
                }
                set!("s3_0_c4_c2_3", 0);
                let run = Came(probe!("blr x0", va + 8));
                say!(
                    "  fetch {run}, el0: ldr {} str {} fetch {}",
                    el0(LOAD, va + 16),
                    el0(STORE, va + 16),
                    el0(va, 0)
                );
            }
            self.half(va).set(va, 3, 0);
            maintain!("tlbi vmalle1is");
        }
    }

    /// The kernel's accesses with a program's rights, at an offset below 0: that of a program's page and of the kernel's in
    /// both halves, and the one that leads from the low half to the high one.
    fn below(&self) {
        let page = fresh(1);
        let came = |frame: Option<Frame>| {
            let far = frame.as_ref().map_or(0, |frame| frame.far);
            (Came(frame), far)
        };
        for va in [LOW, HIGHER] {
            for user in [USER, 0] {
                mark(page + 16, 5);
                self.half(va).map(va, 3, page, MEMORY | user);
                let (load, at) = came(probe!("ldtr x1, [x0, #-16]", va + 32));
                let (store, to) = came(probe!("sttr xzr, [x0, #-16]", va + 32));
                say!(
                    "below {va:x} user {}: ldtr {load} {at:x} sttr {store} {to:x}, left {}",
                    user / USER,
                    marked(page + 16)
                );
                self.half(va).set(va, 3, 0);
                maintain!("tlbi vaae1is", va >> 12);
            }
        }
        // From the low half to the last page of the high one, which is the kernel's, a program's, and nobody's.
        let last = 0_u64.wrapping_sub(self.granule.page());
        for entry in [Some(0), Some(USER), None] {
            if let Some(user) = entry {
                self.high.map(last, 3, page, MEMORY | user);
            }
            // An access of the kernel's own first: what a machine keeps of that is no right for the next.
            let own = load(last);
            let (load, at) = came(probe!("ldtrb w1, [x0, #-16]", 8));
            let (store, to) = came(probe!("sttr xzr, [x0, #-256]", 0));
            say!("below 0, {entry:x?}: ldr {own} ldtrb {load} {at:x} sttr {store} {to:x}");
            self.high.set(last, 3, 0);
            maintain!("tlbi vaae1is", last >> 12 & 0xfff_ffff_ffff);
        }
    }

    /// Loops that copy with a program's rights over the end of what is mapped: how far each has come at its first fault, which a
    /// kernel goes by. The handler goes on behind the instruction, so all rounds are done.
    fn copied(&self) {
        let (page, own, bytes) = (fresh(1), fresh(1), self.granule.page());
        let own_at = reach::<u64>(own) as u64;
        for va in [LOW, HIGHER] {
            for at in 0..8 {
                mark(own + 8 * at, 11 + at);
            }
            for at in 1..=4 {
                mark(page + bytes - 8 * at, 0);
            }
            self.half(va).map(va, 3, page, MEMORY | USER);
            let start = va + bytes - 24;
            let came = |what: &str, there: u64| {
                let frame = seen().unwrap_or_default();
                let [x0, _, x2, x3, x4, x5] = [0, 1, 2, 3, 4, 5].map(|n| frame.x[n]);
                say!(
                    "{what} {va:x}: {:08x} at {:x}, on by {} and {}, left {x3}, has {x4} {x5}, there {:?}",
                    frame.esr,
                    frame.far,
                    x0.wrapping_sub(start),
                    x2.wrapping_sub(own_at),
                    [0, 8, 16, 24].map(|at| marked(there + at))
                );
            };
            forget();
            // SAFETY: 24 bytes of the page, which is nobody else's, then exceptions, whose handler keeps all registers.
            unsafe {
                asm!("2: ldp x4, x5, [x2], #16", "sttr x4, [x0]", "sttr x5, [x0, #8]", "add x0, x0, #16",
                    "subs x3, x3, #16", "b.ne 2b", inout("x0") start => _, inout("x2") own_at => _,
                    inout("x3") 64_u64 => _, out("x4") _, out("x5") _);
            }
            came("copied to", page + bytes - 32);
            forget();
            // SAFETY: the same page, and 64 bytes of the other.
            unsafe {
                asm!("2: ldtr x4, [x0]", "ldtr x5, [x0, #8]", "stp x4, x5, [x2], #16", "add x0, x0, #16",
                    "subs x3, x3, #16", "b.ne 2b", inout("x0") start => _, inout("x2") own_at + 32 => _,
                    inout("x3") 32_u64 => _, inout("x4") 0_u64 => _, inout("x5") 0_u64 => _);
            }
            came("copied from", own + 32);
            self.half(va).set(va, 3, 0);
            maintain!("tlbi vaae1is", va >> 12);
        }
    }

    /// Blocks and contiguous runs: what is behind each part of them.
    fn sizes(&self) {
        let (page, block) = (self.granule.page(), self.granule.entry(2));
        let whole = fresh(block >> 14);
        for at in [0, page, block / 2 + 8, block - 8] {
            mark(whole + at, whole + at);
        }
        mark(whole + block / 2, 7);
        // The table of the pages above goes first.
        self.low.set(LOW, 2, 0);
        maintain!("tlbi vmalle1is");
        self.low.map(LOW, 2, whole, MEMORY | USER);
        say!("a block of {block:x}:");
        for at in [0, page, block / 2 + 8, block - 8] {
            say!(
                "  at {at:x}: {:x}",
                read_through(LOW + at).wrapping_sub(whole)
            );
        }
        say!(
            "  store {} and at el0 {}",
            store(LOW + block - 16),
            el0(STORE, LOW + block / 2)
        );
        say!("  arrived {:x}", marked(whole + block / 2));
        self.low.set(LOW, 2, 0);
        maintain!("tlbi vae1is", LOW >> 12);
        say!("  gone: {} {}", load(LOW), load(LOW + block - 8));

        // As many pages as may be marked as one run.
        let run = match self.granule {
            Granule::K4 => 16,
            Granule::K16 => 128,
        };
        let pages = fresh((run * page) >> 14);
        for n in 0..run {
            mark(pages + n * page + 24, n);
            self.low.map(
                LOW + n * page,
                3,
                pages + n * page,
                MEMORY | USER | CONTIGUOUS,
            );
        }
        let good = (0..run)
            .rev()
            .all(|n| read_through(LOW + n * page + 24) == n);
        say!(
            "{run} contiguous pages: {good}, el0 {}",
            el0(STORE, LOW + page * 3)
        );
        for n in 0..run {
            self.low.set(LOW + n * page, 3, 0);
        }
        for n in 0..run {
            maintain!("tlbi vale1is", (LOW + n * page) >> 12);
        }
        say!("  gone: {} {}", load(LOW), load(LOW + (run - 1) * page));

        if self.granule == Granule::K4 {
            // One gigabyte, which has all of the memory in it.
            let own = physical(&raw const WORDS_AT);
            self.low.set(LOW, 1, 0);
            maintain!("tlbi vmalle1is");
            self.low.map(LOW, 1, bare::RAM, MEMORY);
            say!(
                "a block at level 1: {:x}",
                read_through(LOW + own - bare::RAM)
            );
            self.low.set(LOW, 1, 0);
            maintain!("tlbi vmalle1is");
            say!("  gone: {}", load(LOW));
        }
    }

    /// Translation faults at each level, and addresses that are too large.
    fn missing(&self) {
        let page = fresh(1);
        self.low.map(LOW, 3, page, MEMORY | USER);
        let block = self.granule.entry(2);
        for (what, va) in [
            ("in level 3", LOW + self.granule.page()),
            ("in level 2", LOW + block),
            ("in level 1", LOW + 3 * self.granule.entry(1)),
            ("above the low half", 1 << self.granule.reach()),
            (
                "below the high half",
                !0 << self.granule.reach() ^ 1 << self.granule.reach(),
            ),
            ("with bits in the top byte", LOW | 0xab << 56),
        ] {
            let came = load(va + 40);
            let far = came.0.map_or(0, |frame| frame.far);
            say!(
                "nothing {what}: {came} far {far:x}, {} at el0 {}",
                store(va),
                el0(LOAD, va)
            );
            say!(
                "  fetch {} at el0 {}",
                Came(probe!("blr x0", va)),
                el0(va, 0)
            );
        }
        // A second time with the top byte ignored.
        let tcr = read!("tcr_el1");
        set!("tcr_el1", tcr | 1 << 37);
        mark(page + 40, 0x1234);
        mark(page, u64::from(SVC_DONE));
        maintain!("ic ialluis");
        maintain!("tlbi vmalle1is");
        let tagged = LOW | 0xab << 56;
        say!(
            "top byte ignored: {} {:x}",
            load(tagged),
            read_through(tagged + 40)
        );
        let mut frame = user(tagged, 0, 0);
        enter(&mut frame);
        say!("  code there: {:08x}, back to {:x}", frame.esr, frame.elr);
        let came = load(tagged + self.granule.page());
        say!(
            "  nothing there: {came} far {:x}",
            came.0.map_or(0, |frame| frame.far)
        );
        // No walks in the low half.
        set!("tcr_el1", tcr | 1 << 7);
        maintain!("tlbi vmalle1is");
        say!("walks off: {}", load(LOW));
        set!("tcr_el1", tcr);
        maintain!("tlbi vmalle1is");
        // The regime has 40 bits of physical address.
        let next = LOW + self.granule.page();
        self.low.map(next, 3, 1 << 40, MEMORY);
        say!("a page behind the physical addresses: {}", load(next));
        self.low.set(LOW + block, 2, 1 << 40 | VALID | TABLE);
        say!("a table behind them: {}", load(LOW + block));
        self.low.set(LOW + block, 2, 0);
        maintain!("tlbi vmalle1is");
        self.low.set(next, 3, page | MEMORY);
        say!("level 3 without its page bit: {}", load(next));
        self.low.set(next, 3, 0);
        self.low
            .map(LOW + block, 2, page & !(block - 1), MEMORY & !ACCESSED);
        say!(
            "a block not accessed yet: {} at el0 {}",
            load(LOW + block),
            el0(LOAD, LOW + block)
        );
        self.low.set(LOW + block, 2, 0);
        self.low.map(next, 3, page, (MEMORY | USER) & !ACCESSED);
        say!(
            "a page not accessed yet: {} at el0 {}",
            load(next),
            el0(LOAD, next)
        );
        // An entry without the flag is never kept, so no TLBI is needed.
        self.low.map(next, 3, page, MEMORY | USER);
        say!("  and with its flag: {}", load(next));
        self.low.set(next, 3, 0);
        self.low.set(LOW, 3, 0);
        maintain!("tlbi vmalle1is");
    }

    /// Accesses over the end of a page: which address does the fault name?
    fn crossing(&self) {
        let size = self.granule.page();
        let pages = fresh(4);
        let edge = LOW + size;
        for (what, first, second) in [
            ("both", MEMORY | USER, MEMORY | USER),
            ("the second missing", MEMORY | USER, 0),
            ("the first missing", 0, MEMORY | USER),
            (
                "the second read-only",
                MEMORY | USER,
                MEMORY | USER | READ_ONLY,
            ),
            ("the second the kernel's", MEMORY | USER, MEMORY),
        ] {
            for (va, bits, at) in [(LOW, first, pages), (edge, second, pages + size)] {
                self.low.set(va, 3, 0);
                maintain!("tlbi vaae1is", va >> 12);
                if bits != 0 {
                    self.low.map(va, 3, at, bits);
                }
            }
            say!("over the edge, {what}:");
            let tell = |name: &str, came: Came| {
                let far = came.0.map_or(0, |frame| frame.far.wrapping_sub(edge));
                say!("  {name}: {came} far edge {:+}", far as i64);
            };
            tell("ldr x at -4", Came(probe!("ldr x1, [x0]", edge - 4)));
            tell("str x at -4", Came(probe!("str xzr, [x0]", edge - 4)));
            tell("ldrh at -1", Came(probe!("ldrh w1, [x0]", edge - 1)));
            tell("ldp x at -8", Came(probe!("ldp x1, x2, [x0]", edge - 8)));
            tell("ldp x at -12", Came(probe!("ldp x1, x2, [x0]", edge - 12)));
            tell("stp x at -8", Came(probe!("stp xzr, xzr, [x0]", edge - 8)));
            tell("ldr x at -4, el0", el0(LOAD, edge - 4));
            tell("str x at -4, el0", el0(STORE, edge - 4));
        }
        self.low.set(LOW, 3, 0);
        self.low.set(edge, 3, 0);
        maintain!("tlbi vmalle1is");
    }

    /// Faults of instructions that are no plain load or store: whether each counts as a write.
    fn by_instruction(&self) {
        let (page, missing) = (fresh(1), LOW + self.granule.page());
        let sctlr = read!("sctlr_el1");
        // DZE, UCI: EL0 may do cache maintenance.
        set!("sctlr_el1", sctlr | 1 << 14 | 1 << 26);
        self.low.map(LOW, 3, page, MEMORY | USER | READ_ONLY);
        // A place that both levels may write, for the first half of a pair.
        let fine = CODE + 2 * self.granule.page();
        self.low.map(fine, 3, fresh(1), MEMORY | USER);
        for (at, (name, _)) in (CODE..).step_by(16).zip(WORDS) {
            say!("{name}:");
            for (what, va) in [("missing", missing), ("read-only", LOW)] {
                let mut frame = user(at, va + 64, 1);
                frame.x[3] = fine;
                enter(&mut frame);
                let came = Came((frame.class() != SVC).then_some(frame));
                let far = |came: &Came| came.0.map_or(0, |frame| frame.far.wrapping_sub(va));
                say!("  {what}: el0 {came} far +{:x}", far(&came));
                let x0 = va + 64;
                forget();
                // SAFETY: the code is this program's and touches only its pages and the scratch
                // registers.
                unsafe {
                    asm!("blr x9", in("x9") at + 1024, inout("x0") x0 => _, inout("x1") 1_u64 => _,
                        inout("x3") fine => _, clobber_abi("C"))
                };
                let came = Came(seen());
                say!("  {what}: el1 {came} far +{:x}", far(&came));
            }
        }
        set!("sctlr_el1", sctlr);
        self.low.set(LOW, 3, 0);
        self.low.set(fine, 3, 0);
        maintain!("tlbi vmalle1is");
    }

    /// `eret` to addresses that are none, or have a tag.
    fn returns(&self) {
        let page = fresh(1);
        mark(page, u64::from(SVC_DONE));
        mark(page + 8, u64::from(RET));
        maintain!("ic ialluis");
        self.low.map(LOW, 3, page, MEMORY | USER);
        let (tcr, tagged) = (read!("tcr_el1"), LOW | 0xab << 56);
        // TBI0, and TBID0, which leaves the tag to data alone.
        for (what, bits) in [
            ("no tags", 0),
            ("tags", 1 << 37),
            ("tags on data", 1 << 37 | 1 << 51),
        ] {
            set!("tcr_el1", tcr | bits);
            maintain!("tlbi vmalle1is");
            for (to, va) in [("there", tagged), ("missing", tagged + self.granule.page())] {
                let mut frame = user(va, 0, 0);
                enter(&mut frame);
                say!(
                    "{what}, eret to {to}: esr {:08x} elr {:x}",
                    frame.esr,
                    frame.elr
                );
                if frame.class() != SVC {
                    say!("  far {:x}", frame.far);
                }
            }
        }
        set!("tcr_el1", tcr);
        maintain!("tlbi vmalle1is");
        for (what, pc) in [
            ("a good address", LOW),
            ("a misaligned one", LOW + 2),
            ("a missing one", LOW + self.granule.page()),
        ] {
            let mut frame = user(pc, 0, 0);
            enter(&mut frame);
            say!(
                "eret to el0 at {what}: esr {:08x} spsr {:x} elr {:x}",
                frame.esr,
                frame.spsr,
                frame.elr
            );
            forget();
            // To EL2, which is none: the exception comes at the target, still at EL1, and the handler
            // goes on at x30.
            // SAFETY: comes back behind the block.
            unsafe {
                asm!("msr elr_el1, {pc}", "msr spsr_el1, {spsr}", "adr x30, 2f", "isb", "eret", "2:",
                    pc = in(reg) pc, spsr = in(reg) 0x3c9_u64, out("x30") _)
            };
            if let Some(frame) = seen() {
                say!(
                    "eret to el2 at {what}: esr {:08x} spsr {:x} elr {:x}",
                    frame.esr,
                    frame.spsr,
                    frame.elr
                );
            }
        }
        self.low.set(LOW, 3, 0);
        maintain!("tlbi vmalle1is");
    }

    /// Memory types: what alignment each asks for.
    fn kinds(&self) {
        let page = fresh(1);
        for (what, kind) in [
            ("normal", MEMORY),
            ("not cached", VALID | UNCACHED | ACCESSED),
            ("device", VALID | DEVICE | ACCESSED),
        ] {
            self.low.map(LOW, 3, page, kind | USER);
            say!(
                "{what}: ldr {} {} str {}",
                load(LOW + 8),
                load(LOW + 9),
                store(LOW + 10)
            );
            say!("  ldp x {}", Came(probe!("ldp x1, x2, [x0]", LOW + 24)));
            say!(
                "  ldp x at 4 {}",
                Came(probe!("ldp x1, x2, [x0]", LOW + 28))
            );
            say!("  el0 ldr {} {}", el0(LOAD, LOW + 8), el0(LOAD, LOW + 9));
            say!("  dc zva {}", Came(probe!("dc zva, x0", LOW + 64)));
            say!("  dc civac {}", Came(probe!("dc civac, x0", LOW + 65)));
            asks_for(LOW + 64);
            self.low.set(LOW, 3, 0);
            maintain!("tlbi vaae1is", LOW >> 12);
        }
        // A register of a device, and a page that is missing.
        asks_for(HIGH + bare::GICD);
        asks_for(LOW);
        let sctlr = read!("sctlr_el1");
        set!("sctlr_el1", sctlr | 2);
        self.low.map(LOW, 3, page, MEMORY | USER);
        say!(
            "checked: ldr {} {} ldp at 8 {}",
            load(LOW + 8),
            load(LOW + 9),
            Came(probe!("ldp x1, x2, [x0]", LOW + 24))
        );
        say!("  el0 ldr {}", el0(LOAD, LOW + 9));
        set!("sctlr_el1", sctlr);
        say!("  ldar {}", Came(probe!("ldar x1, [x0]", LOW + 24)));
        say!("  ldxr at 4 {}", Came(probe!("ldxr x1, [x0]", LOW + 28)));
        say!(
            "  ldar over 16 bytes {}",
            Came(probe!("ldar x1, [x0]", LOW + 28))
        );
        self.low.set(LOW, 3, 0);
        maintain!("tlbi vaae1is", LOW >> 12);
        // Cache operations need a mapping too, and count as writes or not.
        say!("nothing there: dc zva {}", Came(probe!("dc zva, x0", LOW)));
        say!(
            "  dc cvau {} dc civac {}",
            Came(probe!("dc cvau, x0", LOW)),
            Came(probe!("dc civac, x0", LOW))
        );
        say!(
            "  dc ivac {} ic ivau {}",
            Came(probe!("dc ivac, x0", LOW)),
            Came(probe!("ic ivau, x0", LOW))
        );
    }

    /// Each TLBI, after which the change before it is seen.
    fn changes(&self) {
        let (a, b) = (fresh(1), fresh(1));
        mark(a, 0xa);
        mark(b, 0xb);
        let page = LOW >> 12;
        macro_rules! each {
            ($va:expr; $($what:literal $argument:expr),*) => { $(
                let va: u64 = $va;
                let bits = if va == LOW { MEMORY | NOT_GLOBAL } else { MEMORY };
                self.half(va).map(va, 3, a, bits);
                let before = read_through(va);
                self.half(va).set(va, 3, 0);
                maintain!($what, $argument);
                let between = load(va);
                self.half(va).map(va, 3, b, bits);
                let after = read_through(va);
                self.half(va).set(va, 3, 0);
                maintain!("tlbi vmalle1is");
                say!(concat!($what, ": {:x} {} {:x}"), before, between, after);
            )* };
        }
        // The root is used with ASID 0.
        each!(LOW; "tlbi vae1" page, "tlbi vaae1" page, "tlbi vale1" page, "tlbi vaale1" page, "tlbi aside1" 0,
            "tlbi vae1is" page, "tlbi vaae1is" page, "tlbi vale1is" page, "tlbi vaale1is" page, "tlbi aside1is" 0);
        let higher = HIGHER >> 12 & 0xfff_ffff_ffff;
        each!(HIGHER; "tlbi vae1" higher, "tlbi vaale1is" higher);
        self.high.map(HIGHER, 3, a, MEMORY);
        read_through(HIGHER);
        self.high.set(HIGHER, 3, 0);
        maintain!("tlbi vmalle1");
        say!("tlbi vmalle1: {}", load(HIGHER));

        // Less rights, then more.
        self.low.map(LOW, 3, a, MEMORY | USER);
        let before = (store(LOW), el0(STORE, LOW));
        self.low.map(LOW, 3, a, MEMORY | USER | READ_ONLY);
        maintain!("tlbi vale1is", page);
        say!(
            "read-only: {} {}, then {} {}",
            before.0,
            before.1,
            store(LOW),
            el0(STORE, LOW)
        );
        self.low.map(LOW, 3, a, MEMORY | USER);
        maintain!("tlbi vale1is", page);
        say!("  writable again: {} {}", store(LOW), el0(STORE, LOW));

        // A table's end: the last level goes, then a block takes the place of its table.
        let block = self.granule.entry(2);
        self.low.set(LOW, 2, 0);
        maintain!("tlbi vae1is", page);
        say!("a table gone: {}", load(LOW));
        let whole = fresh(block >> 14);
        mark(whole + 4 * self.granule.page(), 0xc);
        self.low.map(LOW, 2, whole, MEMORY);
        say!(
            "  a block instead: {:x}",
            read_through(LOW + 4 * self.granule.page())
        );
        self.low.set(LOW, 2, 0);
        maintain!("tlbi vae1is", (LOW + block / 2) >> 12);
        say!(
            "  gone by an address in it: {}",
            load(LOW + 4 * self.granule.page())
        );

        // Missing entries are never kept: a new one needs no TLBI.
        let mut good = true;
        for n in 0..64 {
            let va = LOW + n * self.granule.page();
            good &= load(va).0.is_some();
            self.low.map(va, 3, if n % 2 == 0 { a } else { b }, MEMORY);
            mark(b, 0xb);
            good &= load(va).0.is_none();
        }
        say!("64 new pages, each missing before: {good}");
        for n in 0..64 {
            self.low.set(LOW + n * self.granule.page(), 3, 0);
        }
        maintain!("tlbi vmalle1is");
    }

    /// Two address spaces by their ASID, with one global page.
    fn address_spaces(&self) {
        let (a, b, both) = (fresh(1), fresh(1), fresh(1));
        mark(a, 0xa);
        mark(b, 0xb);
        mark(both, 0xc);
        let spaces = [Tables::new(self.granule), Tables::new(self.granule)];
        let shared = LOW + self.granule.page();
        for (space, page) in spaces.iter().zip([a, b]) {
            space.map(LOW, 3, page, MEMORY | USER | NOT_GLOBAL);
            space.map(shared, 3, both, MEMORY | USER);
        }
        let go = |n: usize| set!("ttbr0_el1", (n as u64 + 1) << 48 | spaces[n].root);
        for _ in 0..3 {
            for n in [0, 1] {
                go(n);
                say!(
                    "space {n}: {:x} {:x}",
                    read_through(LOW),
                    read_through(shared)
                );
            }
        }
        // The first space's page goes while the second is in use.
        spaces[0].set(LOW, 3, 0);
        maintain!("tlbi vae1is", 1 << 48 | LOW >> 12);
        say!("space 1 still: {:x}", read_through(LOW));
        go(0);
        say!("space 0: {} {:x}", load(LOW), read_through(shared));
        spaces[0].map(LOW, 3, b, MEMORY | NOT_GLOBAL);
        say!("  another page: {:x}", read_through(LOW));
        // ASID 1 is given to the other space's tables.
        go(1);
        maintain!("tlbi aside1is", 1 << 48);
        set!("ttbr0_el1", 1 << 48 | spaces[1].root);
        mark(b, 0xd);
        say!("an asid used again: {:x}", read_through(LOW));
        // What is for all spaces goes with an address that another space names.
        go(0);
        read_through(shared);
        go(1);
        for space in &spaces {
            space.set(shared, 3, 0);
        }
        maintain!("tlbi vae1is", 2 << 48 | shared >> 12);
        say!("for all, gone: {:x}", read_through(shared));
        go(0);
        say!("  and in space 0: {:x}", read_through(shared));
        // The same with more blocks than a machine may keep count of, all of one place.
        let block = self.granule.entry(2);
        let own = a & !(block - 1);
        let good = (0..1100).filter(|n| {
            let at = 0x30_0000_0000 + n * block;
            let map = || spaces[0].map(at, 2, own, MEMORY | USER | READ_ONLY);
            go(0);
            map();
            let there = read_through(at);
            go(1);
            spaces[0].set(at, 2, 0);
            maintain!("tlbi vae1is", 2 << 48 | at >> 12);
            go(0);
            let gone = read_through(at);
            map();
            there != u64::MAX && gone == u64::MAX && read_through(at) == there
        });
        say!("blocks for all, gone: {} of 1100", good.count());
        // And as many of one space alone in the high half, which another space has never seen when they go.
        let good = (0..1100).filter(|n| {
            let at = HIGH + 0x30_0000_0000 + n * block;
            go(0);
            self.high.map(at, 2, own, MEMORY | NOT_GLOBAL | READ_ONLY);
            let there = read_through(at);
            self.high.set(at, 2, 0);
            go(1);
            there != u64::MAX && read_through(at) == u64::MAX
        });
        say!("blocks for one, not seen: {} of 1100", good.count());
        maintain!("tlbi vmalle1is");
        // Near the end of the low half.
        go(0);
        let far = match self.granule {
            Granule::K4 => 0x7f_0000_0000,
            Granule::K16 => 0x7f00_0000_0000,
        };
        spaces[0].map(far, 3, a, MEMORY | USER | NOT_GLOBAL);
        let before = read_through(far);
        spaces[0].set(far, 3, 0);
        maintain!("tlbi vae1is", 1 << 48 | far >> 12);
        spaces[0].map(far, 3, both, MEMORY | USER | NOT_GLOBAL);
        say!("far up: {before:x}, then {:x}", read_through(far));
        use_low(self.low.root);
    }

    /// AT, which walks without an access.
    fn translate(&self) {
        let page = fresh(1);
        for (what, bits) in [
            ("missing", 0),
            ("kernel", MEMORY),
            ("kernel read-only", MEMORY | READ_ONLY),
            ("user", MEMORY | USER),
            ("user read-only", MEMORY | USER | READ_ONLY),
            ("not accessed yet", (MEMORY | USER) & !ACCESSED),
            ("device", VALID | DEVICE | ACCESSED | USER),
            ("not cached", VALID | UNCACHED | ACCESSED | USER),
        ] {
            self.low.set(LOW, 3, 0);
            maintain!("tlbi vaae1is", LOW >> 12);
            if bits != 0 {
                self.low.map(LOW, 3, page, bits);
            }
            macro_rules! at {
                ($($op:literal)*) => { $({
                    let none = probe!(concat!("at ", $op, ", x0"), LOW + 0x123).is_none();
                    let par = read!("par_el1");
                    let page = if par & 1 == 0 { page } else { 0 };
                    say!(concat!("  at ", $op, ": {:016x}, {}"), par ^ page, none);
                })* };
            }
            say!("{what}:");
            at!("s1e1r" "s1e1w" "s1e0r" "s1e0w");
            set!("s3_0_c4_c2_3", 1 << 22);
            // With PAN as PSTATE has it: S1E1RP and S1E1WP.
            for write in [false, true] {
                let none = if write {
                    probe!("sys #0, c7, c9, #1, x0", LOW).is_none()
                } else {
                    probe!("sys #0, c7, c9, #0, x0", LOW).is_none()
                };
                let par = read!("par_el1");
                let page = if par & 1 == 0 { page } else { 0 };
                say!("  with pan, write {write}: {:016x}, {none}", par ^ page);
            }
            set!("s3_0_c4_c2_3", 0);
        }
    }

    /// Code in a page that can be written, which runs until SCTLR_EL1.WXN is set, and then not.
    fn strict(&self) {
        say!("code while pages that can be written cannot be executed:");
        let (page, own) = (fresh(1), fresh(1));
        // `mov w0, #1`.
        mark(page, u64::from(RET) << 32 | 0x5280_0020);
        let len = &raw const strict_end as usize - &raw const strict_code as usize;
        // SAFETY: from this file to a page of the program's own.
        unsafe { reach::<u8>(own).copy_from_nonoverlapping(&raw const strict_code, len) };
        self.high.map(HIGHER, 3, page, MEMORY);
        self.high
            .map(HIGHER + (1 << 14), 3, page, MEMORY | READ_ONLY);
        self.high
            .map(HIGHER + (2 << 14), 3, own, MEMORY | READ_ONLY);
        maintain!("tlbi vmalle1is");
        maintain!("ic ialluis");
        for (what, va) in [
            ("written or run", HIGHER),
            ("only read or run", HIGHER + (1 << 14)),
        ] {
            let [before, after] = [(); 2].map(|()| {
                let plain = plainly(va);
                let (strict, esr) = through(HIGHER + (2 << 14), va);
                (plain, strict, esr)
            });
            for (plain, strict, esr) in [before, after] {
                say!("  {what}: {plain}, and with WXN {strict}, {esr:08x}");
            }
        }
    }

    /// Branches and returns to an address with a tag: TCR_EL1.TBI says that data may be reached by one, and
    /// TBID that code may not. macOS sets both, Linux only the first.
    fn tagged_code(&self) {
        say!("code at an address with a tag:");
        let page = fresh(1);
        // `br x0`, and further on `adr x1, .`, `svc #0xfff`; `adr x0, .`, `ret`.
        mark(page, 0xd61f_0000);
        mark(page + 16, u64::from(SVC_DONE) << 32 | 0x1000_0001);
        mark(page + 32, u64::from(RET) << 32 | 0x1000_0000);
        self.low.map(LOW, 3, page, MEMORY | USER | READ_ONLY);
        self.high.map(HIGHER, 3, page, MEMORY | READ_ONLY);
        maintain!("tlbi vmalle1is");
        maintain!("ic ialluis");
        let tcr = read!("tcr_el1");
        for (tbi, tbid) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            set!("tcr_el1", tcr | (tbi * (3 << 37)) | (tbid * (3 << 51)));
            maintain!("tlbi vmalle1");
            say!("  tbi {tbi}, tbid {tbid}:");
            for tag in [0, 0x5a << 56, 0x80 << 56] {
                let to = (LOW + 16) | tag;
                for (what, mut frame) in [("br", user(LOW, to, 0)), ("eret", user(to, 0, 0))] {
                    enter(&mut frame);
                    let far = if frame.class() == SVC { 0 } else { frame.far };
                    let Frame { esr, elr, x, .. } = frame;
                    say!(
                        "    {what} {to:x}: {esr:08x}, at {elr:x}, for {far:x}, x1 {:x}",
                        x[1]
                    );
                }
                let to = (HIGHER + 32) ^ tag;
                forget();
                let x0 = plainly(to);
                match seen() {
                    None => say!("    blr {to:x}: at {x0:x}"),
                    Some(Frame { esr, elr, far, .. }) => {
                        say!("    blr {to:x}: {esr:08x}, at {elr:x}, for {far:x}");
                    }
                }
            }
        }
        set!("tcr_el1", tcr);
        maintain!("tlbi vmalle1");
    }
}

/// What the code at an address gives.
fn plainly(code: u64) -> u64 {
    let value;
    // SAFETY: it writes x0 alone.
    unsafe { asm!("blr {code}", code = in(reg) code, inout("x0") 0u64 => value, clobber_abi("C")) };
    value
}

/// The same by the copy of `strict_code` at `by`, and ESR_EL1.
fn through(by: u64, code: u64) -> (u64, u64) {
    let (value, esr);
    // SAFETY: it leaves the vectors and SCTLR_EL1 as they were, and writes no other registers.
    unsafe {
        asm!("blr {by}", by = in(reg) by, in("x3") by, in("x6") code, out("x0") value, out("x9") esr,
            clobber_abi("C"))
    };
    (value, esr)
}

// Calls the code at x6 with SCTLR_EL1.WXN set, and gives its x0, and in x9 the ESR_EL1 of an exception that
// came instead. It is copied to a page of its own that cannot be written, x3, with its vectors, as
// everything else here can be written.
global_asm!(
    ".pushsection .text.strict, \"ax\"",
    "strict_code:",
    "mrs x4, vbar_el1",
    "mov x5, x30",
    "mrs x7, sctlr_el1",
    "orr x2, x7, #1 << 19",
    "msr vbar_el1, x3",
    "msr sctlr_el1, x2",
    "isb",
    "tlbi vmalle1",
    "dsb nsh",
    "isb",
    "mov x0, #0",
    "mov x9, #0",
    "blr x6",
    "msr sctlr_el1, x7",
    "isb",
    "tlbi vmalle1",
    "dsb nsh",
    "isb",
    "msr vbar_el1, x4",
    "isb",
    "ret x5",
    // An exception at EL1 with a stack pointer of its own.
    ".skip 0x200 - (. - strict_code)",
    "mrs x9, esr_el1",
    "msr elr_el1, x30",
    "eret",
    "strict_end:",
    ".popsection",
);
unsafe extern "C" {
    static strict_code: u8;
    static strict_end: u8;
}

/// A number to find in the file itself.
static WORDS_AT: u64 = 0x5ca1_ab1e;
