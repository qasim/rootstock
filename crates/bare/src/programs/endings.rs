//! Many short programs that start and end on four vCPUs, as in a system that boots.
//!
//! All have the same addresses, with other code there. A program's own pages are not global, and the pages of its region
//! are, which it shares with others. What one that ends gives back is taken first by whoever starts the next, above all
//! frames: what was code is a table then, or the other way round. There are fewer ASIDs than programs, so two on two
//! vCPUs may have the same one, and a vCPU that goes from one to the other drops it for itself.
//!
//! A program has two threads. Each calls through the program's own pages and its region's by turns, [`DEPTH`] calls deep,
//! and there makes a system call. The kernel then has it go on, puts another in its place, changes a page, or ends the
//! program in the middle of all these calls, while the other thread runs. A timer does the same to a thread at any
//! instruction, but for changes. A thread goes on wherever a vCPU takes it up.
//!
//! Each call works on what came with the call before: a number, the flags, a vector register and the stack. The kernel
//! knows every page's two constants, and so what the number is to be at each system call, if no page changed since the
//! last. All other registers are to be what they were. A frame that is given back has calls of its own where its code
//! was: nobody is to run them.
//!
//! The order of `TLBI`s, barriers and frames given back is that of macOS's kernel.
use core::arch::asm;
use core::array::from_fn;
use core::hint::spin_loop;
use core::sync::atomic::{AtomicU64, Ordering::SeqCst};

use super::regions::{Lock, Random};
use crate::cpu::{Frame, SVC, enter};
use crate::gic::{self, VIRTUAL, acknowledge, end};
use crate::mmu::{
    Granule, MEMORY, NOT_GLOBAL, READ_ONLY, TABLE, USER, UXN, VALID, WIDE, climb, fresh, reach,
    use_low,
};
use crate::programs::{EFFORT, each_took, now};
use crate::psci::cpu_off;

const CPUS: usize = bare::RACERS;
/// System calls on each vCPU in each part.
const CALLS: u64 = 4000;
/// How many programs there are at any time.
const COUNT: usize = 12;
const REGIONS: usize = 3;
/// A program's pages of code, and those of its region. Each of the program's own functions but the last page's begins at
/// the end of a page, whose last word is the call, and goes on in the next one: so that page may be another by the time
/// that the call returns.
const OWN: usize = SHARED + 1;
const SHARED: usize = 6;
const DEPTH: usize = 2 * SHARED;
/// Fewer than programs.
const ASIDS: usize = 4;
const THREADS: usize = 2;
const POOL: usize = COUNT * (OWN + THREADS + 3) + REGIONS * (SHARED + 1) + 8;
/// So many faults in a row at an address whose entry is there are too many, and so many interrupts without a system call.
const PATIENCE: u32 = 200;

const PAGE: u64 = 1 << 14;
/// What a table of the last level is for.
const PART: u64 = 1 << 25;
/// A program's own pages, and one part further on its region's.
const LOW: u64 = 0x10_0000_0000;
/// The first page of its stacks.
const STACK: usize = 100;
/// Bits for what a program's tables may leave out until it is met: its pages of code, its stacks, and its region.
const STACKS: usize = OWN;
const REGION: usize = OWN + THREADS;
const ALL: u32 = (1 << (REGION + 1)) - 1;
/// Where in a page its function is, and in the first one the loop that calls that.
const CODE: u64 = 0x1040;
/// The words of a function up to its call, and how far it begins before the end of a page if the call ends that.
const HEAD: usize = 10;
const END: u64 = PAGE - 4 * HEAD as u64;
const LOOP: u64 = 0x2000;
/// What each function multiplies the number with, in `x8`.
const FACTOR: u64 = 0x9e37_79b9_7f4a_7c15;
/// The system call of the innermost function.
const HERE: u64 = 1;
/// That of the code in frames that were given back.
const GONE: u32 = 2;
/// The vector of an interrupt at EL0.
const IRQ: u64 = 0x480;
const FETCH_EL0: u64 = 0x20;
const DATA_EL0: u64 = 0x24;

/// Function `n`'s address: the program's own pages and its region's by turns.
fn address(n: usize) -> u64 {
    let at = if n.is_multiple_of(2) {
        END
    } else {
        PART + CODE
    };
    LOW + PAGE * (n as u64 / 2) + at
}

/// What a page's code adds on the way in and on the way out, and the form of its call.
#[derive(Clone, Copy)]
struct Kind {
    adds: [u16; 2],
    by_register: bool,
}
const NO_KIND: Kind = Kind {
    adds: [0; 2],
    by_register: false,
};

impl Kind {
    fn another(random: &mut Random) -> Kind {
        Kind {
            adds: [0; 2].map(|_| random.below(1 << 16) as u16),
            by_register: random.below(2) == 0,
        }
    }
}

/// The instructions of a function.
const LEN: usize = 18;

/// The first part of a function, with its call.
fn head(n: usize, kind: Kind) -> [u32; HEAD] {
    let next = if n + 1 == DEPTH {
        let svc = 0xd400_0001 | (HERE as u32) << 5;
        [NOP, NOP, NOP, svc]
    } else {
        let to = address(n + 1);
        let half = |at: u32| ((to >> (16 * at)) as u32 & 0xffff) << 5;
        // The same three words before both calls: a thread may have stopped among them when the page changes.
        [
            0xd280_0010 | half(0), // mov x16, #to
            0xf2a0_0010 | half(1),
            0xf2c0_0010 | half(2),
            if kind.by_register {
                0xd63f_0200 // blr x16
            } else {
                call(address(n) + 4 * (HEAD as u64 - 1), to)
            },
        ]
    };
    let [a, b] = add(kind.adds[0]);
    [
        0x9a1f_0000, // adc x0, x0, xzr
        0xf81f_0ffe, // str x30, [sp, #-16]!
        a,
        b,
        0x9e67_0000 | n as u32, // fmov dN, x0
        0xab00_001f,            // cmn x0, x0
        next[0],
        next[1],
        next[2],
        next[3],
    ]
}

/// The rest of it.
fn tail(n: usize, kind: Kind) -> [u32; LEN - HEAD] {
    let [c, d] = add(kind.adds[1]);
    [
        0x9a1f_0000, // adc x0, x0, xzr
        c,
        d,
        0x9e66_000a | (n as u32) << 5, // fmov x10, dN
        0xca0a_0000,                   // eor x0, x0, x10
        0xf841_07fe,                   // ldr x30, [sp], #16
        0xab00_001f,                   // cmn x0, x0
        0xd65f_03c0,                   // ret
    ]
}

const NOP: u32 = 0xd503_201f;
/// `mov x9, #value; madd x0, x0, x8, x9`.
fn add(value: u16) -> [u32; 2] {
    [0xd280_0009 | u32::from(value) << 5, 0x9b08_2400]
}
fn call(from: u64, to: u64) -> u32 {
    0x9400_0000 | (to.wrapping_sub(from) / 4) as u32 & 0x3ff_ffff
}

/// Writes a page of a region to a frame that nobody runs, as ARM asks for.
fn write_shared(frame: u64, part: usize, kind: Kind) {
    write_words(frame + CODE, &head(2 * part + 1, kind));
    write_words(frame + CODE + 4 * HEAD as u64, &tail(2 * part + 1, kind));
}

/// The same with a page of a program's own: the end of one function, and where the next one begins.
fn write_own(frame: u64, part: usize, kind: Kind) {
    if part > 0 {
        write_words(frame, &tail(2 * (part - 1), kind));
    } else {
        // cmn x0, x0; bl; adc x0, x0, xzr; b
        let bl = call(LOW + LOOP + 4, address(0));
        write_words(frame + LOOP, &[0xab00_001f, bl, 0x9a1f_0000, 0x17ff_fffd]);
    }
    if part < SHARED {
        write_words(frame + END, &head(2 * part, kind));
    }
}

fn write_words(at: u64, words: &[u32]) {
    let lines = (at & !63..at + 4 * words.len() as u64).step_by(64);
    for (at, word) in (at..).step_by(4).zip(words) {
        // SAFETY: a frame of ours.
        unsafe { reach::<u32>(at).write_volatile(*word) };
    }
    for line in lines.clone() {
        maintain!("dc cvau", reach::<u8>(line) as u64);
    }
    for line in lines {
        maintain!("ic ivau", reach::<u8>(line) as u64);
    }
}

fn put(table: u64, index: usize, entry: u64) {
    // SAFETY: an entry of a table of ours.
    unsafe { reach::<u64>(table + 8 * index as u64).write_volatile(entry) };
}

/// Where an entry of `table`, all zero before, is to lead.
fn index(va: u64, level: u32) -> usize {
    (va / Granule::K16.entry(level) % (PAGE / 8)) as usize
}

/// After entries where there were none. Whoever does not see them yet faults, and comes here again.
fn written() {
    // SAFETY: only waits.
    unsafe { asm!("dmb ish", "isb") };
}

/// Drops something from the TLB behind changes of entries that were there: `ish` for all vCPUs, `nsh` for this one.
macro_rules! drop_all {
    ($what:literal, $x:expr) => {
        // SAFETY: drops what CPUs remember of tables, which changes no contents.
        unsafe {
            asm!(".arch_extension tlb-rmi", "dsb ishst", concat!("tlbi ", $what, ", {x}"), "dsb ish", "isb",
                x = in(reg) { let x: u64 = $x; x })
        }
    };
}
macro_rules! drop_here {
    ($what:literal, $x:expr) => {
        // SAFETY: as above.
        unsafe {
            asm!(".arch_extension tlb-rmi", "dsb nshst", concat!("tlbi ", $what, ", {x}"), "dsb nsh", "isb",
                x = in(reg) { let x: u64 = $x; x })
        }
    };
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Free,
    Alive,
    /// Over. Its threads that are still on a vCPU fault, or are stopped there.
    Ending,
    /// Its pages are gone.
    Bare,
    /// Its tables are other things now, but no vCPU has dropped its ASID.
    Named,
}

#[derive(Clone, Copy)]
struct Thread {
    is_running: bool,
    /// It has stopped at a system call, not in between.
    is_at_call: bool,
    frame: Frame,
    vectors: [u64; DEPTH],
    /// What the number was at the last system call, or at the start, and those that the calls keep.
    number: u64,
    kept: [u64; DEPTH],
    is_new: bool,
    /// What the other registers hold.
    token: u64,
    /// The program's changes that its calls since then have seen.
    changes: u64,
    /// Those before the last exception. A CPU may run what it has fetched before a change until the next one.
    known: u64,
    /// Faults at an entry that was there, and interrupts, since the last system call.
    vain: u32,
}
const NO_THREAD: Thread = Thread {
    is_running: false,
    is_at_call: false,
    frame: Frame {
        x: [0; 31],
        sp: 0,
        elr: 0,
        spsr: 0,
        esr: 0,
        far: 0,
        vector: 0,
        state: 0,
    },
    vectors: [0; DEPTH],
    number: 0,
    kept: [0; DEPTH],
    is_new: false,
    token: 0,
    changes: 0,
    known: 0,
    vain: 0,
};

#[derive(Clone, Copy)]
struct Program {
    state: State,
    asid: u64,
    /// Which of the programs with this ASID it is: no two have the same one, ever.
    turn: u64,
    region: usize,
    /// The tables of level 1, 2 and 3.
    tables: [u64; 3],
    /// Those of its code, and of its stacks.
    frames: [u64; OWN + THREADS],
    kinds: [Kind; OWN],
    /// What its tables leave out, a bit for each.
    absent: u32,
    /// The pages of code that EL0 may write.
    writable: u32,
    changes: u64,
    threads: [Thread; THREADS],
}
const NO_PROGRAM: Program = Program {
    state: State::Free,
    asid: 0,
    turn: 0,
    region: 0,
    tables: [0; 3],
    frames: [0; OWN + THREADS],
    kinds: [NO_KIND; OWN],
    absent: 0,
    writable: 0,
    changes: 0,
    threads: [NO_THREAD; THREADS],
};

#[derive(Clone, Copy)]
struct Region {
    table: u64,
    frames: [u64; SHARED],
    kinds: [Kind; SHARED],
    /// Programs, and vCPUs that were in one of its programs last.
    users: usize,
}

struct System {
    programs: [Program; COUNT],
    regions: [Region; REGIONS],
    pool: [u64; POOL],
    free: usize,
    /// How many programs there were.
    turns: u64,
}

static SYSTEM: Lock<System> = Lock::new(System {
    programs: [NO_PROGRAM; COUNT],
    regions: [Region {
        table: 0,
        frames: [0; SHARED],
        kinds: [NO_KIND; SHARED],
        users: 0,
    }; REGIONS],
    pool: [0; POOL],
    free: 0,
    turns: 0,
});
static SEED: AtomicU64 = AtomicU64::new(0);
static EMPTY: AtomicU64 = AtomicU64::new(0);
static STEP: AtomicU64 = AtomicU64::new(0);
static LEFT: AtomicU64 = AtomicU64::new(0);
/// Wrong numbers, other registers that changed, and exceptions that nobody asked for.
static WRONG: AtomicU64 = AtomicU64::new(0);
static SPOILT: AtomicU64 = AtomicU64::new(0);
static ASTRAY: AtomicU64 = AtomicU64::new(0);
/// Threads that got nowhere.
static STUCK: AtomicU64 = AtomicU64::new(0);
/// Threads that ran on in a page that was no longer theirs, as they may until the next exception.
static LATE: AtomicU64 = AtomicU64::new(0);
/// System calls from a region that the program's own tables lead to nowhere: another program of the region has found it there,
/// and its global entries count for all.
static BORROWED: AtomicU64 = AtomicU64::new(0);
/// Numbers that were compared.
static SEEN: AtomicU64 = AtomicU64::new(0);
/// Programs that ended, pages that changed, regions made anew, interrupts, and changes of program.
static ENDED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);
static ANEW: AtomicU64 = AtomicU64::new(0);
static INTERRUPTS: AtomicU64 = AtomicU64::new(0);
static SWITCHES: AtomicU64 = AtomicU64::new(0);

/// What may happen at a system call.
const WHAT: [&str; 5] = [
    "programs that take turns",
    "programs that end",
    "pages that change",
    "regions made anew",
    "all of these",
];

impl System {
    fn take(&mut self) -> u64 {
        self.free -= 1;
        self.pool[self.free]
    }

    /// Nobody reaches this frame any more. Whoever runs what was its code says so.
    fn give(&mut self, frame: u64) {
        let svc = 0xd400_0001 | GONE << 5;
        let (tail, head) = (0..4 * (LEN - HEAD) as u64, END..PAGE);
        let others = (CODE..CODE + 4 * LEN as u64).chain(LOOP..LOOP + 16);
        for at in tail.chain(others).chain(head).step_by(4) {
            // SAFETY: a frame of ours.
            unsafe { reach::<u32>(frame + at).write_volatile(svc) };
        }
        self.pool[self.free] = frame;
        self.free += 1;
    }

    /// A frame for a table, all zero.
    fn take_table(&mut self) -> u64 {
        let frame = self.take();
        // SAFETY: a frame that nobody has.
        unsafe { reach::<u8>(frame).write_bytes(0, PAGE as usize) };
        frame
    }

    /// Has a region's code be other code, in other frames. No vCPU has it, nor has had it without a `TLBI` of its
    /// own since: so this takes none.
    fn make_region(&mut self, region: usize, random: &mut Random) {
        let mut its = self.regions[region];
        if its.table != 0 {
            for frame in its.frames.into_iter().chain([its.table]) {
                self.give(frame);
            }
        }
        its.table = self.take_table();
        for part in 0..SHARED {
            its.frames[part] = self.take();
            its.kinds[part] = Kind::another(random);
            write_shared(its.frames[part], part, its.kinds[part]);
            put(
                its.table,
                part,
                its.frames[part] | MEMORY | USER | READ_ONLY | TABLE,
            );
        }
        // The frame was something else before, which no walk may find.
        crate::mmu::settle();
        self.regions[region] = its;
    }

    fn start(&mut self, number: usize, random: &mut Random) {
        let mut its = NO_PROGRAM;
        its.region = random.below(REGIONS);
        self.regions[its.region].users += 1;
        self.turns += 1;
        its.turn = self.turns;
        its.asid = 1 + random.below(ASIDS) as u64;
        its.tables = from_fn(|_| self.take_table());
        its.frames = from_fn(|_| self.take());
        its.kinds = from_fn(|_| Kind::another(random));
        for part in 0..OWN {
            write_own(its.frames[part], part, its.kinds[part]);
        }
        let [first, second, last] = its.tables;
        put(second, index(LOW, 2), last | VALID | TABLE);
        put(first, index(LOW, 1), second | VALID | TABLE);
        if WIDE {
            // The root has 48 bits above it. Its first entry stands for nothing that a program has, so it can be both levels.
            put(first, index(LOW, 0), first | VALID | TABLE);
        }
        its.absent = ALL;
        if random.below(2) == 0 {
            for part in 0..=REGION {
                self.fill(&mut its, part);
            }
        }
        crate::mmu::settle();
        for (n, thread) in its.threads.iter_mut().enumerate() {
            let token = random.0.rotate_left(17 * n as u32);
            thread.token = token;
            thread.number = token >> 7;
            thread.is_new = true;
            thread.is_at_call = true;
            thread.frame.x = from_fn(|n| token.rotate_left(n as u32));
            thread.frame.x[0] = thread.number;
            thread.frame.x[8] = FACTOR;
            thread.frame.sp = LOW + PAGE * (STACK + n + 1) as u64;
            thread.frame.elr = LOW + LOOP;
        }
        its.state = State::Alive;
        self.programs[number] = its;
    }

    /// Has a program's tables say what they left out.
    fn fill(&self, its: &mut Program, part: usize) {
        its.absent &= !(1 << part);
        match part {
            ..STACKS => put(its.tables[2], part, its.own(part)),
            STACKS..REGION => put(
                its.tables[2],
                STACK + part - STACKS,
                its.frames[part] | MEMORY | USER | TABLE | NOT_GLOBAL | UXN,
            ),
            _ => put(
                its.tables[1],
                index(LOW + PART, 2),
                self.regions[its.region].table | VALID | TABLE,
            ),
        }
    }

    /// A program is over, if it was not before.
    fn end(&mut self, number: usize) {
        let state = &mut self.programs[number].state;
        if *state == State::Alive {
            *state = State::Ending;
        }
    }

    /// The next step to a program's end, or to another one in its place.
    fn go_on(&mut self, number: usize, random: &mut Random) {
        let mut its = self.programs[number];
        let asid = its.asid << 48;
        match its.state {
            State::Alive => return,
            State::Free => {
                self.start(number, random);
                return;
            }
            State::Ending => {
                // Its threads may be running.
                let way = random.below(3);
                if way == 0 {
                    put(its.tables[1], index(LOW + PART, 2), 0);
                }
                let parts = || (0..OWN).chain(STACK..STACK + THREADS);
                for part in parts() {
                    put(its.tables[2], part, 0);
                }
                match way {
                    // The table goes as well.
                    0 => {
                        put(its.tables[1], index(LOW, 2), 0);
                        // From the first page to the last, and a little more: 128 pages.
                        drop_all!("rvae1is", 2 << 46 | 1 << 44 | 1 << 39 | LOW >> 14 | asid);
                    }
                    1 => drop_all!("rvale1is", 2 << 46 | 1 << 44 | 1 << 39 | LOW >> 14 | asid),
                    _ => {
                        for part in parts() {
                            drop_all!("vale1is", (LOW + PAGE * part as u64) >> 12 | asid);
                        }
                    }
                }
                for frame in its.frames {
                    self.give(frame);
                }
                its.state = State::Bare;
            }
            State::Bare => {
                if its.threads.iter().any(|thread| thread.is_running) {
                    return;
                }
                // From the root down, and only the ASID as a whole is dropped, later.
                put(its.tables[0], index(LOW, 0), 0);
                put(its.tables[0], index(LOW, 1), 0);
                // SAFETY: only waits.
                unsafe { asm!("dsb ishst") };
                for table in [its.tables[1], its.tables[2], its.tables[0]] {
                    self.give(table);
                }
                its.state = State::Named;
            }
            State::Named => {
                drop_all!("aside1is", asid);
                self.regions[its.region].users -= 1;
                its.state = State::Free;
                ENDED.fetch_add(1, SeqCst);
            }
        }
        self.programs[number] = its;
    }

    /// One of a program's own pages has other code from now on, for the most part in another frame.
    fn change(&mut self, number: usize, random: &mut Random) {
        let mut its = self.programs[number];
        let part = random.below(OWN);
        // The other thread may have ended it since this one was compared.
        if its.state != State::Alive || its.absent & 1 << part != 0 {
            return;
        }
        CHANGED.fetch_add(1, SeqCst);
        if random.below(4) == 0 {
            // The same frame with other rights, which is the only change with no time in between.
            its.writable ^= 1 << part;
            put(its.tables[2], part, its.own(part));
            drop_all!("vale1is", (LOW + PAGE * part as u64) >> 12 | its.asid << 48);
            self.programs[number] = its;
            return;
        }
        let kind = Kind::another(random);
        // The one that asks for it is not alone, but it is one of them.
        let is_alone = its
            .threads
            .iter()
            .filter(|thread| thread.is_running)
            .count()
            == 1;
        its.kinds[part] = kind;
        its.changes += 1;
        for thread in its.threads.iter_mut().filter(|thread| !thread.is_running) {
            thread.known = its.changes;
            if thread.is_at_call {
                thread.changes = its.changes;
            }
        }
        let old = its.frames[part];
        let way = random.below(8);
        if way == 0 && is_alone {
            // Through the kernel's own address, while the program's stays.
            write_own(old, part, kind);
            self.programs[number] = its;
            return;
        }
        its.frames[part] = self.take();
        write_own(its.frames[part], part, kind);
        put(its.tables[2], part, 0);
        let asid = its.asid << 48;
        let page = (LOW + PAGE * part as u64) >> 12;
        match way {
            1..4 => drop_all!("vale1is", page | asid),
            4 => drop_all!("vae1is", page | asid),
            5 => drop_all!("rvale1is", 2 << 46 | 1 << 44 | 1 << 39 | LOW >> 14 | asid),
            6 => drop_all!("aside1is", asid),
            _ => drop_all!("vaale1is", page),
        }
        // Only now, as ARM asks for. Or when it is missed.
        if random.below(2) == 0 {
            put(its.tables[2], part, its.own(part));
            written();
        } else {
            its.absent |= 1 << part;
        }
        self.give(old);
        if random.below(2) == 0 {
            // Another one is taken first.
            self.pool[..self.free].rotate_right(1);
        }
        self.programs[number] = its;
    }

    /// Some thread that is on no vCPU, of a program that is alive.
    fn next(&mut self, random: &mut Random) -> Option<(usize, usize)> {
        let count = COUNT * THREADS;
        let first = random.below(count);
        (0..count)
            .map(|n| ((first + n) % count / THREADS, (first + n) % count % THREADS))
            .find(|&(program, thread)| {
                let its = &self.programs[program];
                its.state == State::Alive && !its.threads[thread].is_running
            })
    }

    /// The number that a program is to have at its next system call, and what the calls keep for the way back.
    fn expected(&self, (number, thread): (usize, usize)) -> (u64, [u64; DEPTH]) {
        let program = &self.programs[number];
        let its = &program.threads[thread];
        let shared = &self.regions[program.region].kinds;
        // What a function adds before its call, and behind it.
        let first = |n: usize| if n % 2 == 0 { &program.kinds } else { &shared[..] }[n / 2].adds[0];
        let second = |n: usize| {
            if n % 2 == 0 {
                program.kinds[n / 2 + 1].adds[1]
            } else {
                shared[n / 2].adds[1]
            }
        };
        let (mut x, mut kept) = (its.number, its.kept);
        let carry = |x: u64| x.wrapping_add(x >> 63);
        let add = |x: u64, add: u16| x.wrapping_mul(FACTOR).wrapping_add(add.into());
        if !its.is_new {
            for n in (0..DEPTH).rev() {
                x = add(carry(x), second(n)) ^ kept[n];
            }
            x = carry(x);
        }
        for (n, kept) in kept.iter_mut().enumerate() {
            x = add(carry(x), first(n));
            *kept = x;
        }
        (x, kept)
    }
}

impl Program {
    /// The entry for a page of its own code.
    fn own(&self, part: usize) -> u64 {
        let rights = if self.writable & 1 << part == 0 {
            READ_ONLY
        } else {
            0
        };
        self.frames[part] | MEMORY | USER | TABLE | NOT_GLOBAL | rights
    }
}

pub(crate) fn run() -> ! {
    climb(Granule::K16, main)
}

extern "C" fn main() {
    // Another one for each run.
    SEED.store(now() | 1, SeqCst);
    let mut random = Random(SEED.load(SeqCst).wrapping_mul(FACTOR));
    say!("# seed {:x}", SEED.load(SeqCst));
    EMPTY.store(fresh(1), SeqCst);
    gic::start();
    SYSTEM.with(|system| {
        for _ in 0..POOL {
            system.give(fresh(1));
        }
        for region in 0..REGIONS {
            system.make_region(region, &mut random);
        }
        for number in 0..COUNT {
            system.start(number, &mut random);
        }
    });
    for cpu in 1..CPUS as u64 {
        crate::psci::start(cpu);
    }
    for (kind, what) in WHAT.iter().enumerate() {
        let counts = [
            &LEFT,
            &WRONG,
            &SPOILT,
            &ASTRAY,
            &STUCK,
            &LATE,
            &BORROWED,
            &SEEN,
            &ENDED,
            &CHANGED,
            &ANEW,
            &INTERRUPTS,
            &SWITCHES,
        ];
        for count in counts {
            count.store(0, SeqCst);
        }
        let since = now();
        STEP.fetch_add(1, SeqCst);
        run_all(0, kind);
        while LEFT.load(SeqCst) != CPUS as u64 {
            spin_loop();
        }
        let took = each_took(since, calls());
        let [
            _,
            wrong,
            spoilt,
            astray,
            stuck,
            late,
            borrowed,
            seen,
            ended,
            changed,
            anew,
            interrupts,
            switches,
        ] = counts.map(|count| count.load(SeqCst));
        say!(
            "{what}: {wrong} wrong numbers, {spoilt} spoilt registers, {astray} exceptions too many, {stuck} stuck"
        );
        say!(
            "# {seen} compared, {late} late, {borrowed} in a borrowed region, {ended} ended, {changed} pages changed, {anew} regions anew, {interrupts} interrupts, {switches} switches, {took} ns a call"
        );
    }
}

fn calls() -> u64 {
    CALLS * EFFORT.load(SeqCst)
}

pub(crate) fn other(cpu: usize) -> ! {
    for kind in 0..WHAT.len() {
        while STEP.load(SeqCst) != 1 + kind as u64 {
            spin_loop();
        }
        run_all(cpu, kind);
    }
    cpu_off()
}

/// The vector registers that the programs use, from memory or to it.
fn load_vectors(from: &[u64; DEPTH]) {
    // SAFETY: compiled code uses none of them.
    unsafe {
        asm!(".arch_extension fp", "ldp d0, d1, [{x}]", "ldp d2, d3, [{x}, #16]", "ldp d4, d5, [{x}, #32]",
            "ldp d6, d7, [{x}, #48]", "ldp d8, d9, [{x}, #64]", "ldp d10, d11, [{x}, #80]", x = in(reg) from)
    };
}
fn store_vectors(to: &mut [u64; DEPTH]) {
    // SAFETY: as above.
    unsafe {
        asm!(".arch_extension fp", "stp d0, d1, [{x}]", "stp d2, d3, [{x}, #16]", "stp d4, d5, [{x}, #32]",
            "stp d6, d7, [{x}, #48]", "stp d8, d9, [{x}, #64]", "stp d10, d11, [{x}, #80]", x = in(reg) to)
    };
}

/// What a vCPU remembers of what it ran.
struct Last {
    region: usize,
    /// The program that had each ASID here last.
    turns: [u64; ASIDS + 1],
}

/// This vCPU takes up a thread, which nobody else has now: gives its registers.
fn take_up((number, thread): (usize, usize), last: &mut Last) -> Frame {
    let its = SYSTEM.with(|system| {
        let to = system.programs[number].region;
        if last.region != to {
            // Until this vCPU has let go of the addresses of the last one, nobody may take that for unused.
            system.regions[to].users += 1;
        }
        system.programs[number]
    });
    if last.region != its.region {
        // The region's part, of all ASIDs.
        drop_here!("rvaae1", 2 << 46 | 2 << 44 | (LOW + PART) >> 14);
        let from = core::mem::replace(&mut last.region, its.region);
        SYSTEM.with(|system| {
            if let Some(from) = system.regions.get_mut(from) {
                from.users -= 1;
            }
        });
    }
    let turn = &mut last.turns[its.asid as usize];
    if core::mem::replace(turn, its.turn) != its.turn {
        drop_here!("aside1", its.asid << 48);
    }
    let thread = &its.threads[thread];
    load_vectors(&thread.vectors);
    set!("ttbr0_el1", its.tables[0] | its.asid << 48);
    thread.frame
}

/// Leaves a thread as it is, with an empty low half.
fn put_down((number, thread): (usize, usize), frame: &Frame, is_at_call: bool) {
    set!("ttbr0_el1", EMPTY.load(SeqCst));
    let mut vectors = [0; DEPTH];
    store_vectors(&mut vectors);
    SYSTEM.with(|system| {
        let its = &mut system.programs[number].threads[thread];
        its.frame = *frame;
        its.vectors = vectors;
        its.is_at_call = is_at_call;
        its.is_running = false;
    });
}

/// Waits for so many ticks of the counter, then an interrupt comes.
fn set_timer(ticks: usize) {
    set!("cntv_cval_el0", now() + ticks as u64);
    set!("cntv_ctl_el0", 1);
}

fn run_all(cpu: usize, kind: usize) {
    let mut random =
        Random((SEED.load(SeqCst) + (cpu + CPUS * kind) as u64 * 2).wrapping_mul(FACTOR));
    if kind == 0 {
        gic::join();
        gic::mark(gic::ENABLE, VIRTUAL);
        set!("cpacr_el1", 3 << 20);
        // Without SPAN an exception sets PAN, as in kernels, and here it is set for the first time. A machine may take a
        // kernel's change of tables another way with it.
        set!("sctlr_el1", read!("sctlr_el1") & !(1 << 23));
        // SAFETY: the kernel here has nothing at addresses that EL0 may use.
        unsafe { asm!(".arch_extension pan", "msr pan, #1") };
    }
    use_low(EMPTY.load(SeqCst));
    // About 100 us.
    let slice = (read!("cntfrq_el0") / 10_000) as usize;
    let mut last = Last {
        region: usize::MAX,
        turns: [0; ASIDS + 1],
    };
    let mut left = calls();
    while left != 0 {
        // What a system does beside its programs: some end, and others begin.
        let number = random.below(COUNT);
        SYSTEM.with(|system| system.go_on(number, &mut random));
        let next = SYSTEM.with(|system| {
            let next = system.next(&mut random)?;
            system.programs[next.0].threads[next.1].is_running = true;
            Some(next)
        });
        let Some(thread) = next else {
            continue;
        };
        SWITCHES.fetch_add(1, SeqCst);
        let mut frame = take_up(thread, &mut last);
        set_timer(1 + random.below(slice));
        let is_at_call = loop {
            enter(&mut frame);
            if frame.vector == IRQ {
                let interrupt = acknowledge();
                set_timer(1 + random.below(slice));
                end(interrupt);
                INTERRUPTS.fetch_add(1, SeqCst);
                if !gets_on(cpu, thread, &frame) || random.below(2) == 0 {
                    break false;
                }
            } else if frame.class() == SVC && frame.esr & 0xffff == HERE {
                left = left.saturating_sub(1);
                if !at_call(kind, thread, &mut frame, &mut random) || left == 0 {
                    break true;
                }
            } else if !has_missed(cpu, thread, &frame) {
                left = left.saturating_sub(1);
                break false;
            }
        };
        put_down(thread, &frame, is_at_call);
    }
    set!("cntv_ctl_el0", 2);
    maintain!("tlbi vmalle1");
    SYSTEM.with(|system| {
        if let Some(region) = system.regions.get_mut(last.region) {
            region.users -= 1;
        }
    });
    LEFT.fetch_add(1, SeqCst);
}

/// Something came that is no system call. False if the thread has had too many of them since the last one, and is over.
fn gets_on(cpu: usize, (number, thread): (usize, usize), frame: &Frame) -> bool {
    SYSTEM.with(|system| {
        let its = &mut system.programs[number];
        its.threads[thread].known = its.changes;
        let vain = &mut its.threads[thread].vain;
        *vain += 1;
        let is_stuck = its.state == State::Alive && *vain > PATIENCE;
        if is_stuck {
            its.state = State::Ending;
            // With the lock, so that no other vCPU writes into the line.
            if STUCK.fetch_add(1, SeqCst) < 4 {
                tell(cpu, "gets nowhere", frame);
            }
        }
        !is_stuck
    })
}

fn tell(cpu: usize, what: &str, frame: &Frame) {
    let Frame {
        elr, esr, far, x, ..
    } = frame;
    say!(
        "vCPU {cpu}: {what}: esr {esr:08x}, elr {elr:x}, far {far:x}, x0 {:x}, x30 {:x}",
        x[0],
        x[30]
    );
}

/// An exception that is neither a system call nor an interrupt. True if it was for something that the tables had left out,
/// which is there now.
fn has_missed(cpu: usize, thread: (usize, usize), frame: &Frame) -> bool {
    let part = match (frame.far.wrapping_sub(LOW) / PAGE) as usize {
        part @ ..OWN => Some(part),
        part @ STACK.. if part < STACK + THREADS => Some(STACKS + part - STACK),
        part => (part as u64 / (PART / PAGE) == 1).then_some(REGION),
    };
    // A translation fault, at any level.
    let is_missing = matches!(frame.class(), FETCH_EL0 | DATA_EL0) && frame.esr >> 2 & 0xf == 1;
    let Some(part) = part.filter(|_| is_missing) else {
        SYSTEM.with(|system| {
            let its = &mut system.programs[thread.0];
            let may_be_old =
                its.state != State::Alive || its.threads[thread.1].known != its.changes;
            if may_be_old {
                LATE.fetch_add(1, SeqCst);
            } else if ASTRAY.fetch_add(1, SeqCst) < 4 {
                tell(cpu, "an exception too many", frame);
            }
            system.end(thread.0);
        });
        return false;
    };
    let is_alive = SYSTEM.with(|system| {
        let mut its = system.programs[thread.0];
        if its.state == State::Alive && its.absent & 1 << part != 0 {
            system.fill(&mut its, part);
            written();
            system.programs[thread.0] = its;
        }
        its.state == State::Alive
    });
    is_alive && gets_on(cpu, thread, frame)
}

/// Compares, and then does something that a kernel does. Whether the thread is to go on here at once.
fn at_call(kind: usize, thread: (usize, usize), frame: &mut Frame, random: &mut Random) -> bool {
    let is_right = SYSTEM.with(|system| {
        // It has just come through all of the region's pages.
        if system.programs[thread.0].absent & 1 << REGION != 0 {
            BORROWED.fetch_add(1, SeqCst);
        }
        if system.programs[thread.0].state != State::Alive {
            // It may have run what its pages are now.
            return false;
        }
        let (mut x, mut kept) = system.expected(thread);
        let program = &mut system.programs[thread.0];
        let its = &mut program.threads[thread.1];
        let mut is_kept = frame.x[8] == FACTOR;
        for n in (1..8).chain(11..16).chain(17..30) {
            is_kept &= frame.x[n] == its.token.rotate_left(n as u32);
        }
        if !is_kept {
            SPOILT.fetch_add(1, SeqCst);
        }
        let mut is_number = true;
        if its.changes == program.changes {
            SEEN.fetch_add(1, SeqCst);
            is_number = frame.x[0] == x;
            if !is_number && WRONG.fetch_add(1, SeqCst) < 4 {
                say!("{:x} and not {x:x}", frame.x[0]);
            }
        } else {
            // Some calls had one page and some the other. From here on it is known again.
            x = frame.x[0];
            store_vectors(&mut kept);
        }
        (its.number, its.kept, its.is_new) = (x, kept, false);
        (its.changes, its.known, its.vain) = (program.changes, program.changes, 0);
        let is_right = is_number && is_kept;
        if !is_right {
            program.state = State::Ending;
        }
        is_right
    });
    if !is_right {
        return false;
    }
    let kind = if kind + 1 == WHAT.len() {
        random.below(kind)
    } else {
        kind
    };
    match (kind, random.below(8)) {
        (1 | 3, 0) => {
            SYSTEM.with(|system| {
                system.end(thread.0);
                let unused = |&region: &usize| system.regions[region].users == 0;
                if kind == 3
                    && let Some(region) = (0..REGIONS).find(unused)
                {
                    system.make_region(region, random);
                    ANEW.fetch_add(1, SeqCst);
                }
            });
            false
        }
        (2, 0..5) => {
            SYSTEM.with(|system| {
                system.change(thread.0, random);
                // What this thread does next is all after the change.
                let its = &mut system.programs[thread.0];
                let thread = &mut its.threads[thread.1];
                (thread.changes, thread.known) = (its.changes, its.changes);
            });
            random.below(3) != 0
        }
        (_, n) => n < 5,
    }
}
