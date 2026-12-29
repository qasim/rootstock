//! Blocks of memory that threads take, fill, hand on and give back, by a list whose first block is in one word, as allocators do it.
//!
//! The word has the number of the first free block, how many there are, and how many were given back. Who takes one reads the word, then
//! the block's link, and exchanges the word for one with the next number: `cas`, without an order. Who gives one back clears it, writes its
//! link with a check of it, and does the same with `casl`. If one such store is lost or comes twice, a block has two owners.
//!
//! The threads run at EL0, in processes that begin and end, on any vCPU. Meanwhile the first vCPU does what an operating system does with
//! pages: it closes them to stores, copies them, takes them away and brings them back, uses what they were for something else at once, and
//! gives the number of an address space to the next process. The page with the word is one of ARM's tables at times, or has
//! code that runs. After each `dsb` it looks whether anybody still stores to what is closed.
use core::arch::{asm, global_asm};
use core::array;
use core::cell::UnsafeCell;
use core::hint::spin_loop;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

use super::{EFFORT, now};
use crate::cpu::{Frame, SVC, enter, user};
use crate::gic::{self, ENABLE, VIRTUAL, acknowledge, end, mark};
use crate::mmu::{
    Granule, MEMORY, NOT_GLOBAL, READ_ONLY, TABLE, USER, VALID, WIDE, climb, fresh, reach, settle,
};
use crate::psci::cpu_off;

const CPUS: usize = bare::RACERS;
const PROCESSES: usize = 3;
const THREADS: usize = PROCESSES * 2;
/// So many processes end in each part.
const ENDS: u64 = 150;

const PAGE: u64 = 1 << 14;
const FRAME: u64 = 0xffff_ffff_c000;
const OPEN: u64 = MEMORY | USER | NOT_GLOBAL | TABLE;

/// Where a process has its pages, by their numbers from here on. All are in one table of ARM's.
const BASE: u64 = 0x10_0000_0000;
/// Chunks of blocks, and the page with a word for each.
const CHUNKS: u64 = 4;
const BLOCKS: u64 = 0;
const WORDS: u64 = CHUNKS;
/// Whether the threads are to end, blocks that wait for another thread, and who has which block.
const SHARED: u64 = WORDS + 1;
const DATA: u64 = SHARED + 1;
const CODE: u64 = 8;
/// Pages of code that all processes have, and those that are new in each.
const COMMON: u64 = 4;
const CODES: u64 = 8;
const PAGES: u64 = CODE + CODES;
/// 32 MiB by another table, for what is one only for a moment.
const ASIDE: u64 = BASE + (1 << 25);
/// Where the page with the words has entries for it, and code.
const ENTRIES_AT: u64 = 0x3000;
const CODE_AT: u64 = 0x2000;

/// A block's length, and how many a chunk has.
const LEN: u64 = 224;
const PER_CHUNK: u64 = PAGE / LEN;
const MAILS: u64 = 8;
const MAILS_AT: u64 = 0x400;
const OWNERS_AT: u64 = 0x1000;
const SECRET: u64 = 0x5bd1_e995_9e37_79b9;

/// `movz x17, #0x7777`, which each copy of the code has with another number, so that its pages differ.
const TO_CHANGE: u32 = 0xd28e_eef1;

// x20 random, x21 how many were given back, x23 the words, x24 the blocks, x25 the shared page, x27 the secret, x29 the thread's number
// from 1 on. What ends it is in x9, with `svc #1`.
global_asm!(
    ".arch_extension lse",
    ".arch_extension fp",
    ".arch_extension simd",
    // `old`: the word, `new`: the one to take its place, `was`: what was there, `word`: its address, `n`: a block's number, `next`: the
    // one behind it, `check`: that of its link.
    ".macro blocks which, old, new, was, word, block, n, next, check, len",
    ".balign 64",
    ".global blocks_\\which",
    "blocks_\\which:",
    "10:",
    "ldr w9, [x25]",
    "cbnz w9, 90f",
    "movz x17, #0x7777",
    "eor x20, x20, x20, lsl #13",
    "eor x20, x20, x20, lsr #7",
    "eor x20, x20, x20, lsl #17",
    "ubfx x0, x20, #16, #2",
    "bl 50f",
    "cbz x0, 30f",
    // Nobody else has it, and all of it says whose it is until somebody looks.
    "swpal x29, x11, [x12]",
    "mov x9, #0",
    "cbnz x11, 99f",
    "eor x10, x0, x27, lsl #1",
    "stp x10, x10, [x0]",
    "stp x10, x10, [x0, #16]",
    "stp x10, x10, [x0, #32]",
    "stp x10, x10, [x0, #48]",
    "dup v1.2d, x10",
    "stp q1, q1, [x0, #64]",
    "stp q1, q1, [x0, #96]",
    "stp q1, q1, [x0, #128]",
    "stp q1, q1, [x0, #160]",
    "stp q1, q1, [x0, #192]",
    // Another thread gives it back, and this one what somebody has left there.
    "30:",
    "ubfx x9, x20, #24, #3",
    "add x9, x25, x9, lsl #6",
    "add x9, x9, #{mails_at}",
    "swpal x0, x0, [x9]",
    "cbz x0, 10b",
    "eor x10, x0, x27, lsl #1",
    "mov x13, xzr",
    "mov x9, x0",
    "mov x14, #{len} / 16",
    "31:",
    "ldp x11, x12, [x9], #16",
    "eor x11, x11, x10",
    "eor x12, x12, x10",
    "orr x13, x13, x11",
    "orr x13, x13, x12",
    "subs x14, x14, #1",
    "b.ne 31b",
    "mov x9, #1",
    "cbnz x13, 99f",
    "bl 60f",
    "add x21, x21, #1",
    "tst x21, #0x3ff",
    "b.ne 10b",
    // On in another page of code.
    "svc #2",
    "90:",
    "svc #0",
    "99:",
    "svc #1",
    // Takes a block of chunk x0, and leaves in x12 where its owner is told. 0: there is none.
    "50:",
    "add \\word, x23, x0, lsl #4",
    "add x15, x24, x0, lsl #14",
    "add x12, x25, x0, lsl #10",
    "add x12, x12, #{owners_at}",
    "mov \\len, #{len}",
    "ldr \\old, [\\word]",
    "51:",
    "and \\n, \\old, #0xffff",
    "cbz \\n, 59f",
    "sub \\n, \\n, #1",
    "madd \\block, \\n, \\len, x15",
    "ldp \\next, \\check, [\\block]",
    "sub \\new, \\old, #0x10, lsl #12",
    "bfi \\new, \\next, #0, #16",
    "mov \\was, \\old",
    "cas \\was, \\new, [\\word]",
    "cmp \\was, \\old",
    "b.ne 52f",
    "eor \\check, \\check, \\next",
    "eor \\check, \\check, \\block",
    "cmp \\check, x27",
    "mov x9, #2",
    "b.ne 99b",
    "add x12, x12, \\n, lsl #3",
    // Beside the word, as others change that.
    "str \\old, [\\word, #8]",
    "mov x0, \\block",
    "ret",
    "52:",
    "mov \\old, \\was",
    "b 51b",
    "59:",
    "mov x0, xzr",
    "ret",
    // Gives the block x0 back.
    "60:",
    "sub x1, x0, x24",
    "lsr x1, x1, #14",
    "add \\word, x23, x1, lsl #4",
    "add x15, x24, x1, lsl #14",
    "add x12, x25, x1, lsl #10",
    "add x12, x12, #{owners_at}",
    "mov \\block, x0",
    "mov \\len, #{len}",
    "sub \\n, \\block, x15",
    "udiv \\n, \\n, \\len",
    "add x12, x12, \\n, lsl #3",
    "swpal xzr, x17, [x12]",
    "mov x9, #0",
    "cbz x17, 99b",
    "movi v0.2d, #0",
    "stp q0, q0, [\\block]",
    "stp q0, q0, [\\block, #32]",
    "stp q0, q0, [\\block, #64]",
    "stp q0, q0, [\\block, #96]",
    "stp q0, q0, [\\block, #128]",
    "stp q0, q0, [\\block, #160]",
    "stp q0, q0, [\\block, #192]",
    "add \\n, \\n, #1",
    "movz x17, #0x7777",
    "ldr \\old, [\\word]",
    "61:",
    "and \\next, \\old, #0xffff",
    "eor \\check, \\next, x27",
    "eor \\check, \\check, \\block",
    "str \\next, [\\block]",
    "str \\check, [\\block, #8]",
    "mov \\new, #0x10000",
    "movk \\new, #1, lsl #32",
    "add \\new, \\new, \\old",
    "bfi \\new, \\n, #0, #16",
    "mov \\was, \\old",
    "casl \\was, \\new, [\\word]",
    "cmp \\was, \\old",
    "b.ne 62f",
    "ret",
    "62:",
    "mov \\old, \\was",
    "b 61b",
    ".endm",
    // A machine may have some of these registers in ones of its own and others in memory.
    "blocks 0, x8, x9, x10, x11, x13, x14, x16, x3, x4",
    "blocks 1, x1, x2, x3, x4, x5, x6, x7, x8, x9",
    "blocks 2, x19, x22, x28, x3, x2, x13, x14, x5, x6",
    ".balign 64",
    ".global blocks_end",
    "blocks_end:",
    len = const LEN,
    mails_at = const MAILS_AT,
    owners_at = const OWNERS_AT,
);
unsafe extern "C" {
    static blocks_0: u32;
    static blocks_1: u32;
    static blocks_2: u32;
    static blocks_end: u32;
}

/// What a thread found: a block that somebody has already or nobody has, one that somebody else has written to, and a link that nobody
/// wrote. What the first vCPU found: blocks that are nowhere or in two places at the end, and stores behind a `dsb`.
static WRONG: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const LOST: usize = 3;
const LATE: usize = 4;
static OLD_CODE: AtomicU64 = AtomicU64::new(0);

/// `xorshift64*`.
struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, end: u64) -> u64 {
        ((self.next() >> 32) * end) >> 32
    }
    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
    fn of<T: Copy>(&mut self, some: &[T]) -> T {
        some[self.below(some.len() as u64) as usize]
    }
}

struct Thread {
    frame: Frame,
    /// The vector registers that its code has.
    vectors: [u128; 2],
    process: usize,
}
struct Threads([UnsafeCell<Option<Thread>>; THREADS]);
// SAFETY: who has a thread's number has the thread alone.
unsafe impl Sync for Threads {}
static ALL: Threads = Threads([const { UnsafeCell::new(None) }; THREADS]);

const NOBODY: u64 = u64::MAX;
/// Threads that wait for a vCPU, in any place.
static WAITING: [AtomicU64; THREADS] = [const { AtomicU64::new(NOBODY) }; THREADS];
/// Threads of each process that are through, its root with its ASID, and which of these each vCPU has in TTBR0_EL1, or 0.
static THROUGH: [AtomicU64; PROCESSES] = [const { AtomicU64::new(0) }; PROCESSES];
static ROOTS: [AtomicU64; PROCESSES] = [const { AtomicU64::new(0) }; PROCESSES];
static USED: [AtomicU64; CPUS] = [const { AtomicU64::new(0) }; CPUS];
/// A root that leads nowhere.
static EMPTY: AtomicU64 = AtomicU64::new(0);
static GIVEN: AtomicU64 = AtomicU64::new(0);
static FAULTS: AtomicU64 = AtomicU64::new(0);
static IS_SLEEPY: AtomicBool = AtomicBool::new(false);
static IS_OVER: AtomicBool = AtomicBool::new(false);
static OFF: AtomicU64 = AtomicU64::new(0);

fn read(at: u64) -> u64 {
    // SAFETY: a word of a frame of ours.
    unsafe { reach::<u64>(at).read_volatile() }
}

fn write(at: u64, value: u64) {
    // SAFETY: as above. Those who use it count on nothing.
    unsafe { reach::<u64>(at).write_volatile(value) };
}

fn words(frame: u64) -> impl Iterator<Item = u64> {
    (frame..frame + PAGE).step_by(8)
}

/// What a page has in it, as a number.
fn sum(frame: u64) -> u64 {
    words(frame).fold(0, |sum: u64, at| {
        sum.rotate_left(5).wrapping_mul(SECRET) ^ read(at)
    })
}

/// The first words of a page. They are read at once, and in the page with the words of the chunks nobody can miss a store there: each
/// thread does one some ten million times a second.
fn begin_of(frame: u64) -> [u64; 8] {
    array::from_fn(|n| read(frame + 8 * n as u64))
}

/// Code was written there.
fn clean(from: u64, len: u64) {
    let lines = (from..from + len).step_by(64);
    for at in lines.clone() {
        // SAFETY: a line of memory of ours.
        unsafe { asm!("dc cvau, {0}", in(reg) reach::<u8>(at)) };
    }
    settle();
    for at in lines {
        // SAFETY: as above.
        unsafe { asm!("ic ivau, {0}", in(reg) reach::<u8>(at)) };
    }
    settle();
}

pub(crate) fn run() -> ! {
    climb(Granule::K16, main)
}

#[derive(Clone, Copy, Default)]
struct Process {
    root: u64,
    /// The table above [`BASE`]'s, and that.
    middle: u64,
    leaf: u64,
    shared: u64,
    asid: u64,
    /// When its threads are told to end.
    until: u64,
    lives: bool,
}

/// Frames that nobody uses.
const FREE: usize = 80;
/// What a frame has in it then.
const GONE: u64 = 0xa5a5_a5a5_a5a5_a5a5;

struct System {
    random: Random,
    free: [u64; FREE],
    count: usize,
    common: [u64; COMMON as usize],
    all: [Process; PROCESSES],
    /// A bit for each ASID that a process has.
    asids: u64,
    ended: u64,
}

extern "C" fn main() {
    let mut system = System {
        random: Random(SECRET),
        free: [0; FREE],
        count: 0,
        common: array::from_fn(|_| fresh(1)),
        all: [Process::default(); PROCESSES],
        asids: 1,
        ended: 0,
    };
    for frame in system.common {
        system.program(frame);
    }
    for _ in 0..FREE {
        system.give(fresh(1));
    }
    EMPTY.store(fresh(1), SeqCst);
    set!("ttbr0_el1", EMPTY.load(SeqCst));
    gic::start();
    for cpu in 1..CPUS as u64 {
        crate::psci::start(cpu);
    }
    for (name, is_short) in [
        ("processes that last, on busy vCPUs", false),
        ("processes that end at once, on vCPUs that sleep", true),
    ] {
        for count in WRONG.iter().chain([&GIVEN, &FAULTS, &OLD_CODE]) {
            count.store(0, SeqCst);
        }
        IS_SLEEPY.store(is_short, SeqCst);
        system.ended = 0;
        let since = now();
        let last = ENDS * EFFORT.load(SeqCst);
        loop {
            // A thread with a wrong link stores anywhere, so the first thing that is wrong is the last that says something.
            let is_right = WRONG.iter().all(|count| count.load(SeqCst) == 0);
            let goes_on = is_right && system.ended < last;
            if !goes_on && system.all.iter().all(|process| !process.lives) {
                break;
            }
            system.turn(is_short, goes_on, is_right);
        }
        let ms = (now() - since) * 1000 / read!("cntfrq_el0");
        let [owned, changed, link, lost, late] = WRONG.each_ref().map(|n| n.load(SeqCst));
        say!(
            "{name}: {owned} blocks had two owners or none, {changed} were written to by others, {link} had a wrong link, {lost} were lost or there twice"
        );
        say!(
            "{late} stores came behind a dsb, {} times old code ran",
            OLD_CODE.load(SeqCst)
        );
        say!(
            "# {} processes, {} blocks, {} faults, {ms} ms",
            system.ended,
            GIVEN.load(SeqCst),
            FAULTS.load(SeqCst)
        );
    }
    IS_OVER.store(true, SeqCst);
    while OFF.load(SeqCst) != CPUS as u64 - 1 {
        spin_loop();
    }
}

impl System {
    /// Looks after the processes, and does something to one of them.
    fn turn(&mut self, is_short: bool, goes_on: bool, disturbs: bool) {
        for p in 0..PROCESSES {
            let process = &mut self.all[p];
            if !process.lives {
                if goes_on {
                    self.begin(p, is_short);
                }
            } else if THROUGH[p].load(SeqCst) != (THREADS / PROCESSES) as u64 {
                if now() > process.until {
                    // Again and again, as a wrong link may lead a thread here.
                    write(process.shared, 1);
                }
            } else {
                // A vCPU that sleeps may have its tables still.
                let root = ROOTS[p].load(SeqCst);
                if USED.iter().all(|used| used.load(SeqCst) != root) {
                    self.end(p);
                }
            }
        }
        let p = self.random.below(PROCESSES as u64) as usize;
        if disturbs && self.all[p].lives {
            self.disturb(p);
        }
        let most = 64 << self.random.below(12);
        self.wait(most);
    }

    fn give(&mut self, frame: u64) {
        words(frame).for_each(|at| write(at, GONE));
        self.free[self.count] = frame;
        self.count += 1;
    }

    /// A frame that nobody uses, often the last one that was given back. Nobody may have stored to it since.
    fn take(&mut self) -> u64 {
        let any = self.random.below(self.count as u64) as usize;
        self.count -= 1;
        let n = if self.random.one_in(2) {
            self.count
        } else {
            any
        };
        let frame = self.free[n];
        self.free[n] = self.free[self.count];
        if words(frame).any(|at| read(at) != GONE) {
            WRONG[LATE].fetch_add(1, SeqCst);
        }
        frame
    }

    /// The same for a page of a process: at times one of ARM's tables, or code, until just now.
    fn frame(&mut self, p: usize) -> u64 {
        let frame = self.take();
        if self.random.one_in(4) {
            words(frame).for_each(|at| write(at, 0));
            self.is_table_for_a_while(p, frame, 0);
        }
        if self.random.one_in(4) {
            self.run_in(frame);
        }
        frame
    }

    fn entry(&self, p: usize, page: u64) -> u64 {
        read(self.all[p].leaf + page * 8)
    }

    fn set(&self, p: usize, page: u64, entry: u64) {
        write(self.all[p].leaf + page * 8, entry);
        settle();
    }

    /// Has all vCPUs forget a page of a process, by any of the ways there are.
    fn forget(&mut self, p: usize, page: u64) {
        let asid = self.all[p].asid << 48;
        let at = (BASE + page * PAGE) >> 12;
        // Up to 64 pages of 16 KiB from there on.
        let range = at >> 2 | self.random.below(32) << 39 | 2 << 46;
        match self.random.below(9) {
            0 => maintain!("tlbi vaae1is", at),
            1 => maintain!("tlbi vaale1is", at),
            2 => maintain!("tlbi vae1is", at | asid),
            3 => maintain!("tlbi vale1is", at | asid),
            4 => maintain!("tlbi aside1is", asid),
            5 => maintain!("tlbi vmalle1is"),
            // `rvae1is`, `rvaae1is` and `rvale1is`.
            6 => maintain!("sys #0, c8, c2, #1", range | asid),
            7 => maintain!("sys #0, c8, c2, #3", range),
            _ => maintain!("sys #0, c8, c2, #5", range | asid),
        }
    }

    fn wait(&mut self, most: u64) {
        (0..self.random.below(most)).for_each(|_| spin_loop());
    }

    /// Nobody may store to this now. `first` is from right behind the `dsb`.
    fn stays(&mut self, frame: u64, first: [u64; 8]) {
        let before = sum(frame);
        self.wait(3000);
        if sum(frame) != before || begin_of(frame) != first {
            WRONG[LATE].fetch_add(1, SeqCst);
        }
    }

    fn disturb(&mut self, p: usize) {
        let page = match self.random.below(4) {
            0 => CODE + self.random.below(CODES),
            1 => BLOCKS + self.random.below(CHUNKS),
            _ => WORDS,
        };
        let entry = self.entry(p, page);
        let frame = entry & FRAME;
        match self.random.below(7) {
            0 | 1 => {
                self.set(p, page, entry | READ_ONLY);
                self.forget(p, page);
                let first = begin_of(frame);
                let new = self.frame(p);
                for (from, to) in words(frame).zip(words(new)) {
                    write(to, read(from));
                }
                if page >= CODE {
                    clean(new, PAGE);
                }
                self.stays(frame, first);
                self.set(p, page, 0);
                self.forget(p, page);
                if sum(frame) != sum(new) {
                    WRONG[LATE].fetch_add(1, SeqCst);
                }
                self.set(p, page, new | entry & !FRAME);
                if !self.common.contains(&frame) {
                    self.give(frame);
                }
            }
            2 => {
                self.set(p, page, 0);
                self.forget(p, page);
                let first = begin_of(frame);
                self.stays(frame, first);
                self.set(p, page, entry);
            }
            3 => {
                self.set(p, page, entry | READ_ONLY);
                self.forget(p, page);
                let first = begin_of(frame);
                self.stays(frame, first);
                self.set(p, page, entry);
                self.forget(p, page);
            }
            4 => self.close_all(p),
            5 => self.run_in(self.entry(p, WORDS) & FRAME),
            _ => self.is_table_for_a_while(p, self.entry(p, WORDS) & FRAME, ENTRIES_AT),
        }
    }

    /// Closes all of a process's data at once: one `dsb` behind many `tlbi`.
    fn close_all(&mut self, p: usize) {
        let entries: [u64; DATA as usize] = array::from_fn(|page| self.entry(p, page as u64));
        for (page, entry) in entries.iter().enumerate() {
            write(self.all[p].leaf + page as u64 * 8, entry | READ_ONLY);
        }
        settle();
        let asid = self.all[p].asid << 48;
        for page in 0..DATA {
            let at = (BASE + page * PAGE) >> 12 | asid;
            // SAFETY: only drops what the CPU remembers.
            unsafe { asm!("tlbi vale1is, {0}", in(reg) at) };
        }
        settle();
        // Of the last ones first, as those have the words.
        let mut firsts = [[0; 8]; DATA as usize];
        for (first, entry) in firsts.iter_mut().zip(entries).rev() {
            *first = begin_of(entry & FRAME);
        }
        for (first, entry) in firsts.into_iter().zip(entries) {
            self.stays(entry & FRAME, first);
        }
        for (page, entry) in entries.into_iter().enumerate() {
            self.set(p, page as u64, entry);
        }
        for page in 0..DATA {
            self.forget(p, page);
        }
    }

    /// Has a frame be the table for [`ASIDE`], uses entries that are `from` its beginning on, and forgets them.
    fn is_table_for_a_while(&mut self, p: usize, table: u64, from: u64) {
        let Process {
            root, middle, asid, ..
        } = self.all[p];
        let link = middle + (ASIDE >> 25 & 2047) * 8;
        let entries = (from..from + 0x400).step_by(64);
        for at in entries.clone() {
            write(table + at, self.free[0] | OPEN | READ_ONLY);
        }
        write(link, table | VALID | TABLE);
        settle();
        set!("ttbr0_el1", root | asid << 48);
        for at in entries.clone().take(self.random.below(12) as usize) {
            // SAFETY: mapped by the entry just written.
            unsafe { ((ASIDE + at / 8 * PAGE) as *const u64).read_volatile() };
        }
        self.wait(3000);
        write(link, 0);
        settle();
        set!("ttbr0_el1", EMPTY.load(SeqCst));
        if self.random.one_in(3) {
            maintain!("tlbi vmalle1is");
        } else {
            maintain!("tlbi aside1is", asid << 48);
        }
        entries.for_each(|at| write(table + at, 0));
    }

    /// Writes code into a frame, in a part that threads have nothing in, and runs it by its address in the high half.
    fn run_in(&mut self, frame: u64) {
        let at = frame + CODE_AT + (self.random.next() & 0xf00);
        let number = self.random.next() & 0xffff;
        // movz x0, #number; ret
        write(at, 0xd65f_03c0_d280_0000 | number << 5);
        clean(at, 64);
        let got: u64;
        // SAFETY: these two instructions.
        unsafe {
            asm!("blr {0}", in(reg) reach::<u8>(at), lateout("x0") got, clobber_abi("C"));
        }
        if got != number {
            OLD_CODE.fetch_add(1, SeqCst);
        }
    }

    /// The threads' code, with numbers of its own in it.
    fn program(&mut self, frame: u64) {
        let first = &raw const blocks_0;
        let len = (&raw const blocks_end as usize - first as usize) / 4;
        words(frame).for_each(|at| write(at, 0));
        for n in 0..len {
            // SAFETY: inside that code.
            let from = unsafe { first.add(n) };
            // SAFETY: as above.
            let word = match unsafe { from.read_volatile() } {
                TO_CHANGE => 0xd280_0011 | (self.random.next() as u32 & 0xffff) << 5,
                word => word,
            };
            // SAFETY: a frame of ours, and the code is shorter.
            unsafe { reach::<u32>(frame + 4 * n as u64).write_volatile(word) };
        }
        clean(frame, PAGE);
    }

    fn begin(&mut self, p: usize, is_short: bool) {
        let [root, middle, leaf, shared] = [(); 4].map(|()| self.take());
        for at in [root, middle, leaf, shared].into_iter().flat_map(words) {
            write(at, 0);
        }
        // Often that of one that has just gone.
        let asid = loop {
            let asid = 1 + self.random.below(PROCESSES as u64 + 2);
            if self.asids >> asid & 1 == 0 {
                break asid;
            }
        };
        self.asids |= 1 << asid;
        write(root + (BASE >> 36) * 8, middle | VALID | TABLE);
        if WIDE {
            // The root has 48 bits above it. Its first entry stands for nothing that a process has, so it can be both levels.
            write(root, root | VALID | TABLE);
        }
        write(middle + (BASE >> 25 & 2047) * 8, leaf | VALID | TABLE);
        let us = if is_short {
            200 + self.random.below(10_000)
        } else {
            self.random.below(60_000)
        };
        self.all[p] = Process {
            root,
            middle,
            leaf,
            shared,
            asid,
            until: now() + us * read!("cntfrq_el0") / 1_000_000,
            lives: true,
        };
        for page in 0..PAGES {
            let common = page
                .checked_sub(CODE)
                .and_then(|n| self.common.get(n as usize));
            let frame = match (page, common) {
                (SHARED, _) => shared,
                (DATA..CODE, _) => continue,
                (_, Some(&common)) => common,
                _ => {
                    let frame = self.frame(p);
                    if page >= CODE {
                        self.program(frame);
                    }
                    frame
                }
            };
            let closed = if page < CODE { 0 } else { READ_ONLY };
            self.set(p, page, frame | OPEN | closed);
        }
        for chunk in 0..CHUNKS {
            let (at, frame) = (BASE + chunk * PAGE, self.entry(p, BLOCKS + chunk) & FRAME);
            for n in 0..PER_CHUNK {
                let next = if n + 1 == PER_CHUNK { 0 } else { n + 2 };
                write(frame + n * LEN, next);
                write(frame + n * LEN + 8, next ^ SECRET ^ (at + n * LEN));
            }
            let word = self.entry(p, WORDS) & FRAME | chunk << 4;
            write(word, PER_CHUNK << 16 | 1);
        }
        THROUGH[p].store(0, SeqCst);
        ROOTS[p].store(root | asid << 48, SeqCst);
        for n in p * THREADS / PROCESSES..(p + 1) * THREADS / PROCESSES {
            let mut frame = user(somewhere(&mut self.random), 0, 0);
            frame.x[20] = self.random.next() | 1;
            frame.x[23] = BASE + WORDS * PAGE;
            frame.x[24] = BASE + BLOCKS * PAGE;
            frame.x[25] = BASE + SHARED * PAGE;
            frame.x[27] = SECRET;
            frame.x[29] = n as u64 + 1;
            // SAFETY: no vCPU has it.
            unsafe {
                *ALL.0[n].get() = Some(Thread {
                    frame,
                    vectors: [0; 2],
                    process: p,
                });
            }
            WAITING[n].store(n as u64, SeqCst);
        }
    }

    /// No thread of it is left: looks where its blocks are. All that it had is free then.
    fn end(&mut self, p: usize) {
        let Process {
            root,
            middle,
            leaf,
            shared,
            asid,
            ..
        } = self.all[p];
        for chunk in 0..CHUNKS {
            let mut seen = [0; PER_CHUNK as usize];
            let (at, frame) = (BASE + chunk * PAGE, self.entry(p, BLOCKS + chunk) & FRAME);
            let word = read(self.entry(p, WORDS) & FRAME | chunk << 4);
            let mut n = word & 0xffff;
            for _ in 0..PER_CHUNK {
                if let Some(seen) = (n as usize).checked_sub(1).and_then(|n| seen.get_mut(n)) {
                    *seen += 1;
                    n = read(frame + (n - 1) * LEN);
                }
            }
            for mail in 0..MAILS {
                let block = read(shared + MAILS_AT + mail * 64).wrapping_sub(at);
                if block < PAGE {
                    seen[(block / LEN) as usize] += 1;
                }
            }
            let lost = seen.iter().filter(|&&seen| seen != 1).count();
            WRONG[LOST].fetch_add(lost as u64, SeqCst);
        }
        write(root + (BASE >> 36) * 8, 0);
        settle();
        if self.random.one_in(4) {
            maintain!("tlbi vmalle1is");
        } else {
            maintain!("tlbi aside1is", asid << 48);
        }
        let its: [u64; PAGES as usize] = array::from_fn(|page| self.entry(p, page as u64) & FRAME);
        for frame in its.into_iter().chain([leaf, middle, root]) {
            if frame != 0 && !self.common.contains(&frame) {
                self.give(frame);
            }
        }
        self.asids &= !(1 << asid);
        self.all[p].lives = false;
        self.ended += 1;
    }
}

/// The beginning of the code in one of its forms, in one of its pages.
fn somewhere(random: &mut Random) -> u64 {
    let first = &raw const blocks_0 as u64;
    let form = random.of(&[
        &raw const blocks_0,
        &raw const blocks_1,
        &raw const blocks_2,
    ]);
    BASE + (CODE + random.below(CODES)) * PAGE + (form as u64 - first)
}

/// Has a root in this vCPU, or none. Whoever takes a process's tables away asks who has them.
fn use_root(cpu: usize, root: u64) {
    if USED[cpu].load(SeqCst) == root {
        return;
    }
    if root == 0 {
        set!("ttbr0_el1", EMPTY.load(SeqCst));
        USED[cpu].store(0, SeqCst);
    } else {
        // Nobody asks about the old one before that, as this names it no more: so it goes first.
        set!("ttbr0_el1", EMPTY.load(SeqCst));
        USED[cpu].store(root, SeqCst);
        set!("ttbr0_el1", root);
    }
}

/// The timer interrupts this vCPU after some microseconds.
fn interrupt_after(us: u64) {
    set!("cntv_tval_el0", read!("cntfrq_el0") * us / 1_000_000);
}

/// Runs threads: any that waits, each until an interrupt.
pub(crate) fn other(cpu: usize) -> ! {
    gic::join();
    mark(ENABLE, VIRTUAL);
    set!("cntv_ctl_el0", 1);
    // EL0 has the vector registers.
    set!("cpacr_el1", 3 << 20);
    set!("ttbr0_el1", EMPTY.load(SeqCst));
    maintain!("tlbi vmalle1");
    let mut random = Random(SECRET ^ cpu as u64);
    while !IS_OVER.load(SeqCst) {
        let mine = WAITING[random.below(THREADS as u64) as usize].swap(NOBODY, SeqCst);
        if mine != NOBODY {
            run_thread(cpu, mine as usize, &mut random);
            continue;
        }
        // The address space of its last thread stays at times.
        if random.one_in(2) {
            use_root(cpu, 0);
        }
        if IS_SLEEPY.load(SeqCst) {
            let most = random.of(&[50, 500, 5000]);
            interrupt_after(5 + random.below(most));
            // SAFETY: only waits. The interrupt isn't let in, and ends it all the same.
            unsafe { asm!("wfi") };
        }
    }
    use_root(cpu, 0);
    OFF.fetch_add(1, SeqCst);
    cpu_off()
}

fn run_thread(cpu: usize, n: usize, random: &mut Random) {
    // SAFETY: this vCPU alone has its number.
    let Some(thread) = (unsafe { &mut *ALL.0[n].get() }) else {
        return;
    };
    use_root(cpu, ROOTS[thread.process].load(SeqCst));
    loop {
        let most = random.of(&[40, 300, 3000]);
        interrupt_after(5 + random.below(most));
        let vectors = thread.vectors.as_mut_ptr();
        // SAFETY: compiled code doesn't use these registers.
        unsafe {
            asm!(".arch_extension fp", "ldp q0, q1, [{0}]", in(reg) vectors, options(readonly));
        }
        enter(&mut thread.frame);
        // SAFETY: as above.
        unsafe { asm!(".arch_extension fp", "stp q0, q1, [{0}]", in(reg) vectors) };
        let frame = &mut thread.frame;
        if frame.vector & 0x1ff == 0x80 {
            let interrupt = acknowledge();
            interrupt_after(10_000);
            end(interrupt);
            if random.one_in(2) {
                break;
            }
            continue;
        }
        let page = frame.far.wrapping_sub(BASE) / PAGE;
        match (frame.class(), frame.esr & 0xffff) {
            (SVC, 2) => {
                frame.elr = somewhere(random);
                continue;
            }
            // Its page is away or closed, and comes back.
            (0x24, _) if page < DATA => (),
            (0x20, _) if (CODE..PAGES).contains(&page) => (),
            (class, number) => {
                // An access to anything else is by a wrong link.
                let what = if class == SVC { frame.x[9] } else { 2 };
                if class != SVC || number == 1 {
                    WRONG[what as usize % LOST].fetch_add(1, SeqCst);
                }
                GIVEN.fetch_add(frame.x[21], SeqCst);
                THROUGH[thread.process].fetch_add(1, SeqCst);
                return;
            }
        }
        FAULTS.fetch_add(1, SeqCst);
        (0..random.below(100)).for_each(|_| spin_loop());
    }
    // Another vCPU may have it, and this one something else. In its own place, which is empty.
    WAITING[n].store(n as u64, SeqCst);
}
