//! 160 programs that begin at once on 8 vCPUs, with code that nobody has run before, and then the same twice more: what somebody waits for who
//! opens a large app, or logs in, for the first time after an update.
//!
//! Each is a program of [`super`] that calls 1,500 more functions besides, of 16,384 in the libraries, and has its objects counted 10,000 times. A
//! function has 480 words that run and as many that never do. What is told is the time from the first one's begin to the last one's end, for each
//! of the 160: one program's own time is about eight times that.
use super::{
    AT_ENDS, CALL, EACH_TIME, LIBRARIES, LIBRARIES_AT, LIBRARY, LIST_AT, LOW, MEMORY, MEMORY_AT,
    PAGE, PART, PARTS, READ_ONLY, Random, SIDES, TABLE, USER, UXN, Vcpu, WITH, function_with_sides,
    make, put, settle,
};
use crate::cases::common::Line;
use crate::cases::{Samples, now, retain};
use crate::mmu::{Granule, climb, fresh};

const VCPUS: u64 = 8;
/// Spaces that a vCPU has programs in, one after the other: as many as there are for all in the others' cases.
const SPACES: usize = super::CPUS * super::SPACES / VCPUS as usize;
const PROGRAMS: u64 = 160;
/// Pages of code in each library behind those of the other cases, functions in a page, and how many a program calls.
const PAGES: usize = 64;
const IN_PAGE: usize = 4;
const CALLS: usize = 1500;
/// It calls them in so many pieces, and in between its objects get or lose so many holders.
const PIECES: usize = 10;
const HOLDERS: u64 = 1000;
/// The page of a program's tables from which on its list goes on.
const LIST: u64 = 64;

/// The programs that nobody has begun in a round, the vCPUs that are through with it, and its number.
static LEFT: Line = Line::new();
static THROUGH: Line = Line::new();
static ROUND: Line = Line::new();

pub(crate) fn run() -> ! {
    SIDES.store(WITH, super::SeqCst);
    climb(Granule::K16, main)
}

extern "C" fn main() {
    make();
    add_functions();
    (1..VCPUS).for_each(crate::psci::start);
    let mut vcpu = Vcpu::with_spaces(0, SPACES);
    for name in [
        "a program of 160 that begin at once with new code",
        "the same again",
        "and again",
    ] {
        let mut samples = Samples::begin(name);
        let since = now();
        LEFT.set(PROGRAMS);
        ROUND.add(1);
        vcpu.has_some();
        THROUGH.wait_for(|through| through == VCPUS);
        THROUGH.set(0);
        let took = now() - since;
        // One alone is not told.
        samples.add(took, PROGRAMS);
        samples.add(took, PROGRAMS);
        samples.tell();
    }
}

pub(crate) fn other(cpu: usize) -> ! {
    let mut vcpu = Vcpu::with_spaces(cpu, SPACES);
    let mut round = 0;
    loop {
        round = ROUND.wait_for(|now| now != round);
        vcpu.has_some();
    }
}

/// Where a function is, from the first library on. In each library they lie elsewhere, and most of them at no multiple of a KiB: with all of them at the
/// same places in libraries of 32 MiB, two and two of them got one place in the lookup table, and each second call found the other one there. No
/// system lays its code out so.
fn place(n: usize) -> u64 {
    let (page, part) = (n / IN_PAGE, n % IN_PAGE);
    let library = page / PAGES;
    let first = 512 + library % 24 * PAGES;
    let within = part as u64 * (PAGE / 4) + (n * 7 % 9 * 64) as u64;
    library as u64 * PART + (first + page % PAGES) as u64 * PAGE + within
}

/// Puts the functions into the libraries, and into the list which of them each program calls.
fn add_functions() {
    let pages = LIBRARIES * PAGES;
    let code = fresh(pages as u64);
    let libraries = MEMORY_AT.libraries.load(super::SeqCst);
    let mut random = Random(77);
    for n in 0..pages {
        let frame = code + n as u64 * PAGE;
        for part in 0..IN_PAGE {
            function_with_sides(frame + place(n * IN_PAGE + part) % PAGE, &mut random);
        }
        let library = (n / PAGES) as u64;
        let page = place(n * IN_PAGE) % PART / PAGE;
        put(libraries + library * PAGE, page, frame | LIBRARY);
    }
    let len = PROGRAMS * CALLS as u64 * 8 / PAGE + 1;
    let list = fresh(len);
    let tables = MEMORY_AT.common.load(super::SeqCst) & 0xffff_ffff_c000;
    for page in 0..len {
        let bits = MEMORY | USER | READ_ONLY | UXN | TABLE;
        put(tables, LIST + page, (list + page * PAGE) | bits);
    }
    for n in 0..PROGRAMS * CALLS as u64 {
        let which = random.next() as usize % (pages * IN_PAGE);
        put(list, n, LIBRARIES_AT + place(which) + CALL);
    }
    settle();
    maintain!("ic ialluis");
}

impl Vcpu {
    /// Is some of the round's programs, until all have begun.
    fn has_some(&mut self) {
        while LEFT.take_one() {
            // Another one may have taken more since, so two may be the same program: then a third one is none's.
            let n = LEFT.get().min(PROGRAMS - 1) as usize;
            let space = self.next_space();
            self.kernel(AT_ENDS);
            space.make();
            space.run(0, PARTS.iter().sum(), || self.kernel(EACH_TIME));
            let list = ((LIST * PAGE - (LIST_AT - LOW)) / 8) as usize + n * CALLS;
            for part in 0..PIECES {
                space.run(list + part * CALLS / PIECES, CALLS / PIECES, || ());
                retain::some(HOLDERS);
                self.kernel(EACH_TIME);
            }
            self.kernel(AT_ENDS);
            space.end();
        }
        THROUGH.add(1);
    }
}
