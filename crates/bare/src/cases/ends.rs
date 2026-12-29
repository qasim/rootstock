//! Many programs take turns on each of four vCPUs, all with the same libraries, while others end all the time.
//!
//! As a program ends, a kernel does `TLBI`s for its ASID and for all that it had, gigabytes of libraries too. Their pages are global,
//! so each `TLBI` says something of every program's, although nothing has changed there. A machine that keeps tables of its own
//! has to look after that, at the latest as it comes back to a program. It has hundreds of tables for each, one for each 2 MiB
//! where it used something, and the next `TLBI` comes long before it has been to all programs.
//!
//! The same machine has to look after a program's own `TLBI`s while it is away, as another vCPU runs a thread of it. They are for a
//! page here and there, and say nothing of all that lies between.
use core::arch::asm;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

use crate::cases::{Samples, is_counted, now};
use crate::mmu::{
    Granule, MEMORY, NOT_GLOBAL, PXN, READ_ONLY, TABLE, Tables, USER, UXN, VALID, WIDE, climb,
    fresh, reach, use_low,
};
use crate::psci::{cpu_off, off};

const CPUS: usize = 4;
const PROGRAMS: usize = 48;
const PAGE: u64 = 1 << 14;
/// What a table of the last level is for, and 2 MiB of it.
const PART: u64 = 1 << 25;
const PIECE: u64 = 1 << 21;
/// The libraries: so many tables, and of each 2 MiB that some program uses. Each program uses one of these in each table, as one in
/// macOS has some 110 tables of 2 MiB for them.
const PARTS: u64 = 120;
const PIECES: u64 = 8;
/// Of each of these it uses two pages, so far from each other.
const APART: u64 = 23;
const PLACES: u64 = PARTS * PIECES;
const LOW: u64 = 0x10_0000_0000;
/// A page that each program has for itself.
const OWN: u64 = LOW + 130 * PART;
/// Below the libraries, where a program has nothing now.
const BELOW: u64 = LOW - 4 * PART;
/// The ASID of programs that end.
const ENDED: u64 = 0xfff0;
/// How many programs a vCPU goes to until it has one end. The others do so too, each in its turn.
const EACH: usize = 2 * PROGRAMS;
const TURNS: usize = 60;
/// Pages of libraries that a program reads when it is back.
const READ: u64 = 10;
/// What a program does before the next one comes: so much memory that it reads.
const OTHER_DATA: u64 = 1 << 20;

static ROOTS: [AtomicU64; PROGRAMS] = [const { AtomicU64::new(0) }; PROGRAMS];
static DATA: AtomicU64 = AtomicU64::new(0);
/// The vCPUs that have been to all programs, and whether the first one has seen enough.
static READY: AtomicU64 = AtomicU64::new(0);
static IS_OVER: AtomicBool = AtomicBool::new(false);
static ENDS: AtomicU64 = AtomicU64::new(0);
/// The libraries' tables, and whether some of them are written before a program ends: a kernel puts in pages that a program uses for
/// the first time, and makes notes of what was used.
static LIBRARIES: [AtomicU64; PARTS as usize] = [const { AtomicU64::new(0) }; PARTS as usize];
static IS_WRITTEN: AtomicBool = AtomicBool::new(false);
/// So many are written each time, of twice as many. In a login a tenth of what a `TLBI` names had been.
const WRITTEN: u64 = 12;

pub(crate) fn run() -> ! {
    climb(Granule::K16, main)
}

/// The first page that a program uses in one of the [`PLACES`]. The tables that the machine has are apart, as in a real program.
const fn page_at(place: u64) -> u64 {
    let (part, piece) = (place / PIECES, place % PIECES);
    LOW + part * PART + (piece * 2 + part % 2) * PIECE + (place * 7 % 90) * PAGE
}

/// One of the [`PARTS`] places that a program uses.
const fn place_of(program: u64, part: u64) -> u64 {
    part * PIECES + (program + part) % PIECES
}

fn make() {
    DATA.store(fresh(OTHER_DATA / PAGE * CPUS as u64), SeqCst);
    let frame = fresh(1);
    let library = frame | MEMORY | USER | TABLE | PXN | UXN | READ_ONLY;
    let tables = [0; PARTS as usize].map(|_| fresh(1));
    for place in 0..PLACES {
        let table = tables[(place / PIECES) as usize];
        LIBRARIES[(place / PIECES) as usize].store(table, SeqCst);
        for va in [page_at(place), page_at(place) + APART * PAGE] {
            // SAFETY: an entry of a table of ours, which nothing uses yet.
            unsafe { reach::<u64>(table + va % PART / PAGE * 8).write_volatile(library) };
        }
    }
    for root in &ROOTS {
        let program = Tables::new(Granule::K16);
        for (part, table) in (0..).zip(tables) {
            program.set(LOW + part * PART, 2, table | VALID | TABLE);
        }
        let own = MEMORY | USER | PXN | UXN | NOT_GLOBAL;
        program.map(OWN, 3, fresh(1), own);
        root.store(program.root, SeqCst);
    }
}

fn read(at: u64) {
    if WIDE {
        // A kernel's plain access to a program's page is done by hand there, and that isn't what is asked here.
        // SAFETY: as below.
        unsafe { asm!("ldtr {0}, [{0}]", inout(reg) at => _, options(nostack, readonly)) };
        return;
    }
    // SAFETY: a page that is mapped, or memory of ours.
    unsafe { (at as *const u64).read_volatile() };
}

/// A program ends: `TLBI`s for all its addresses, 4 GiB from the first library on and what it had for itself.
fn end() {
    if IS_WRITTEN.load(SeqCst) {
        let since = ENDS.load(SeqCst);
        for n in 0..WRITTEN {
            let part = (since + n) % (2 * WRITTEN) * 5;
            // An entry that is not in use, near one that is.
            let page = (page_at(part * PIECES) % PART / PAGE + 1) * 8;
            let at = LIBRARIES[part as usize].load(SeqCst) + page;
            // SAFETY: a table of ours.
            unsafe { reach::<u64>(at).write_volatile(0) };
        }
    }
    for (from, size) in [(LOW, 3 << 44 | 3 << 39), (OWN, 2 << 44)] {
        let range = ENDED << 48 | 2 << 46 | size | from >> 14;
        maintain!(".arch_extension tlb-rmi\ntlbi rvae1is", range);
    }
    ENDS.fetch_add(1, SeqCst);
}

struct Vcpu {
    cpu: usize,
    /// How many programs it has been to.
    visits: usize,
    /// Whether what the CPU counts is to be of programs' ends alone.
    counts: bool,
}

/// Ticks: of the ways back to programs, of the pages read then, and of a program's end.
#[derive(Default)]
struct Took {
    back: u64,
    pages: u64,
    end: u64,
}

impl Vcpu {
    fn next(&self) -> usize {
        (self.visits + self.cpu * PROGRAMS / CPUS) % PROGRAMS
    }

    fn go(&mut self) -> usize {
        let program = self.next();
        self.visits += 1;
        let root = ROOTS[program].load(SeqCst);
        set!("ttbr0_el1", root | (program as u64 + 1) << 48);
        read(OWN);
        program
    }

    /// Goes to every program once or more, and reads all the pages that they use.
    fn begin(&mut self) {
        set!("tcr_el1", read!("tcr_el1") | 1 << 36);
        use_low(read!("ttbr0_el1") & 0xffff_ffff_f000);
        for _ in 0..2 * PROGRAMS {
            let program = self.go() as u64;
            for part in 0..PARTS {
                let place = place_of(program, part);
                read(page_at(place));
                read(page_at(place) + APART * PAGE);
            }
        }
        READY.fetch_add(1, SeqCst);
        while READY.load(SeqCst) < CPUS as u64 {
            core::hint::spin_loop();
        }
    }

    /// Goes to all programs that take turns once.
    fn turn(&mut self) -> Took {
        let mut took = Took::default();
        let data = DATA.load(SeqCst) + self.cpu as u64 * OTHER_DATA;
        for _ in 0..PROGRAMS {
            for at in (data..data + OTHER_DATA).step_by(64) {
                // SAFETY: memory of ours.
                unsafe { reach::<u64>(at).read_volatile() };
            }
            let since = now();
            let program = self.go() as u64;
            let back = now();
            for n in 0..READ {
                let part = (program * 31 + self.visits as u64 + n * 33) % PARTS;
                read(page_at(place_of(program, part)));
            }
            took.back += back - since;
            took.pages += now() - back;
            if (self.visits + self.cpu * EACH / CPUS).is_multiple_of(EACH) {
                if self.counts {
                    say!("skip 0");
                }
                let since = now();
                end();
                took.end += now() - since;
                if self.counts {
                    say!("turn 1");
                }
            }
        }
        took
    }

    /// Programs' ends as above, for what the CPU counts of them and of nothing between.
    fn ends_alone(&mut self, name: &'static str) {
        self.counts = true;
        say!("begin {name}");
        let mut end = Samples::beside(name);
        for _ in 0..TURNS {
            let took = self.turn();
            if took.end != 0 {
                end.add(took.end, 1);
            }
        }
        say!("skip 0");
        say!("end 0");
        self.counts = false;
        end.tell();
    }
}

extern "C" fn main() {
    make();
    for cpu in 1..CPUS as u64 {
        crate::psci::start(cpu);
    }
    let mut vcpu = Vcpu {
        cpu: 0,
        visits: 0,
        counts: false,
    };
    vcpu.begin();
    for _ in 0..4 {
        vcpu.turn();
    }
    for (is_written, names) in [
        (
            false,
            [
                "a way back as others end",
                "a page of a library behind it",
                "a program's end",
                "a program's end alone",
            ],
        ),
        (
            true,
            [
                "a way back as others end, some tables written",
                "a page of a library behind it, some tables written",
                "a program's end, some tables written",
                "a program's end alone, some tables written",
            ],
        ),
    ] {
        IS_WRITTEN.store(is_written, SeqCst);
        vcpu.turn();
        let ends = ENDS.load(SeqCst);
        let mut back = Samples::begin(names[0]);
        let mut pages = Samples::beside(names[1]);
        let mut end = Samples::beside(names[2]);
        for _ in 0..TURNS {
            let took = vcpu.turn();
            back.add(took.back, PROGRAMS as u64);
            pages.add(took.pages, PROGRAMS as u64 * READ);
            if took.end != 0 {
                end.add(took.end, 1);
            }
        }
        let ends = ENDS.load(SeqCst) - ends;
        back.tell();
        pages.tell();
        end.tell();
        let visits = TURNS * PROGRAMS;
        say!("{ends} programs ended on all vCPUs while this one went to {visits}");
        if !is_counted() {
            vcpu.ends_alone(names[3]);
        }
    }
    IS_OVER.store(true, SeqCst);
    while READY.load(SeqCst) != 1 {
        core::hint::spin_loop();
    }
    let mut back = Samples::begin("a way back to a program that has changed pages of its own");
    let mut change = Samples::beside("a TLBI for one of them");
    for _ in 0..TURNS {
        let (mut ticks, mut changes) = (0, 0);
        for _ in 0..PROGRAMS {
            // One of its threads on another vCPU does it: below its libraries and above them, nothing between.
            let begun = now();
            for va in [BELOW, OWN + 3 * PAGE] {
                let asid = vcpu.next() as u64 + 1;
                maintain!("tlbi vale1is", asid << 48 | va >> 12);
            }
            let since = now();
            vcpu.go();
            changes += since - begun;
            ticks += now() - since;
        }
        back.add(ticks, PROGRAMS as u64);
        change.add(changes, 2 * PROGRAMS as u64);
    }
    back.tell();
    change.tell();
    off()
}

pub(crate) fn other(cpu: usize) -> ! {
    let mut vcpu = Vcpu {
        cpu,
        visits: 0,
        counts: false,
    };
    vcpu.begin();
    while !IS_OVER.load(SeqCst) {
        vcpu.turn();
    }
    READY.fetch_sub(1, SeqCst);
    cpu_off()
}
