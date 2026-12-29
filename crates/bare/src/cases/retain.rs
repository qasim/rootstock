//! Threads that count who holds their objects, beside others that only run code, on 8 vCPUs or 14: each object is of its own thread, and nobody
//! else ever touches it.
//!
//! The count is in the object's first word, with where its class is. A holder more or less is a pair of exclusives with a load in between: from
//! that word to the class, and from there a flag that says whether the class has a way of its own for this. So runtimes of languages do it that
//! are built for chips without atomic instructions, for every other line of a program. On a real chip that is some nanoseconds, and nothing to the others.
//!
//! And (`take`) threads that take the first node off one list and put it back. What the store then writes was loaded in between, so a machine that can't
//! watch an address as the chip does has to see to it that nobody else took part meanwhile. It is right only if each node has one owner at a time and
//! all are there at the end.
//!
//! And (`write`) threads that write into a word of their own, by such a pair, what they loaded in between from a place that the word has nothing to do with: a
//! flag of a class, a number that the compiler has put on the stack, and one that the thread has for itself. Compilers make that of an update of a
//! word, and for a chip with atomic instructions the same source looks at the value alone. So that has to be as cheap as counting.
use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering::SeqCst};

use super::common::{Line, together};
use super::now;
use crate::mmu::{Granule, MEMORY as NORMAL, PXN, Tables, UXN, climb, fresh, reach, use_low};
use crate::psci::cpu_off;
use crate::start::{CPUS as CPUS_AT_MOST, number};

static CPUS: Line = Line::new();
/// What they do.
static KIND: Line = Line::new();
const COUNTS: u64 = 0;
const TAKES: u64 = 1;
const WRITES: u64 = 2;
/// The list's first node.
static FIRST: Line = Line::new();
/// How often a node had an owner already, or how many words are wrong.
static TWICE: Line = Line::new();
/// How many of them have objects in each part, which is a fifth of a second.
/// One vCPU is the clock.
const PARTS: [u64; 5] = [0, 1, 2, 4, u64::MAX];
const OBJECTS: u64 = 64;
const PAGE: u64 = 1 << 14;
/// Turns of a loop in a stretch of the others' code, a microsecond or two.
const TURNS: u64 = 1 << 12;

static PART: Line = Line::new();
static DONE: Line = Line::new();
static HELD: Line = Line::new();
static RUN: Line = Line::new();
static MEMORY: Line = Line::new();
static ROOT: Line = Line::new();

pub(crate) fn run(cpus: u64) -> ! {
    CPUS.set(cpus);
    climb(Granule::K16, main)
}

pub(crate) fn takes(cpus: u64) -> ! {
    KIND.set(TAKES);
    run(cpus)
}

pub(crate) fn writes(cpus: u64) -> ! {
    KIND.set(WRITES);
    run(cpus)
}

/// Adds `more` to the word at `at` by three pairs, a third of it each, and puts a flag of the class into it.
fn write(at: *mut u64, class: u64, more: u64) {
    let mut stack = [0_u64; 2];
    // SAFETY: loads and stores of the word, the class and an array on the stack, and registers of its own.
    unsafe {
        asm!(
            // The flag, by the class's address.
            "2: ldxr {word}, [{at}]",
            "ldr {other}, [{class}, #32]",
            "and {other}, {other}, #4",
            "orr {word}, {word}, {other}",
            "add {word}, {word}, {more}",
            "stlxr {failed:w}, {word}, [{at}]",
            "cbnz {failed:w}, 2b",
            // By way of the stack.
            "str {more}, [{stack}]",
            "3: ldxr {word}, [{at}]",
            "str {word}, [{stack}, #8]",
            "ldr {other}, [{stack}]",
            "ldr {word}, [{stack}, #8]",
            "add {word}, {word}, {other}",
            "stxr {failed:w}, {word}, [{at}]",
            "cbnz {failed:w}, 3b",
            // The thread's own.
            "4: ldaxr {word}, [{at}]",
            "mrs {other}, tpidrro_el0",
            "ldr {other}, [{other}]",
            "add {word}, {word}, {other}",
            "stlxr {failed:w}, {word}, [{at}]",
            "cbnz {failed:w}, 4b",
            at = in(reg) at, class = in(reg) class, more = in(reg) more, stack = in(reg) stack.as_mut_ptr(),
            word = out(reg) _, other = out(reg) _, failed = out(reg) _,
            options(nostack)
        );
    };
}

/// Until the part is over. How many pairs it did.
fn has_words(part: u64) -> u64 {
    const MORE: u64 = 8;
    let own = MEMORY.get() + number() as u64 * PAGE;
    // What the thread has for itself.
    // SAFETY: memory of ours.
    unsafe { reach::<u64>(own + OBJECTS * 64).write_volatile(MORE) };
    set!("tpidrro_el0", own + OBJECTS * 64);
    let word = |n: u64| (own + n * 64) as *mut u64;
    // SAFETY: as above.
    (0..OBJECTS).for_each(|n| unsafe { word(n).write_volatile(0) });
    let mut turns = 0;
    while PART.get() == part {
        (0..OBJECTS).for_each(|n| write(word(n), MEMORY.get(), MORE));
        turns += 1;
    }
    for n in 0..OBJECTS {
        // SAFETY: as above.
        let found = unsafe { word(n).read_volatile() };
        TWICE.add(u64::from(turns != 0 && found != (3 * MORE * turns) | 4));
    }
    3 * OBJECTS * turns
}

/// The list's first node, which is no longer in it, or 0.
fn take() -> u64 {
    let node;
    // SAFETY: loads and stores of a static and of the list's nodes, which are memory of ours, and registers of its own.
    unsafe {
        asm!(
            "2: ldaxr {node}, [{first}]",
            "cbz {node}, 3f",
            "ldr {next}, [{node}]",
            "stxr {failed:w}, {next}, [{first}]",
            "cbnz {failed:w}, 2b",
            "b 4f",
            "3: clrex",
            "4:",
            first = in(reg) FIRST.at(), node = out(reg) node, next = out(reg) _, failed = out(reg) _, options(nostack)
        );
    };
    node
}

/// Puts it in front of the list.
fn give(node: u64) {
    // SAFETY: as above.
    unsafe {
        asm!(
            "ldr {old}, [{first}]",
            "2: str {old}, [{node}]",
            "3: ldxr {now}, [{first}]",
            "cmp {now}, {old}",
            "b.ne 4f",
            "stlxr {failed:w}, {node}, [{first}]",
            "cbnz {failed:w}, 3b",
            "b 5f",
            "4: clrex",
            "mov {old}, {now}",
            "b 2b",
            "5:",
            first = in(reg) FIRST.at(), node = in(reg) node, old = out(reg) _, now = out(reg) _, failed = out(reg) _,
            options(nostack)
        );
    };
}

/// Until the part is over. How many nodes it took and gave back.
fn has_nodes(part: u64) -> u64 {
    let mut done = 0;
    while PART.get() == part {
        let node = take();
        if node == 0 {
            continue;
        }
        // SAFETY: the node's second word, which only atomic accesses are to.
        let owner = unsafe { AtomicU64::from_ptr((node + 8) as *mut u64) };
        TWICE.add(owner.swap(1, SeqCst));
        owner.store(0, SeqCst);
        give(node);
        done += 1;
    }
    done
}

/// Adds `more` to the count of the object at `at`. Classes and objects are at addresses below 2^47.
fn count(at: *mut u64, more: u64) {
    // SAFETY: loads and stores of the object and its class, which are memory of ours, and registers of its own.
    unsafe {
        asm!(
            "2: ldxr {word}, [{at}]",
            "and {class}, {word}, #0x7ffffffffff8",
            "ldr {flag}, [{class}, #32]",
            "tbz {flag:w}, #2, 3f",
            "tbz {word:w}, #0, 3f",
            "add {flag}, {word}, {more}",
            "stlxr {word:w}, {flag}, [{at}]",
            "cbnz {word:w}, 2b",
            "b 4f",
            "3: clrex",
            "4:",
            at = in(reg) at, more = in(reg) more, word = out(reg) _, class = out(reg) _, flag = out(reg) _,
            options(nostack)
        );
    };
}

/// Until the part is over. How many holders it counted.
fn has_objects(part: u64) -> u64 {
    let own = MEMORY.get() + number() as u64 * PAGE;
    let class = MEMORY.get();
    let mut done = 0;
    for n in 0..OBJECTS {
        // SAFETY: memory of ours.
        unsafe { reach::<u64>(own + n * 64).write_volatile(class | 1 | 1 << 56) };
    }
    while PART.get() == part {
        for n in 0..OBJECTS {
            let at = (own + n * 64) as *mut u64;
            count(at, 1 << 56);
            count(at, (1_u64 << 56).wrapping_neg());
        }
        done += 2 * OBJECTS;
    }
    done
}

fn runs_code(part: u64) -> u64 {
    let mut done = 0;
    while PART.get() == part {
        // SAFETY: it counts down a register.
        unsafe {
            asm!(".balign 64", "2: subs {n}, {n}, #1", "b.ne 2b", n = inout(reg) TURNS => _, options(nomem, nostack))
        };
        done += 1;
    }
    done
}

extern "C" fn main() {
    let cpus = CPUS.get();
    // The class, whose flag is set, and a page of objects for each vCPU.
    let memory = fresh(cpus + 1);
    // SAFETY: memory of ours.
    unsafe { reach::<u64>(memory + 32).write_volatile(4) };
    MEMORY.set(memory);
    // Addresses of the low half, as a program's are, or the mask would take more than the count off them.
    let low = Tables::new(Granule::K16);
    for page in 0..=cpus {
        let at = memory + page * PAGE;
        low.map(at, 3, at, NORMAL | PXN | UXN);
    }
    ROOT.set(low.root);
    let takes = KIND.get() == TAKES;
    if takes {
        use_low(low.root);
        for n in 0..OBJECTS {
            give(memory + PAGE + n * 64);
        }
    }
    together(cpus);
    let hz = read!("cntfrq_el0");
    let wait = |ticks: u64| {
        let since = now();
        while now() - since < ticks {
            core::hint::spin_loop();
        }
    };
    let mut counted = 0;
    for (n, &having) in PARTS.iter().enumerate() {
        let having = having.min(cpus - 1);
        HELD.set(0);
        RUN.set(0);
        DONE.set(0);
        let since = now();
        PART.set(n as u64 + 1);
        wait(hz / 5);
        PART.set(0);
        let tenths = u128::from(now() - since) * 10_000_000_000 / u128::from(hz);
        DONE.wait_for(|done| done == cpus - 1);
        // The time that a vCPU had for each. All of it if nothing was done.
        let tell = |what: &str, vcpus: u64, done: u64| {
            let each = tenths * u128::from(vcpus) / u128::from(done.max(1));
            say!(
                "{having} of {cpus} have objects, {what}: {}.{} ns",
                each / 10,
                each % 10
            );
        };
        if having > 0 {
            let what = match KIND.get() {
                COUNTS => "a holder counted",
                TAKES => "a node taken and put back",
                _ => "a word written",
            };
            tell(what, having, HELD.get());
        }
        if having < cpus - 1 {
            tell(
                "a stretch of the others' code",
                cpus - 1 - having,
                RUN.get(),
            );
        }
        counted += HELD.get();
    }
    PART.set(PARTS.len() as u64 + 1);
    if takes {
        let mut left = 0;
        while take() != 0 {
            left += 1;
        }
        let twice = TWICE.get();
        say!("{counted} nodes taken, {twice} with an owner, and {left} of {OBJECTS} left");
    } else if KIND.get() == WRITES {
        let wrong = TWICE.get();
        say!("{wrong} words are wrong; {counted} words written");
    } else {
        say!("{counted} holders counted");
    }
}

pub(crate) fn other() -> ! {
    use_low(ROOT.get());
    let me = number() as u64;
    for (n, &having) in PARTS.iter().enumerate() {
        let part = n as u64 + 1;
        PART.wait_for(|now| now >= part);
        if me <= having {
            HELD.add(match KIND.get() {
                COUNTS => has_objects(part),
                TAKES => has_nodes(part),
                _ => has_words(part),
            });
        } else {
            RUN.add(runs_code(part));
        }
        DONE.add(1);
    }
    cpu_off()
}

/// An object of each vCPU's for [`some`], and the class of all, whose flag is set. An object says how far its class is from [`CLASS`], as these
/// are at addresses of the high half.
static OBJECTS_OF: [Line; CPUS_AT_MOST] = [const { Line::new() }; CPUS_AT_MOST];
static CLASS: AtomicU64 = AtomicU64::new(4);

/// So many holders more and less by turns, of an object of this vCPU's: what a program does all along while it does something else.
pub(crate) fn some(times: u64) {
    let object = OBJECTS_OF[number()].at();
    for n in 0..times {
        let more = if n % 2 == 0 {
            1 << 32
        } else {
            (1_u64 << 32).wrapping_neg()
        };
        // SAFETY: loads and stores of the object and its class, which are memory of ours, and registers of its own.
        unsafe {
            asm!(
                "2: ldxr {word}, [{at}]",
                "add {class}, {class}, {word:w}, uxtw",
                "ldr {flag}, [{class}]",
                "tbz {flag:w}, #2, 3f",
                "add {flag}, {word}, {more}",
                "stlxr {word:w}, {flag}, [{at}]",
                "cbnz {word:w}, 2b",
                "b 4f",
                "3: clrex",
                "4:",
                at = in(reg) object, more = in(reg) more, class = inout(reg) CLASS.as_ptr() => _, word = out(reg) _, flag = out(reg) _,
                options(nostack)
            );
        }
    }
}
