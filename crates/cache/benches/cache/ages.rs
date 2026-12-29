//! A cache that ages as in a long run of macOS with little memory (`-- ages`): what a way back behind a `TLBI` of all goes over, minute by minute.
//!
//! macOS takes the entries of pages that nobody has used lately out of all tables, to have the memory or to see who uses them, and names
//! each in a `TLBI`. The next one to come there puts it into his own tables alone, with the same frame or another. Programs with other tables of
//! the libraries lack it until they come there as well, and no `TLBI` tells of that. So pages come and go in one set of tables and not in
//! the other, which parts runs, again and again.
//!
//! Nothing here goes by the clock or by chance: two goes on the same code give the same counts. The times are of the end alone.

use super::{
    At, Bench, CODE, COPY, EXIT_STUB, LIBRARIES, areas, become_unit, exit, fail, marks, mix,
    print_row, template,
};
use cache::{Asked, Cache, Found, Image, Key, Level, Look, Mapping, Moment, PAGE, Said, Walks};
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use unit::{Ctx, SpaceId};

const CPUS: usize = 4;
/// Sets of tables for the libraries, each with frames of its own for some of them.
const SETS: usize = 2;
const TABLES: usize = 60;
const IN_TABLE: usize = (32 << 20) / PAGE as usize;
/// The pages of code in a table that anybody ever runs.
const PAGES_IN_TABLE: usize = 600;
const PAGES: usize = TABLES * PAGES_IN_TABLE;
const PROGRAMS: usize = 60;

const MINUTES: usize = 30;
/// One way back for some twenty of macOS's.
const TURNS_A_MINUTE: usize = 100;
/// A program goes to so many pages in its turn.
const PAGES_A_TURN: usize = 60;
/// And is mostly at some of so many.
const HOT: usize = 150;
/// So many entries are taken away in a turn, and none of a page that somebody was at in so many turns.
const TAKEN_A_TURN: usize = 6;
const LATELY: usize = 200;

/// The tables, and what is known of the pages.
struct Memory {
    /// Of each set a table of the tables, and those. An entry is a frame, or 0.
    words: Vec<AtomicUsize>,
    /// For each 4 KiB of them a number that is another one once somebody has written there.
    written: Vec<AtomicU64>,
}

const IN_SET: usize = (TABLES + 1) * IN_TABLE;

/// Where a page lies: every third entry or so.
fn place(page: usize) -> (usize, usize) {
    let (table, n) = (page / PAGES_IN_TABLE, page % PAGES_IN_TABLE);
    (table, n * IN_TABLE / PAGES_IN_TABLE)
}

fn va(page: usize) -> u64 {
    let (table, at) = place(page);
    LIBRARIES + (table * IN_TABLE + at) as u64 * PAGE
}

impl Memory {
    fn new() -> Memory {
        let words: Vec<AtomicUsize> = (0..SETS * IN_SET).map(|_| AtomicUsize::new(0)).collect();
        let written = (0..words.len() / 512 + 1).map(|_| AtomicU64::new(8));
        Memory {
            written: written.collect(),
            words,
        }
    }

    fn word(set: usize, page: usize) -> usize {
        let (table, at) = place(page);
        set * IN_SET + (table + 1) * IN_TABLE + at
    }

    fn entry(&self, set: usize, page: usize) -> usize {
        self.words[Memory::word(set, page)].load(Ordering::Relaxed)
    }

    fn write(&self, set: usize, page: usize, frame: usize) {
        let at = Memory::word(set, page);
        self.words[at].store(frame, Ordering::Relaxed);
        self.written[at / 512].fetch_add(8, Ordering::Release);
    }
}

/// What a vCPU's walks find by one set.
struct By<'a>(&'a Memory, usize);

impl By<'_> {
    fn table(&self, va: u64) -> usize {
        self.1 * IN_SET + (((va - LIBRARIES) >> 25) as usize + 1) * IN_TABLE
    }

    fn entry(&self, table: usize, at: u16) -> u64 {
        self.0.words[table + usize::from(at)].load(Ordering::Relaxed) as u64
    }
}

impl Walks for By<'_> {
    fn look(&mut self, pages: &mut [Asked]) {
        for page in pages {
            let va = page.key.va_page;
            let (table, at) = (self.table(va), (va >> 14) as u16 & 0x7ff);
            let says = self.entry(table, at);
            let is_its = says == page.key.frame;
            page.found = is_its.then_some(Mapping {
                global: true,
                ..Mapping::PAGE
            });
            page.entry = is_its.then_some(Said {
                table: table as u64,
                means: 0,
                at,
                says,
            });
        }
    }

    fn compare(&mut self, looks: &mut [Look]) {
        for Look { says, is_same } in looks {
            *is_same = says.tables.iter().try_fold(true, |all, its| {
                let table = self.table(its.va);
                let word = |at: u16| {
                    let written = &self.0.written[(table + usize::from(at)) / 512];
                    Some(written.load(Ordering::Acquire))
                };
                (table as u64 == its.table)
                    .then(|| all & its.is_same(word, |at| Some(self.entry(table, at))))
            });
        }
    }
}

/// The pages of a program: some are for all, most for one in twenty.
fn has(program: usize, page: usize) -> bool {
    let wanted = match mix(page) % 16 {
        0 => 900,
        1..4 => 200,
        _ => 40,
    };
    mix(program << 32 | page) % 1000 < wanted
}

/// How often a vCPU came to a gate without the mark.
fn shut(tally: &cache::Tally) -> u64 {
    tally.asks.iter().map(|(times, _)| times).sum()
}

/// Where the code of a page goes: to one nearby, and to one that many call.
fn calls(page: usize) -> [usize; 2] {
    let near = page / PAGES_IN_TABLE * PAGES_IN_TABLE + mix(page) % PAGES_IN_TABLE;
    [near, mix(mix(page) % 2000) % PAGES]
}

/// Whether an exit of a unit leads anywhere but to its own stub.
fn is_linked(found: Found, index: usize) -> bool {
    let at = found.host + (CODE - [13, 5][index] + 1) as u64;
    // SAFETY: the unit stays until this vCPU is quiet, and its displacement is written in one store.
    let distance = unsafe { &*(at as *const AtomicI32) };
    let to = (at + 4).wrapping_add_signed(distance.load(Ordering::Acquire).into());
    to != found.host + (CODE + index * EXIT_STUB) as u64
}

pub(super) fn ages() {
    let memory = Memory::new();
    let (at, [user, kernel, user_tables, kernel_tables]) = areas([64, 1, 16, 1]);
    let level = |code, tables| Level { code, tables };
    let (user, kernel) = (level(user, user_tables), level(kernel, kernel_tables));
    let b = Bench {
        cache: Cache::new(user, kernel, CPUS, super::TABLE_ENTRIES).marking(marks(CPUS)),
        at: At(at),
    };
    let mut template = template();
    become_unit(&mut template, 0);
    let mut image = |page: usize| {
        for (exit, target) in template.exits.iter_mut().zip(calls(page)) {
            exit.target = va(target).wrapping_sub(va(page)).cast_signed();
        }
        Image::new(&template, &COPY).unwrap_or_else(|_| fail("the template is no unit"))
    };
    let own: Vec<Vec<usize>> = (0..PROGRAMS)
        .map(|program| (0..PAGES).filter(|&page| has(program, page)).collect())
        .collect();
    // One library in eight is another one in the second set. A frame that is given away has another number from then on.
    let is_other = |page: usize| mix(page / PAGES_IN_TABLE) % 8 == 0;
    let mut frames: Vec<usize> = (1..=SETS * PAGES).map(|n| n * PAGE as usize).collect();
    let mut next = (frames.len() + 1) * PAGE as usize;
    let of = |set: usize, page: usize| page + if is_other(page) { set * PAGES } else { 0 };
    // The turn in which somebody was at it last.
    let mut used = vec![0_usize; PAGES];
    let mut hand = 0;
    let mut times = Vec::new();
    let (mut backs, mut finds, mut takes) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let mut by_then = Duration::ZERO;
    let (mut links, mut links_before, mut linking) = (0_u64, 0, Duration::ZERO);
    println!(
        "{:<8}{:>28}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}",
        "minute",
        "runs a way back: had, other",
        "splits",
        "pages",
        "slept",
        "awake",
        "shut",
        "links"
    );
    let mut before = b.cache.tally();
    for turn in 1..=MINUTES * TURNS_A_MINUTE {
        let cpu = turn % CPUS;
        // Some programs run most of the time.
        let program = (mix(turn) % PROGRAMS) * (mix(turn + 1) % PROGRAMS) / PROGRAMS;
        let set = usize::from(program % 4 == 3);
        b.cache.quiet(cpu);
        let _: Moment = b
            .cache
            .forget(Some(cpu), SpaceId(0)..=SpaceId::GLOBAL, 0..=u64::MAX);
        let its = &own[program];
        for n in 0..PAGES_A_TURN {
            // Three of four are among those that it is at all the time, which are others after some minutes. The rest is anywhere.
            let page = if n % 4 < 3 {
                let round = turn / (4 * TURNS_A_MINUTE);
                let hot = mix(turn << 8 | n) % HOT;
                its[mix((round << 8 | program) << 16 | hot) % its.len()]
            } else {
                its[mix(turn << 8 | n) % its.len()]
            };
            used[page] = turn;
            let frame = frames[of(set, page)];
            if memory.entry(set, page) != frame {
                memory.write(set, page, frame);
            }
            let key = Key {
                frame: frame as u64,
                va_page: va(page),
                ctx: Ctx(0),
            };
            let walks = &mut By(&memory, set);
            let mut find = |key: &Key, walks: &mut By<'_>| {
                let begin = Instant::now();
                let found = b.cache.find_by(cpu, key, 0, b.cache.now(), walks);
                finds += begin.elapsed();
                found
            };
            let found = loop {
                if let Some(found) = find(&key, walks) {
                    break found;
                }
                if let Err(error) = b.cache.place(key, b.cache.now(), None, &image(page), &b.at) {
                    fail(&format!("page {page}: {error:?}"));
                }
            };
            if n == 0 {
                let begin = Instant::now();
                b.cache.give_back_taken(cpu, walks);
                backs += begin.elapsed();
                if turn > (MINUTES - 1) * TURNS_A_MINUTE {
                    times.push(begin.elapsed().as_nanos() as f64);
                }
            }
            // It goes on to the others that it has.
            for (index, to) in calls(page).into_iter().enumerate() {
                let frame = frames[of(set, to)];
                if memory.entry(set, to) != frame || is_linked(found, index) {
                    continue;
                }
                let key = Key {
                    frame: frame as u64,
                    va_page: va(to),
                    ctx: Ctx(0),
                };
                if let Some(to) = find(&key, walks) {
                    let begin = Instant::now();
                    links += u64::from(b.cache.link(exit(found, index), to));
                    linking += begin.elapsed();
                }
            }
        }
        let mut left = TAKEN_A_TURN;
        for _ in 0..PAGES {
            hand = (hand + 7) % PAGES;
            let is_there = (0..SETS).any(|set| memory.entry(set, hand) != 0);
            if !is_there || used[hand] + LATELY > turn {
                continue;
            }
            (0..SETS).for_each(|set| memory.write(set, hand, 0));
            let its = va(hand);
            let begin = Instant::now();
            let _: Moment = b.cache.unmark(None, its..=its + PAGE - 1);
            takes += begin.elapsed();
            // Of half of them the memory goes as well.
            if mix(turn + hand) % 2 == 0 {
                for set in 0..SETS {
                    let frame = &mut frames[of(set, hand)];
                    let _: Moment = b.cache.drop_frame(*frame as u64);
                    (*frame, next) = (next, next + PAGE as usize);
                }
            }
            left -= 1;
            if left == 0 {
                break;
            }
        }
        if turn % (TURNS_A_MINUTE * 3) == 0 || turn == TURNS_A_MINUTE {
            let now = b.cache.tally();
            let given = [0, 1, 2].map(|n| (now.given_back[n] - before.given_back[n]) as f64);
            println!(
                "{:<8}{:>17.0}{:>11.0}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}",
                turn / TURNS_A_MINUTE,
                given[1] / given[0],
                given[2] / given[0],
                now.split[0] - before.split[0],
                now.split[1] - before.split[1],
                now.slept - before.slept,
                now.pages - now.asleep,
                shut(&now) - shut(&before),
                links - links_before,
            );
            links_before = links;
            if turn == (MINUTES - 3) * TURNS_A_MINUTE {
                by_then = backs + finds + linking + takes;
            }
            before = now;
        }
    }
    let all = backs + finds + linking + takes;
    let last = all - by_then;
    println!(
        "ways back {backs:.0?}, page finds {finds:.0?}, links {linking:.0?}, TLBIs of a page {takes:.0?}, together {all:.0?}, {last:.1?} of it in the last three minutes"
    );
    print_row("a way back in the last minute, ns", &mut times);
}
