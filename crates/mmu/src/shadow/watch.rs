//! Which of ARM's tables somebody has written since they were compared with the x86 ones.
//!
//! A kernel does a `TLBI` of all for one CPU at most switches between programs, for tables of which nearly none
//! has changed. So each page of the ARM system's memory that has tables of the last level is **kept**: a vCPU
//! that keeps it has no mapping in use by which it could write there. What an ARM CPU does to it faults, once, and is
//! then known before it is done:
//!
//! 1. **Each page has one word** that all vCPUs share: how many of them keep it, and how often one has stopped
//!    to. A vCPU that is about to write to one that it keeps, by a mapping or by hand, first stops to keep it, with one
//!    locked addition to that word. So whoever sees what it wrote, or anything that it did later, sees another
//!    word: x86 keeps the order of stores.
//! 2. **A table of ours remembers** which of ARM's it was compared with, and that word as it was before the first
//!    entry was read, if all vCPUs kept the page. While the word is the same, nobody has written there. An
//!    entry that is made later is read from the same table, or the table of ours forgets what it remembers.
//!    ARM's tables above the last level are kept too where the high half goes by them ([`places`](super::places)). A program's are
//!    walked each time, and there are few.
//! 3. **A vCPU keeps a page** only when it has no mapping in the tables in use that writes there, nor its TLB.
//!    The mappings that are [`WITHHELD`] stand for one that ARM lets write. Those that write to a page which the vCPU
//!    is [to keep](Watch::is_wanted) are listed, and at its next `TLBI` of all they are withheld again.
//! 4. **Whoever finds a table the same many times** says so in a log, which each vCPU reads now and then. To keep a page costs
//!    a [pass](Pass) over all the vCPU's mappings, so one begins once the comparisons have cost as much. A page that is
//!    written again and again is no table, or a busy one: the vCPU [lets go](LetGo) of it, for longer each time, and remembers which
//!    mappings write there, so that it needs no pass to take it up again.
//! 5. **A pass goes in slices**, as the vCPU hears no interrupt meanwhile: one at each `TLBI` of all, change of tables or sleep. From
//!    its beginning new entries are withheld from its pages. Not before it has been through all tables and the TLB is empty are
//!    they kept, and until then nobody counts on them.
//! 6. **What is a table no more isn't kept for ever.** A page that a table was in soon has something else, and nobody says so. A
//!    block of 2 MiB with a page that is to be kept has a table of its own, and macOS had tables sooner or later in most of its
//!    memory: of 1,886 blocks 378 still had one after 16 minutes. So a page isn't taken up unless it [has a table](has_table) then, and a pass looks at
//!    those that are to be kept before it goes through the vCPU's tables: without one they are not to be any more. A block without any becomes
//!    [whole again](Shadow::make_whole). To take a page out is never wrong: a vCPU stops to keep it first, as before a write, and if it is a
//!    table after all, it is compared each time until somebody asks for it again.
//!
//! **Devices** are not seen when they write. A table that something leads to is written by a CPU alone. What a device has
//! written before that is no matter: nothing here has been compared with it.
use super::{
    ABOUT, ADDRESS, ARM_ADDRESS, ARM_GLOBAL, Hardware, LARGE, LARGE_BITS, LINE, LINK, NONE,
    NoFrame, PAGE_BITS, PART_OF, PRESENT, SEEN, SPLIT, STATE, Shadow, TOP, USED, USER, View, WORDS,
    WRITE, is_high, many, now, ones, size,
};
use crate::regime::Regime;
use crate::walk::{LastTable, Walker};
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

/// Ours, in an x86 entry: ARM lets it be written, and the CPU is to ask first.
pub(super) const WITHHELD: u64 = 1 << 10;

/// In a page's word: how many vCPUs keep it. Above that is how often one has stopped to.
const KEEPERS: u64 = 0xff;
const STOPPED: u64 = KEEPERS + 1;

/// Entries of the log of pages that are worth it. It may lose some: they are asked for again.
const WANTED: usize = 4096;
/// Shared words: how many were asked for, and the last ones, each one more than the page's number.
pub(super) const SHARED: usize = 1 + WANTED;
/// Mappings that write to pages that are to be kept.
const OPEN: usize = 16;
/// Pages that one access by hand may write.
pub(super) const IN_ONE: usize = 2;
/// The address of an access by hand.
const BY_HAND: u64 = u64::MAX;
/// Pages that one pass is for. The others wait for the next one.
const IN_PASS: usize = 1024;
/// What comparing an ARM table's page with ours looks at: 64 lines of ARM's, and those with entries of four of ours.
const COMPARED: u64 = 128;
/// Pages that this vCPU has let go of and can take up again without a pass, and mappings that write to each.
const LET_GO: usize = 32;
const MAPS: usize = 4;
/// So many blocks at most become whole again at one `TLBI`: a walk for each, and this vCPU hears no interrupt meanwhile.
const WHOLE: usize = 128;
/// A block whose pages were taken out too early rests for at most 2 to the power of this many passes.
const LONGEST: u8 = 6;
/// Pages, and bits of a word, in 2 MiB.
const PAGES: usize = 1 << (LARGE_BITS - PAGE_BITS);
const BITS: usize = u64::BITS as usize;

/// A word for the 4 KiB around ARM physical `at`, if every vCPU keeps them: as long as it is the same, no CPU has written there. Whoever
/// sees what one wrote, or did later, sees another word. It is neither 0 nor all ones.
pub fn unwritten<H: Hardware>(h: &H, shape: &super::Shape, at: u64) -> Option<u64> {
    let word = h.load(shape.states() + h.page(h.guest_physical(at))?);
    (word & KEEPERS == shape.cpus as u64).then_some(word)
}

/// A vCPU's words about `pages` pages: a bit for each that it is to keep, one for each that it does, and one for
/// each 2 MiB with any of the first.
pub(super) const fn words(pages: usize) -> usize {
    2 * (pages / BITS) + (pages / PAGES).div_ceil(BITS)
}

/// A mapping that may write, or an access by hand that has.
#[derive(Clone, Copy, Debug)]
struct Open {
    va: u64,
    page: u32,
    pages: u32,
}

/// A look at all of the vCPU's tables, those in use and the others, for mappings that write to some pages.
#[derive(Debug)]
struct Pass {
    /// Sorted. None: no pass is under way. There is room for all from the start, as nobody may wait for the heap here.
    pages: Vec<u32>,
    /// The next page to be looked at, of all: those that are to be kept come before the tables.
    page: usize,
    /// The high half's next frame and those behind it in their list. New ones come in front of it, and have nothing to look at.
    high: u64,
    /// Then the same of the set of that number, and all of the sets above it.
    set: usize,
    low: u64,
    /// Lines of eight entries that it has looked at.
    lines: u64,
}

/// A page that is to be kept, and isn't for a while as it was written again and again. Only the mappings here write to it, so it can be
/// kept once they are withheld.
#[derive(Clone, Copy, Debug)]
struct LetGo {
    /// `u32::MAX` for a place that is free.
    page: u32,
    /// How often it was let go of.
    times: u32,
    /// Whether it is now, and up to which turn.
    now: bool,
    until: u64,
    /// The addresses of the mappings, all in the high half.
    maps: [u64; MAPS],
    count: usize,
}

impl LetGo {
    const FREE: LetGo = LetGo {
        page: u32::MAX,
        times: 0,
        now: false,
        until: 0,
        maps: [0; MAPS],
        count: 0,
    };
}

/// How long the pages of 2 MiB are left alone after some of them were taken out.
#[derive(Clone, Copy, Debug)]
struct Rest {
    /// The pass that did it.
    last: u32,
    /// 2 to the power of so many passes later they are looked at again. If one is asked for soon after they were taken out, that was too early.
    times: u8,
}

impl Rest {
    fn is_over(self, pass: u32) -> bool {
        pass == self.last || pass >= self.last + (1 << self.times)
    }

    fn is_long_ago(self, pass: u32) -> bool {
        pass > self.last + (4 << self.times)
    }
}

#[derive(Debug)]
pub(super) struct Watch {
    /// Where the vCPU's bits begin, the pages' words, and the shared log.
    bits: usize,
    states: usize,
    log: usize,
    pages: usize,
    cpus: u64,
    settled: u32,
    /// Mappings that write to pages that are to be kept. On the heap, as [`Shadow`] is handed on by value: its room is taken once, when
    /// the vCPU starts, and a `TLBI` only reads and writes it.
    open: Box<[Open; OPEN]>,
    count: usize,
    /// Pages that were written between the last two `TLBI`s of all.
    before: [u32; OPEN],
    /// Up to where the log is read.
    read: u64,
    /// How many `TLBI`s of all there were.
    turns: u64,
    pass: Pass,
    /// How many passes there were.
    passes: u32,
    /// For each 2 MiB.
    rests: Box<[Rest]>,
    /// Some 2 MiB have no page any more that is to be kept, and may still be split.
    is_loose: bool,
    /// A pass has withheld mappings that the TLB may still have as they were.
    is_behind: bool,
    /// How many lines the last one looked at.
    price: u64,
    let_go: Box<[LetGo; LET_GO]>,
}

impl Watch {
    pub(super) fn new(shape: &super::Shape, cpu: usize) -> Watch {
        assert!(shape.pages.is_multiple_of(PAGES) && shape.pages < u32::MAX as usize);
        assert!(shape.settled > 0);
        Watch {
            bits: shape.about(cpu) + ABOUT * shape.frames,
            states: shape.states(),
            log: shape.cpu(shape.cpus, 0),
            pages: shape.pages,
            cpus: shape.cpus as u64,
            settled: shape.settled,
            open: many(Open {
                va: BY_HAND,
                page: 0,
                pages: 0,
            }),
            count: 0,
            before: [u32::MAX; OPEN],
            read: 0,
            turns: 0,
            pass: Pass {
                pages: Vec::with_capacity(IN_PASS),
                page: 0,
                high: NONE,
                set: 0,
                low: NONE,
                lines: 0,
            },
            // As if all had rested long ago.
            passes: 8 << LONGEST,
            rests: vec![Rest { last: 0, times: 0 }; shape.pages / PAGES].into(),
            is_loose: false,
            is_behind: false,
            price: 0,
            let_go: many(LetGo::FREE),
        }
    }

    /// The page that has the entry for `va` of ARM's table `of`.
    pub(super) fn page_of<H: Hardware>(&self, h: &H, of: &LastTable, va: u64) -> Option<usize> {
        h.page(h.guest_physical(of.place(of.index(va))))
    }

    /// A page's word, 0 for `usize::MAX`.
    pub(super) fn state<H: Hardware>(&self, h: &H, page: usize) -> u64 {
        if page == usize::MAX {
            0
        } else {
            h.load(self.states + page)
        }
    }

    /// Whether nobody has written to a page since its word was `state`.
    pub(super) fn is_unwritten<H: Hardware>(&self, h: &H, page: usize, state: u64) -> bool {
        state & KEEPERS == self.cpus && self.state(h, page) == state
    }

    /// What to remember of a page whose word was `state` before all that was made from it was compared, and that was `same`.
    /// `old` is what was remembered. If not all keep it, that is how often it was the same.
    pub(super) fn found<H: Hardware>(
        &self,
        h: &H,
        page: usize,
        (state, old): (u64, u64),
        same: bool,
    ) -> u64 {
        /// No page has as many keepers.
        const TIMES: u64 = KEEPERS;
        if page == usize::MAX {
            return 0;
        }
        if state & KEEPERS == self.cpus {
            return state;
        }
        if !same {
            return 0;
        }
        let times = if old & KEEPERS == TIMES {
            (old >> 8) + 1
        } else {
            1
        };
        if times < u64::from(self.settled) {
            return times << 8 | TIMES;
        }
        self.ask(h, page);
        0
    }

    /// Whether it cost as much to compare the pages that were asked for so often as all vCPUs' passes would. Each was
    /// [compared some times](Self::found) before, and is asked for again until it is kept.
    fn pays(&self, asked: u64) -> bool {
        let compared = asked * u64::from(self.settled) * COMPARED;
        asked != 0 && compared >= self.price * self.cpus
    }

    fn has_pass(&self) -> bool {
        !self.pass.pages.is_empty()
    }

    fn is_in_pass(&self, page: u32) -> bool {
        self.pass.pages.binary_search(&page).is_ok()
    }

    fn wanted(&self, page: usize) -> (usize, u64) {
        (self.bits + page / BITS, 1 << (page % BITS))
    }

    fn kept(&self, page: usize) -> (usize, u64) {
        (self.bits + (self.pages + page) / BITS, 1 << (page % BITS))
    }

    fn large(&self, page: usize) -> (usize, u64) {
        let piece = page / PAGES;
        (
            self.bits + 2 * (self.pages / BITS) + piece / BITS,
            1 << (piece % BITS),
        )
    }

    /// Whether this vCPU is to keep any page of the 2 MiB from physical `at` on.
    fn is_near<H: Hardware>(&self, h: &H, at: u64) -> bool {
        h.page(at).is_some_and(|page| is_set(h, self.large(page)))
    }

    /// Whether this vCPU is to keep any of so many pages from physical `at` on, all in the same 2 MiB.
    pub(super) fn is_among<H: Hardware>(&self, h: &H, at: u64, pages: usize) -> bool {
        h.page(at).is_some_and(|page| {
            is_set(h, self.large(page))
                && self.which(h, (page, pages), Watch::wanted).next().is_some()
        })
    }

    /// Whether an entry is for a page that this vCPU is to keep. One of 2 MiB counts as a whole.
    pub(super) fn is_wanted<H: Hardware>(&self, h: &H, entry: u64) -> bool {
        let Some(page) = h.page(entry & ADDRESS) else {
            return false;
        };
        is_set(h, self.large(page)) && (size(entry) == LARGE_BITS || is_set(h, self.wanted(page)))
    }

    /// Stops to keep some pages, side by side: they are about to be written.
    fn stop<H: Hardware>(&self, h: &H, page: usize, pages: usize) {
        for page in self.which(h, (page, pages), Watch::kept) {
            set(h, self.kept(page), false);
            h.add(self.states + page, STOPPED - 1);
        }
    }

    /// The pages among some, side by side, whose bit is 1.
    fn which<'a, H: Hardware>(
        &'a self,
        h: &'a H,
        (page, pages): (usize, usize),
        bit: fn(&Watch, usize) -> (usize, u64),
    ) -> impl Iterator<Item = usize> + 'a {
        let (first, last) = (page / BITS, (page + pages - 1) / BITS);
        (first..=last).flat_map(move |word| {
            let bits = h.load(bit(self, word * BITS).0);
            ones(bits)
                .map(move |n| word * BITS + n)
                .filter(move |n| (page..page + pages).contains(n))
        })
    }

    /// Lets go of a page, each time for twice as long.
    fn let_go<H: Hardware>(&mut self, h: &H, page: usize) {
        const MOST: u32 = 20;
        if !is_set(h, self.wanted(page)) {
            return;
        }
        let of_page = |old: &LetGo| old.page == page as u32;
        let place = self.let_go.iter().position(of_page).or_else(|| {
            let all = self.let_go.iter().enumerate();
            all.min_by_key(|(_, old)| (old.now, old.until))
                .map(|(n, _)| n)
        });
        let Some(place) = place else {
            return;
        };
        let old = self.let_go[place];
        if !of_page(&old) && old.now {
            self.forget(h, old.page as usize);
        }
        let times = if of_page(&old) { old.times } else { 0 };
        self.let_go[place] = LetGo {
            page: page as u32,
            times: (times + 1).min(MOST),
            now: true,
            until: self.turns + (u64::from(self.settled) << times),
            maps: [0; MAPS],
            count: 0,
        };
    }

    /// The place of a page that this vCPU has let go of for now.
    fn is_let_go(&self, page: u32) -> Option<usize> {
        let mut all = self.let_go.iter();
        all.position(|old| old.now && old.page == page)
    }

    /// Doesn't want to keep a page any more. After this it takes a pass to do so.
    fn forget<H: Hardware>(&mut self, h: &H, page: usize) {
        let of_page = |old: &&mut LetGo| old.page == page as u32;
        if let Some(old) = self.let_go.iter_mut().find(of_page) {
            *old = LetGo::FREE;
        }
        set(h, self.wanted(page), false);
        let whole = (page / PAGES * PAGES, PAGES);
        if self.which(h, whole, Watch::wanted).next().is_none() {
            set(h, self.large(page), false);
            self.is_loose = true;
        }
    }

    /// The first page from this one on that is to be kept, in the same 64 pieces of 2 MiB. If there is none, where the next ones begin.
    fn next_wanted<H: Hardware>(&self, h: &H, page: usize) -> Result<usize, usize> {
        let piece = page / PAGES;
        let word = self.large(page).0;
        let left = h.load(word) >> (piece % BITS);
        if left == 0 {
            return Err((piece / BITS + 1) * BITS * PAGES);
        }
        let from = match left.trailing_zeros() as usize {
            0 => page,
            more => (piece + more) * PAGES,
        };
        let part = (from, PAGES - from % PAGES);
        let first = self.which(h, part, Watch::wanted).next();
        first.ok_or((from / PAGES + 1) * PAGES)
    }

    /// Somebody asks for a page that isn't to be kept yet.
    fn want<H: Hardware>(&mut self, h: &H, page: usize) {
        set(h, self.wanted(page), true);
        set(h, self.large(page), true);
        let rest = &mut self.rests[page / PAGES];
        if !rest.is_long_ago(self.passes) {
            rest.times = (rest.times + 1).min(LONGEST);
        }
    }

    /// Something is in a page that is to be kept, and is no table.
    fn take_out<H: Hardware>(&mut self, h: &H, page: usize) {
        self.stop(h, page, 1);
        self.forget(h, page);
        let rest = &mut self.rests[page / PAGES];
        if rest.is_long_ago(self.passes) {
            rest.times = 0;
        }
        rest.last = self.passes;
    }

    /// No table has a mapping any more that writes to a page, so it is kept. `all`: as for [`Shadow::keep_again`].
    ///
    /// The TLB may not have one either, and this is the one place that sees to it for all ways here: whoever withholds a mapping takes it
    /// out of the TLB at once, or says that the TLB is behind.
    fn keep<H: Hardware>(&mut self, h: &H, page: usize, all: bool) {
        if core::mem::take(&mut self.is_behind) {
            h.forget_all();
        }
        assert!(
            is_set(h, self.wanted(page)),
            "new mappings may write to a page that is kept"
        );
        set(h, self.kept(page), true);
        h.add(self.states + page, 1);
        if all && let Some(place) = self.before.iter_mut().find(|old| **old == u32::MAX) {
            *place = page as u32;
        }
    }

    /// The high half's frames are given back, or those of a set.
    pub(super) fn dropped(&mut self, set: Option<usize>) {
        match set {
            None => self.pass.high = NONE,
            Some(set) if set == self.pass.set => self.pass.low = NONE,
            Some(_) => {}
        }
    }

    /// Whether the list has room for so many more.
    pub(super) fn has_room(&self, more: usize) -> bool {
        self.count + more <= OPEN
    }

    /// An entry for `va` is about to be there that writes to what this vCPU is to keep. The list has room.
    pub(super) fn open<H: Hardware>(&mut self, h: &H, va: u64, entry: u64) {
        if let Some(page) = h.page(entry & ADDRESS) {
            let pages = 1 << (size(entry) - PAGE_BITS);
            self.stop(h, page, pages);
            self.list(Open {
                va,
                page: page as u32,
                pages: pages as u32,
            });
        }
    }

    fn list(&mut self, new: Open) {
        self.open[self.count] = new;
        self.count += 1;
    }

    /// Whether nobody can have written to a page unseen since its word was this.
    pub(super) fn is_kept_by_all(&self, word: u64) -> bool {
        word & KEEPERS == self.cpus
    }

    /// Says that a page is worth it.
    pub(super) fn ask<H: Hardware>(&self, h: &H, page: usize) {
        if page == usize::MAX {
            return;
        }
        let number = h.add(self.log, 1);
        h.store(self.log + 1 + number as usize % WANTED, page as u64 + 1);
    }
}

fn is_set<H: Hardware>(h: &H, (word, bit): (usize, u64)) -> bool {
    h.load(word) & bit != 0
}

fn set<H: Hardware>(h: &H, (word, bit): (usize, u64), to: bool) {
    let old = h.load(word);
    h.store(word, if to { old | bit } else { old & !bit });
}

/// Whether a page may have a table of ARM's: something in it is an entry that ARM would go by, and nothing before that can be none. `lines` gets
/// how many lines were read for it. An answer that is wrong costs time and nothing else, so it needn't be right: a table can be
/// empty, and numbers can look like entries.
fn has_table<H: Hardware>(h: &H, page: usize, lines: &mut u64) -> bool {
    let at = h.address(page);
    for line in 0..WORDS / LINE {
        *lines += 1;
        let words = (line * LINE..(line + 1) * LINE).map(|n| h.read(at + n as u64 * 8));
        // Without its lowest bit an entry says nothing.
        let mut entries = words.flatten().filter(|word| word & 1 != 0).peekable();
        if entries.peek().is_some() {
            return entries.all(|entry| is_entry(h, entry));
        }
    }
    false
}

/// Whether a word with its lowest bit may be an entry of ARM's: it leads to memory, or is a page or a block that was used, for a device.
fn is_entry<H: Hardware>(h: &H, word: u64) -> bool {
    const PAGE: u64 = 1 << 1;
    const WAS_USED: u64 = 1 << 10;
    let to = word & ARM_ADDRESS;
    let is_whole = word & PAGE != 0 || to.is_multiple_of(1 << LARGE_BITS);
    h.is_memory(to) || word & WAS_USED != 0 && is_whole && to != 0 && to >> 40 == 0
}

/// An entry that writes, as one that asks first.
pub(super) fn withheld(entry: u64) -> u64 {
    entry & !WRITE | WITHHELD
}

/// What ARM lets be done by an entry.
pub(super) fn allowed(entry: u64) -> u64 {
    let write = if entry & WITHHELD != 0 { WRITE } else { 0 };
    entry & !WITHHELD | write
}

/// What a table of the last level was compared with, or is about to be.
pub(super) struct Compared {
    /// Where the table's words about that are.
    at: usize,
    says: u64,
    page: usize,
    state: u64,
}

impl Compared {
    /// Before the first entry is read. `None`: nobody has written to `of`, ARM's table, since `table` was compared with it, and all
    /// is as it was. The table is for the 2 MiB at `va`.
    pub(super) fn begin<H: Hardware>(
        h: &H,
        watch: &Watch,
        view: &View,
        (table, va): (usize, u64),
        of: &LastTable,
    ) -> Option<Compared> {
        let at = view.about + ABOUT * table;
        let page = watch.page_of(h, of, va).unwrap_or(usize::MAX);
        let (says, state) = (of.packed(), watch.state(h, page));
        let known = h.load(at + SEEN) == says && h.load(at + STATE) == state;
        (!known || state & KEEPERS != watch.cpus).then_some(Compared {
            at,
            says,
            page,
            state,
        })
    }

    /// All its entries are `same` as ARM's.
    pub(super) fn end<H: Hardware>(self, h: &H, watch: &Watch, same: bool) {
        let is_other = h.load(self.at + SEEN) != self.says;
        let old = if is_other { 0 } else { h.load(self.at + STATE) };
        let state = if same {
            watch.found(h, self.page, (self.state, old), true)
        } else {
            0
        };
        h.store(self.at + STATE, state);
        h.store(self.at + SEEN, if state == 0 { 0 } else { self.says });
    }
}

impl Shadow {
    /// A `TLBI` of all for this vCPU alone begins: what was written since the last one is kept again, and more pages
    /// now and then.
    pub(super) fn watch_again<H: Hardware>(&mut self, h: &H, regime: &Regime) {
        self.watch.turns += 1;
        self.keep_again(h, true);
        if self.watch.has_pass() {
            self.go_on_with_pass(h);
        } else {
            self.keep_more(h);
        }
        // Not at each slice of a pass that still finds more.
        if self.watch.is_loose
            && !(self.watch.has_pass() && self.watch.pass.page < self.watch.pages)
        {
            self.make_whole(h, regime);
        }
    }

    /// Blocks of the high half that are split for no page any more become one entry each again, which spares the CPU a level when it walks,
    /// and their tables are free for others. ARM's tables say what that entry is. If they no longer say what
    /// the pages do, the block stays as it is, for the `TLBI` that will come. Programs seldom have blocks, and lose theirs with the rest.
    fn make_whole<H: Hardware>(&mut self, h: &H, regime: &Regime) {
        let (view, mut walker) = (self.view(h), Walker::new(h, regime));
        let mut now = now(h, &mut walker);
        let (mut count, mut lost, mut more) = (0, NONE, false);
        let root = (self.high_root, TOP);
        view.visit(h, root, 2, self.halves.high(), &mut |word, entry, at| {
            if entry & SPLIT == 0 {
                return;
            }
            let first = h.load(self.about(view.next(entry), STATE)) as usize;
            if is_set(h, self.watch.large(first)) {
                return;
            }
            if count == WHOLE {
                more = true;
                return;
            }
            count += 1;
            if let Some(whole) = now(at, LARGE_BITS)
                && whole == view.allowed(h, entry)
            {
                h.store(word, whole);
                view.link(h, &mut lost, entry);
            }
        });
        self.watch.is_loose = more;
        if lost != NONE {
            // The CPU may still go by the tables, and has their pages one by one.
            h.forget_all();
            self.hand_over(h, None, lost);
        }
    }

    /// The set in use is about to give way to another, or the vCPU to sleep: keeps again what was written, if the last `TLBI`s would
    /// have [had use](super::origins) for it, and what others have asked for since.
    pub(super) fn keep_for_others<H: Hardware>(&mut self, h: &H) {
        let goes_on = self.watch.has_pass();
        self.go_on_with_pass(h);
        if !core::mem::take(&mut self.origins.is_open) {
            return;
        }
        self.keep_again(h, false);
        if !goes_on {
            self.keep_more(h);
        }
    }

    /// No mapping in use writes any more to a page that this vCPU is to keep, so it does. `all`: a `TLBI` of all
    /// has begun, and pages that were written after the one before too are let go of.
    pub(super) fn keep_again<H: Hardware>(&mut self, h: &H, all: bool) {
        let open = *self.watch.open;
        let open = &open[..core::mem::take(&mut self.watch.count)];
        if all {
            let before = core::mem::replace(&mut self.watch.before, [u32::MAX; OPEN]);
            let is_open = |page: u32| {
                let mut all = open.iter();
                all.any(|open| (open.page..open.page + open.pages).contains(&page))
            };
            for page in before.into_iter().filter(|&page| is_open(page)) {
                self.watch.let_go(h, page as usize);
            }
        }
        for &Open { va, page, pages } in open {
            if va == BY_HAND {
                continue;
            }
            let place = if pages == 1 {
                self.watch.is_let_go(page)
            } else {
                None
            };
            let Some(place) = place else {
                self.withhold_at(h, va);
                continue;
            };
            let old = &mut self.watch.let_go[place];
            if old.maps[..old.count].contains(&va) {
                continue;
            }
            // One of the low half is out of reach once another set is in use.
            if !is_high(va) || old.count == MAPS {
                self.watch.forget(h, page as usize);
                continue;
            }
            old.maps[old.count] = va;
            old.count += 1;
        }
        if all {
            for place in 0..LET_GO {
                let old = self.watch.let_go[place];
                if old.now && old.until <= self.watch.turns {
                    self.watch.let_go[place].now = false;
                    for &va in &old.maps[..old.count] {
                        self.withhold_at(h, va);
                    }
                    self.watch.keep(h, old.page as usize, all);
                }
            }
        }
        for &Open { page, pages, .. } in open {
            for some in (page..page + pages).step_by(BITS) {
                let some = (some as usize, BITS.min(pages as usize));
                let mut wanted = [usize::MAX; BITS];
                let which = self.watch.which(h, some, Watch::wanted);
                wanted
                    .iter_mut()
                    .zip(which)
                    .for_each(|(to, page)| *to = page);
                for page in wanted.into_iter().take_while(|&page| page != usize::MAX) {
                    // Of a page that a pass is for there may be other mappings that write, which it has yet to come to.
                    if !is_set(h, self.watch.kept(page))
                        && !self.watch.is_in_pass(page as u32)
                        && self.watch.is_let_go(page as u32).is_none()
                    {
                        self.watch.keep(h, page, all);
                    }
                }
            }
        }
    }

    /// Withholds the mapping of `va` in the tables in use, if it writes to what this vCPU is to keep.
    fn withhold_at<H: Hardware>(&self, h: &H, va: u64) {
        let mut found = false;
        let root = (self.root_of(va), TOP);
        self.view(h)
            .visit(h, root, 0, (va, va), &mut |word, entry, _| {
                if entry & WRITE != 0 && self.watch.is_wanted(h, entry) {
                    h.store(word, withheld(entry));
                    found = true;
                }
            });
        // If a pass has withheld it before, the TLB is behind.
        if found {
            h.forget(va);
        }
    }

    /// Begins a pass, if it pays and somebody has asked for pages that this vCPU isn't to keep yet.
    fn keep_more<H: Hardware>(&mut self, h: &H) {
        let head = h.load(self.watch.log);
        if !self.watch.pays(head - self.watch.read) {
            return;
        }
        let from = self.watch.read.max(head.saturating_sub(WANTED as u64));
        self.watch.read = head;
        let mut lines = 0;
        for number in from..head {
            if self.watch.pass.pages.len() == IN_PASS || lines >= self.shape.slice {
                self.watch.read = number;
                break;
            }
            let page = h.load(self.watch.log + 1 + number as usize % WANTED);
            // Others may have written over the log meanwhile. What was lost there is asked for again.
            let Some(page) = (page as usize).checked_sub(1) else {
                continue;
            };
            // It may be long ago that somebody asked for it, and most have something else by then: 307 of 333 did.
            if !is_set(h, self.watch.wanted(page)) && has_table(h, page, &mut lines) {
                self.watch.want(h, page);
                self.watch.pass.pages.push(page as u32);
            }
        }
        let pass = &mut self.watch.pass;
        pass.pages.sort_unstable();
        (pass.high, pass.set, pass.low) = (self.high_frames, 0, self.sets[0].frames);
        (pass.page, pass.lines) = (0, 0);
        self.watch.passes += 1;
        self.go_on_with_pass(h);
    }

    /// The next slice of a pass, if one is under way. The last one ends it.
    fn go_on_with_pass<H: Hardware>(&mut self, h: &H) {
        if !self.watch.has_pass() {
            return;
        }
        let until = self.watch.pass.lines + self.shape.slice;
        while self.watch.pass.lines < until {
            if self.watch.pass.page < self.watch.pages {
                self.look_at(h);
                continue;
            }
            let pass = &mut self.watch.pass;
            let next = if pass.high == NONE {
                &mut pass.low
            } else {
                &mut pass.high
            };
            let frame = *next;
            if frame != NONE {
                *next = h.load(self.about + ABOUT * frame as usize + LINK);
                self.withhold(h, frame as usize);
            } else if pass.set + 1 < self.shape.sets {
                pass.set += 1;
                pass.low = self.sets[pass.set].frames;
            } else {
                self.end_pass(h);
                return;
            }
        }
    }

    /// Takes the pass's next page out if it has no table.
    fn look_at<H: Hardware>(&mut self, h: &H) {
        let page = match self.watch.next_wanted(h, self.watch.pass.page) {
            Ok(page) => page,
            Err(next) => {
                self.watch.pass.lines += 1;
                self.watch.pass.page = next;
                return;
            }
        };
        self.watch.pass.page = page + 1;
        let rest = self.watch.rests[page / PAGES];
        if !rest.is_over(self.watch.passes) || self.watch.is_in_pass(page as u32) {
            self.watch.pass.lines += 1;
            return;
        }
        if !has_table(h, page, &mut self.watch.pass.lines) {
            self.watch.take_out(h, page);
        }
    }

    /// No table has a mapping any more that writes to the pages of a pass, but for those that were opened since its beginning, which are
    /// listed. None of them can have been let go of meanwhile: that takes a page that was kept, and those of a pass were not even to be.
    fn end_pass<H: Hardware>(&mut self, h: &H) {
        self.watch.price = self.watch.pass.lines;
        self.keep_again(h, false);
        let mut pages = core::mem::take(&mut self.watch.pass.pages);
        for page in pages.drain(..) {
            debug_assert!(self.watch.is_let_go(page).is_none());
            self.watch.keep(h, page as usize, false);
        }
        self.watch.pass.pages = pages;
    }

    /// Withholds what a table shouldn't have.
    fn withhold<H: Hardware>(&mut self, h: &H, frame: usize) {
        let filled = h.load(self.filled(frame));
        // Entries side by side mostly lead to the same 2 MiB, and in most of these is nothing to keep.
        let mut last = (u64::MAX, false);
        for word in ones(filled).flat_map(|line| line * LINE..(line + 1) * LINE) {
            let word = self.word(frame, word);
            let entry = h.load(word);
            if entry & (PRESENT | WRITE) != PRESENT | WRITE {
                continue;
            }
            let part = (entry & ADDRESS) >> LARGE_BITS;
            if last.0 != part {
                // One that leads to another table of ours is for no page of the ARM system's memory.
                last = (part, self.watch.is_near(h, part << LARGE_BITS));
            }
            if last.1 && self.watch.is_wanted(h, entry) {
                h.store(word, withheld(entry));
                self.watch.is_behind = true;
            }
        }
        self.watch.pass.lines += 1 + u64::from(filled.count_ones());
    }

    /// The entry in place of `old` for a store to `va` that is about to go through, where `new` writes to what this
    /// vCPU is to keep. The list has room.
    ///
    /// A block of 2 MiB is split then, if there is a frame for that: whatever else lies in it is written without a
    /// word, and the tables in it stay kept but for the one.
    pub(super) fn open<H: Hardware>(&mut self, h: &H, (old, new): (u64, u64), va: u64) -> u64 {
        let page = va & !((1 << PAGE_BITS) - 1);
        if size(new) == PAGE_BITS {
            self.watch.open(h, page, new);
            return new;
        }
        let split = if old & SPLIT != 0 && self.view(h).allowed(h, old) == new {
            old
        } else if let Ok(entry) = self.split(h, new, is_high(va)) {
            entry
        } else {
            self.watch.open(h, page, new);
            return new;
        };
        let word = self.word(self.view(h).next(split), (va >> PAGE_BITS) as usize % WORDS);
        let entry = allowed(h.load(word));
        if self.watch.is_wanted(h, entry) {
            self.watch.open(h, page, entry);
        }
        h.store(word, entry);
        split
    }

    /// A table with the pages of `entry`, one of 2 MiB: those that this vCPU is to keep are withheld.
    fn split<H: Hardware>(&mut self, h: &H, entry: u64, high: bool) -> Result<u64, NoFrame> {
        let table = self.take_for(h, high)?;
        let first = h.page(entry & ADDRESS).unwrap_or_default();
        for some in (0..PAGES).step_by(BITS) {
            let wanted = h.load(self.watch.wanted(first + some).0);
            for n in 0..BITS {
                let page = (entry & !LARGE) + (((some + n) as u64) << PAGE_BITS);
                let watched = wanted >> n & 1 != 0;
                let page = if watched { withheld(page) } else { page };
                h.store(self.word(table, some + n), page);
            }
        }
        h.store(self.filled(table), !0);
        h.store(self.about(table, STATE), first as u64);
        let ours = PRESENT | WRITE | USER | USED | SPLIT;
        let same = entry & (ARM_GLOBAL | 63 << PART_OF);
        Ok(self.physical(h, table) | ours | same)
    }

    /// Whether a mapping of the low half may write to a page that this vCPU is to keep.
    pub(super) fn has_open_low(&self) -> bool {
        let open = &self.watch.open[..self.watch.count];
        open.iter().any(|open| !is_high(open.va))
    }

    /// The monitor is about to write to ARM physical `pa` by hand, a page of 4 KiB or a part of it: for the access that
    /// [`Shadow::by_hand_with`] runs, up to twice, as an access may cross into a second page. It makes no room in the list, as
    /// that would keep again what the same access is yet to write.
    pub fn writes<H: Hardware>(&mut self, h: &H, pa: u64) {
        let Some(page) = h.page(h.guest_physical(pa)) else {
            return;
        };
        if !is_set(h, self.watch.kept(page)) {
            return;
        }
        self.watch.stop(h, page, 1);
        self.watch.list(Open {
            va: BY_HAND,
            page: page as u32,
            pages: 1,
        });
    }
}
