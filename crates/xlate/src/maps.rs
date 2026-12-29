//! Which host registers hold which ARM registers in each part of a unit.
//!
//! The plan has places for some general registers, and for vector ones, which hold wherever units meet, and
//! leaves [`OWN`] to each unit. A part of a unit may also use the homes of the plan for registers that
//! it needs more. A part is the whole region, or a loop in it: all from the target of a branch backwards to
//! that branch, if the one leads to the other. Many compilers put a loop's condition behind the rest and enter it
//! there. Then it is all between the first and the last instruction of a way round. If a loop is more than that, or
//! not a loop at all, that costs time and nothing else. What lies between two borders is a part too, as other homes cost
//! nothing there.
//!
//! A register that the plan has elsewhere or nowhere is loaded where it is read first, and not before: at the
//! **borders**, which are calls, returns and whatever else leaves the unit, everything is as the plan has it.
//! It goes back to the vCPU there if it may have changed. Where ways meet, all of them bring those registers
//! that are read before they are written or a border comes, if one of the ways has them. One that is written
//! first stays in hand if the way that is taken most has it, as it needn't be stored then.
//!
//! What is to be moved on the way to a branch's target is moved before the branch if it is little ([`Maps::lean`]).
//!
//! A part starts from the homes around it. It then takes in the register that gains most, in place of the one
//! it uses least or in a home that is free, as long as that saves more than the moves cost. Each use and each
//! move counts as often as it is likely to happen: a loop goes round [`TURNS`] times, and a branch goes
//! either way as often. But one that leads to the end of an engine's fast code is taken one time in [`RARE`]: engines for
//! JavaScript put such a check of a sum, an index or a kind behind every other instruction, and hardly any is ever met.

use alloc::vec::Vec;
use core::cmp::Reverse;
use core::mem::take;
use core::ops::Range;

use a64::{ExcOp, Inst, Mask};
use state::host::OWN;
use unit::{Home, MapId, RegisterMap};

use crate::region::{Kind, Region, Step};
use crate::{emptied, empty};

/// How often a loop is taken to go round. In programs that call much, a branch back is taken every other time.
const TURNS: u32 = 2;
/// What stands for once.
const ONCE: u32 = 1 << 9;
/// A check fails once in so many times: [`Block::fails`].
const RARE: u32 = 16;
/// Such a call has at most one instruction in front, which takes back a sum.
const SHORT: usize = 2;
/// The most often anything is taken to happen. The uses in the largest region then add up in 32 bits.
const MOST: u32 = ONCE << 9;
/// A region with fewer instructions, and without a loop, is left in the plan.
const SMALL: usize = 6;
/// Fewer instructions between two borders are left in the homes around them. With 6 here Go's code gets 0.6 % shorter, others' no
/// shorter, and a unit takes 2 % longer to make.
const FEW: usize = 16;
/// So many registers are stored or loaded before a branch, and more on the way to its target.
const LEAN: u32 = 2;

/// A set of registers: X0 to X30 and SP in the lower half, and V0 to V31 in the upper one.
pub(crate) type Set = u64;
/// All vector registers.
const VECTORS: Set = !0 << 32;

const fn set(mask: Mask) -> Set {
    mask.x as Set | (mask.v as Set) << 32
}

/// The members of a set.
pub(crate) fn members(mut set: Set) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        let first = set.trailing_zeros() as usize;
        set &= set.checked_sub(1)?;
        Some(first)
    })
}

/// The homes that a part gives to registers, which have them while a [`Held`] says so.
#[derive(Clone, Debug)]
struct Homes {
    /// The host register of each, or [`NONE`]. One without a home here has that of the plan, as it may still
    /// be there.
    of: [u8; 64],
    /// Those with a home that the plan has elsewhere or nowhere.
    own: Set,
    /// Those that are where the plan has them.
    plan: Set,
}

/// In [`Homes::of`]: no host register.
const NONE: u8 = u8::MAX;

impl Homes {
    fn of_plan(plan: &RegisterMap) -> Homes {
        let (mut of, mut all) = ([NONE; 64], 0);
        for (at, home) in plan.x.iter().chain(&plan.v).enumerate() {
            if let Home::Reg(host) = home {
                of[at] = *host;
                all |= 1 << at;
            }
        }
        Homes {
            of,
            own: 0,
            plan: all,
        }
    }

    fn host(&self, register: usize) -> Option<u8> {
        Some(self.of[register]).filter(|&host| host != NONE)
    }
}

/// Where the registers are at some point: those in neither set are in the vCPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held {
    /// The number of the homes that `own` speaks of.
    part: u16,
    /// Those that are where the plan has them.
    pub(crate) plan: Set,
    /// Those that are where the part has them, and the plan doesn't.
    pub(crate) own: Set,
    /// Of `own`, those that may have changed since they came from the vCPU. Of `plan`, all may.
    pub(crate) changed: Set,
}

impl Held {
    /// Those in a register of the host.
    const fn all(&self) -> Set {
        self.own | self.plan
    }

    /// Those whose place in the vCPU may have an old value.
    const fn stale(&self) -> Set {
        self.plan | self.own & self.changed
    }

    /// These have new values.
    pub(crate) const fn wrote(&mut self, registers: Mask) {
        self.changed |= set(registers) & self.own;
    }
}

/// What [`Maps::way`] finds between two places.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Way {
    /// Those to be stored, from where they are at the start.
    pub(crate) stores: Set,
    /// Those to be loaded then, to where they are at the end.
    pub(crate) loads: Set,
    /// Where the registers are in between.
    pub(crate) between: Held,
}

impl Way {
    /// Whether there is nothing to do.
    pub(crate) const fn is_none(&self) -> bool {
        self.stores | self.loads == 0
    }
}

/// The maps of a region.
#[derive(Debug)]
pub(crate) struct Maps {
    /// The first is the plan's.
    homes: Vec<Homes>,
    /// For each step, the number of its part's homes.
    part: Vec<u16>,
    /// For the steps where ways meet or another part begins, the number of the state that all ways there
    /// bring, and [`FREE`] for the others.
    fixed: Vec<u16>,
    states: Vec<Held>,
    /// The conditional branches before which what the way to their target needs may be done, by their steps in order,
    /// and what the loop writes that each is in.
    leans: Vec<(u32, Set)>,
    /// The maps that rows name.
    named: Vec<RegisterMap>,
    /// [`IDS`] of them, each at a place that [`Held`] says. One that has lost its place gets another number. Not in here, as this is moved
    /// several times while an emitter is made.
    ids: Vec<(Held, MapId)>,
    /// What [`Maps::id`] named last, and its place in `named`.
    last: Option<(Held, usize)>,
}

/// The number of the plan's homes, and of its state.
const PLAN: u16 = 0;
/// How many maps are found again.
const IDS: usize = 32;
/// In [`Maps::fixed`]: the only way there is from the step before, which leaves the registers anywhere.
const FREE: u16 = u16::MAX;

/// The map of no register.
const NOWHERE: RegisterMap = RegisterMap {
    x: [Home::Slot; 32],
    v: [Home::Slot; 32],
    made: Vec::new(),
};

/// Puts into a map, where it says of `others` something else, where the registers are.
fn put(held: &Held, others: Set, homes: &[Homes], map: &mut RegisterMap) {
    let homes = &homes[usize::from(held.part)];
    for at in members(others) {
        let home = match at.checked_sub(32) {
            None => &mut map.x[at],
            Some(at) => &mut map.v[at],
        };
        *home = if held.all() >> at & 1 != 0 {
            Home::Reg(homes.of[at])
        } else {
            Home::Slot
        };
    }
}

impl Maps {
    fn new(plan: &RegisterMap, steps: &[Step], buffers: &mut Buffers) -> Maps {
        let homes = buffers.plan.get_or_insert_with(|| Homes::of_plan(plan));
        debug_assert_eq!(homes.of, Homes::of_plan(plan).of, "another plan");
        let homes = homes.clone();
        let held = Held {
            part: PLAN,
            plan: homes.plan,
            own: 0,
            changed: 0,
        };
        let fixed = |step: &Step| if step.leader { PLAN } else { FREE };
        let mut maps = Maps {
            homes: take(&mut buffers.homes),
            part: take(&mut buffers.part),
            fixed: take(&mut buffers.fixed),
            states: take(&mut buffers.states),
            leans: take(&mut buffers.leans),
            named: Vec::new(),
            ids: take(&mut buffers.ids),
            last: None,
        };
        maps.ids.resize(IDS, (held, MapId::PLAN));
        maps.homes.push(homes);
        maps.part.resize(steps.len(), PLAN);
        maps.fixed.extend(steps.iter().map(fixed));
        maps.states.push(held);
        maps
    }

    /// Every register where the plan has it.
    pub(crate) fn plan(&self) -> Held {
        self.states[usize::from(PLAN)]
    }

    /// Where the registers are at a step to which several ways lead, or a new part begins. `None`: where the
    /// step before it leaves them.
    pub(crate) fn fixed(&self, step: usize) -> Option<Held> {
        self.states.get(usize::from(self.fixed[step])).copied()
    }

    /// Whether the steps are in the same part.
    pub(crate) fn same_part(&self, a: usize, b: usize) -> bool {
        self.part[a] == self.part[b]
    }

    /// The host register that has a register, if one has.
    pub(crate) fn host(&self, held: &Held, register: usize) -> Option<u8> {
        if (held.own | held.plan) >> register & 1 == 0 {
            return None;
        }
        self.homes[usize::from(held.part)].host(register)
    }

    /// Those registers of the plan whose homes the part gives to `registers`.
    fn in_the_way(&self, part: u16, registers: Set) -> Set {
        let homes = &self.homes[usize::from(part)];
        let taken = |of: Set| {
            let hosts = members(registers & of).filter_map(|at| homes.host(at));
            hosts.fold(0u32, |all, host| all | 1 << host)
        };
        let [plan, taken_x, taken_v] = [
            u64::from(taken(!0) != 0),
            u64::from(taken(!VECTORS)),
            u64::from(taken(VECTORS)),
        ];
        if plan == 0 {
            return 0;
        }
        let all = &self.homes[usize::from(PLAN)];
        let is_taken = |&at: &usize| {
            let taken = if at < 32 { taken_x } else { taken_v };
            all.host(at).is_some_and(|host| taken >> host & 1 != 0)
        };
        let out = members(all.plan & !homes.plan).filter(is_taken);
        out.fold(0, |all, at| all | 1 << at)
    }

    /// Where the registers are to be before a step that reads `uses` and writes `defs`, if they are `now`
    /// where the step before it has left them: what it reads is at home, and the homes of what it only writes
    /// are free. The second is what may come home by being written. `None`: as they are.
    pub(crate) fn before(
        &self,
        now: &Held,
        step: usize,
        uses: Mask,
        defs: Mask,
    ) -> Option<(Held, Set)> {
        let part = self.part[step];
        let homes = &self.homes[usize::from(part)];
        let out = (set(uses) | set(defs)) & homes.own & !now.own;
        if out == 0 {
            return None;
        }
        // Vector registers don't come home by being written.
        let come = out & (set(uses) | VECTORS);
        let gains = out & !come;
        debug_assert!(now.own == 0 || now.part == part, "from another part");
        let out = self.in_the_way(part, come | gains);
        let to = Held {
            part,
            plan: now.plan & !out,
            own: now.own | come,
            changed: now.changed & now.own,
        };
        Some((to, gains))
    }

    /// Those of `registers` that a step's part has a home for which nothing is in.
    pub(crate) fn free_homes(&self, now: &Held, step: usize, registers: Mask) -> Set {
        let part = self.part[step];
        let own = set(registers) & !VECTORS & self.homes[usize::from(part)].own & !now.own;
        let taken = |&at: &usize| self.in_the_way(part, 1 << at) & now.plan == 0;
        members(own).filter(taken).fold(0, |all, at| all | 1 << at)
    }

    /// The home that a step's part has for a register.
    pub(crate) fn own_host(&self, step: usize, register: usize) -> Option<u8> {
        self.homes[usize::from(self.part[step])].host(register)
    }

    /// `register` came to its home in the step's part by being written.
    pub(crate) fn came_home(&self, held: &mut Held, step: usize, register: usize) {
        held.part = self.part[step];
        held.own |= 1 << register;
        held.changed |= 1 << register;
    }

    /// Where the registers are to be before a conditional branch, if they are `now` as the step before it has left
    /// them, so that nothing is left to do on the way to its target, which has them `there`: what the vCPU lacks is
    /// stored, and what is missing comes home. `None`: as they are.
    ///
    /// Done on the way it would be in a piece at the unit's end, and that is a jump more. Before the branch it is done on
    /// the other way too: so only little, not for a way that ends the program, and no store that the loop makes
    /// again each time round.
    pub(crate) fn lean(&self, now: &Held, step: usize, to: Option<usize>) -> Option<Held> {
        let at = self
            .leans
            .binary_search_by_key(&step, |&(at, _)| at as usize);
        let (_, writes) = self.leans[at.ok()?];
        let there = to.map_or(Some(self.plan()), |to| self.fixed(to))?;
        let Way { stores, loads, .. } = self.way(now, &there);
        let is_back = to.is_some_and(|to| to <= step);
        let part = self.part[step];
        // The steps behind the branch are in the branch's part, or say where the registers are.
        let is_at_home = part == there.part && (now.own == 0 || now.part == part);
        if stores | loads == 0
            || stores.count_ones() + loads.count_ones() > LEAN
            || stores & (now.plan | if is_back { 0 } else { writes }) != 0
            || loads != 0 && (!is_at_home || loads & (there.plan | now.own) != 0)
            || self.in_the_way(there.part, loads) & now.plan != 0
        {
            return None;
        }
        let before = Held {
            part: if loads == 0 { now.part } else { part },
            own: now.own | loads,
            changed: now.changed & !stores,
            ..*now
        };
        self.way(&before, &there).is_none().then_some(before)
    }

    /// What is to be done between two places.
    pub(crate) fn way(&self, from: &Held, to: &Held) -> Way {
        let mut same = from.plan & to.plan;
        let both = from.own & to.own;
        if from.part == to.part {
            same |= both;
        } else {
            let [a, b] = [from, to].map(|held| &self.homes[usize::from(held.part)]);
            let stay = members(both).filter(|&at| a.of[at] == b.of[at]);
            same |= stay.fold(0, |all, at| all | 1 << at);
        }
        let stores = from.stale() & !(same & to.stale());
        Way {
            stores,
            loads: (to.plan | to.own) & !same,
            between: Held {
                plan: from.plan & same,
                own: from.own & same,
                ..*from
            },
        }
    }

    /// The number by which a row says where the registers are.
    pub(crate) fn id(&mut self, held: &Held) -> MapId {
        let of = |held: &Held| (held.plan, held.own, held.part);
        // Most differ from others in one register of the unit's own, or in one of the plan's.
        let hash = (held.own ^ held.plan.rotate_left(17)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let place = (hash >> 40) as usize % IDS;
        let (known, id) = self.ids[place];
        if of(&known) == of(held) {
            return id;
        }
        let id = if held.own == 0 && held.plan == self.plan().plan {
            MapId::PLAN
        } else {
            // It differs in few registers from the one before.
            let last = self.last.filter(|(last, _)| last.part == held.part);
            let near = last.and_then(|(last, at)| Some((last, self.named.get(at)?)));
            let (mut map, others) = near.map_or((NOWHERE, held.all()), |(last, map)| {
                let (x, v) = (map.x, map.v);
                let made = Vec::new();
                (RegisterMap { x, v, made }, last.all() ^ held.all())
            });
            put(held, others, &self.homes, &mut map);
            self.last = Some((*held, self.named.len()));
            self.name(map)
        };
        self.ids[place] = (*held, id);
        id
    }

    /// The same as rows have it.
    pub(crate) fn map(&self, held: &Held) -> RegisterMap {
        let mut map = NOWHERE;
        put(held, held.all(), &self.homes, &mut map);
        map
    }

    /// The memory for the maps that rows name, which is empty.
    pub(crate) fn name_in(&mut self, memory: Vec<RegisterMap>) {
        self.named = memory;
    }

    /// The number of a map that rows are to name.
    pub(crate) fn name(&mut self, map: RegisterMap) -> MapId {
        self.named.push(map);
        MapId(self.named.len() as u16)
    }

    /// All but the plan's, as a unit has them.
    pub(crate) fn finish(&mut self, out: &mut Vec<RegisterMap>, buffers: &mut Buffers) {
        *out = take(&mut self.named);
        buffers.homes = emptied(take(&mut self.homes));
        buffers.part = emptied(take(&mut self.part));
        buffers.fixed = emptied(take(&mut self.fixed));
        buffers.states = emptied(take(&mut self.states));
        buffers.leans = emptied(take(&mut self.leans));
        buffers.ids = emptied(take(&mut self.ids));
    }
}

/// The whole region, a loop, or what lies between two borders.
#[derive(Clone, Debug)]
struct Part {
    start: usize,
    end: usize,
    /// The number of the block that a loop is entered at, or [`NO_LOOP`].
    head: usize,
    /// The one around it, which comes before it.
    parent: usize,
    /// How often each register is read or written, in the order of [`Set`].
    uses: [u32; 64],
    /// How often it is loaded or stored, if it has a home in the part that the plan doesn't give it.
    moves: [u32; 64],
    /// How often it is stored or loaded on the ways into the part and out of it, if it has a home on one side only.
    crosses: [u32; 64],
    /// Those that are read or written at all.
    used: Set,
    /// How often control comes from the part around it or goes there.
    ways: u32,
    /// How often control comes from the plan or goes there, those inside it included.
    plan: u32,
    /// The number of its homes.
    homes: u16,
    /// What is written in it. Of the whole region it doesn't say that.
    writes: Set,
}

/// In [`Part::head`]: this is none.
const NO_LOOP: usize = usize::MAX;

impl Part {
    fn new(start: usize, end: usize, head: usize, parent: usize) -> Part {
        Part {
            start,
            end,
            head,
            parent,
            uses: [0; 64],
            moves: [0; 64],
            crosses: [0; 64],
            used: 0,
            ways: 0,
            plan: 0,
            homes: PLAN,
            writes: 0,
        }
    }

    const fn is_loop(&self) -> bool {
        self.head != NO_LOOP
    }

    fn has(&self, step: usize) -> bool {
        (self.start..self.end).contains(&step)
    }

    /// These are loaded or stored so often more.
    fn moves(&mut self, registers: Set, often: u32) {
        if often != 0 {
            for at in members(registers) {
                self.moves[at] += often;
            }
        }
    }

    /// What it uses and moves more, from the sums of a block that runs so often. `loads` and `stores` are moves.
    fn add(&mut self, sums: Sums, [loads, stores]: [Set; 2], often: u32) {
        let Sums([ones, twos, fours, eights]) = sums;
        let used = ones | twos | fours | eights;
        self.used |= used;
        for at in members(used | loads | stores) {
            let bit = |set: Set| (set >> at & 1) as u32;
            let uses = bit(ones) + 2 * bit(twos) + 4 * bit(fours) + 8 * bit(eights);
            self.uses[at] += often * uses;
            self.moves[at] += often * (bit(loads) + bit(stores));
        }
    }
}

/// For each register, how often it was seen, up to 15 times: the numbers' lowest bits, and then the others. This
/// adds two sets without a loop over their members, whose number the CPU would have to guess.
#[derive(Clone, Copy, Debug, Default)]
struct Sums([Set; 4]);

impl Sums {
    /// So many times two sets fit.
    const PAIRS: usize = 7;

    fn add(&mut self, a: Set, b: Set) {
        let [ones, twos, fours, eights] = &mut self.0;
        let first = *ones & (a ^ b) | a & b;
        *ones ^= a ^ b;
        let second = *twos & first;
        *twos ^= first;
        let third = *fours & second;
        *fours ^= second;
        *eights ^= third;
    }
}

/// Instructions that run one after the other. Whatever is a border, or leads elsewhere, is the last one.
#[derive(Clone, Debug, Default)]
struct Block {
    start: usize,
    end: usize,
    /// The numbers of the next one and of the one its branch leads to, if it leads there, or else of the one behind all.
    to: [u16; 2],
    /// The others it leads to, in [`Blocks::ways`]: the targets of a switch.
    more: Range<u32>,
    /// How often each of the two ways is taken.
    shares: [u32; 2],
    /// How many ways out of it lead out of the region.
    out: u32,
    /// It ends in a conditional branch, and one leads to it.
    cond: bool,
    checked: bool,
    /// It is one of several calls in a row, each led to by a branch of its own: where the checks of an engine's fast code go that
    /// fail.
    fails: bool,
    /// [`Step::went`] of its last one.
    went: u8,
    /// It ends the program, or leads only to what does, or stands aside: so it hardly ever runs.
    dies: bool,
    /// The innermost loop around it is entered here.
    goes_round: bool,
    /// How often it runs.
    often: u32,
    /// How often it leaves the region at its end.
    leaves: u32,
    /// Its innermost part.
    part: usize,
    /// How far [`order`] is with it.
    seen: Seen,
    /// How often each register is read or written in the last few instructions.
    sums: Sums,
    /// Those read or written in it, those written, and those read before they are written.
    used: Set,
    defs: Set,
    reads: Set,
    /// It ends in a border.
    border: bool,
    /// Of what comes in: those that are read before they are written or a border comes, on one of the ways
    /// on from here, and those that are written before they are read.
    wanted: Set,
    replaced: Set,
    /// The block that most often leads here, and how often.
    main: u16,
    most: u32,
    /// What is in hand on the way from that one, and on any of the ways. Of the latter, what may have changed.
    from_main: Set,
    from_some: Set,
    from_changed: Set,
    /// If a loop is entered here, where it begins and ends and what is written in it.
    loop_start: usize,
    loop_end: usize,
    loop_writes: Set,
    /// Those that all ways here bring, and of these the ones that may have changed.
    comes: Set,
    changed: Set,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Seen {
    #[default]
    No,
    Open,
    Done,
}

impl Block {
    /// Those in hand at its end.
    const fn has(&self) -> Set {
        if self.border {
            0
        } else {
            self.used | self.comes
        }
    }

    /// Of these, the ones that may have changed.
    const fn changes(&self) -> Set {
        if self.border {
            0
        } else {
            self.defs | self.changed
        }
    }
}

/// In [`Block::main`]: what comes from outside of the region.
const NOBODY: u16 = u16::MAX;

#[derive(Clone, Debug, Default)]
struct Blocks {
    /// By their addresses, and behind them one that stands for a way that isn't there: so each has two. What is noted
    /// of that one is never asked for.
    all: Vec<Block>,
    /// The ways that some have beside these, and how often each is taken.
    ways: Vec<u16>,
    shares: Vec<u32>,
    /// The number of the block of each step.
    number: Vec<u16>,
    /// Whether [`Block::fails`] says so of some.
    has_checks: bool,
}

impl Blocks {
    fn real(&self) -> &[Block] {
        &self.all[..self.all.len() - 1]
    }

    /// The numbers of the blocks that one leads to beside its two.
    fn more(&self, block: usize) -> &[u16] {
        let Range { start, end } = self.all[block].more;
        &self.ways[start as usize..end as usize]
    }

    /// The numbers of all that one leads to.
    fn to(&self, block: usize) -> impl Iterator<Item = usize> {
        let to = self.all[block].to.iter().chain(self.more(block));
        to.map(|&to| usize::from(to))
    }
}

/// What [`choose`] works with, kept from one unit to the next so that it takes no memory for each.
#[derive(Clone, Debug, Default)]
pub(crate) struct Buffers {
    blocks: Blocks,
    /// Blocks, each behind those that lead to it.
    order: Vec<u16>,
    /// The ways back.
    back: Vec<(u16, u16)>,
    /// The way to where the search is, each with how many of its ways on have been taken.
    way: Vec<(u16, u16)>,
    /// Of each loop, the first and the last block, and the one where it is entered.
    loops: Vec<(u16, u16, u16)>,
    /// Where each part begins and ends, and its [`Part::head`].
    ranges: Vec<(usize, usize, usize)>,
    /// Where parts between two borders may begin and end.
    cuts: Vec<usize>,
    parts: Vec<Part>,
    gains: Vec<u64>,
    /// The plan's homes, once they were asked for. All units that these are for have one plan.
    plan: Option<Homes>,
    /// Those of [`Maps`].
    homes: Vec<Homes>,
    part: Vec<u16>,
    fixed: Vec<u16>,
    states: Vec<Held>,
    leans: Vec<(u32, Set)>,
    ids: Vec<(Held, MapId)>,
}

impl Buffers {
    /// The choice is made, and the emitter needs memory of its own.
    fn empty(&mut self) {
        let Blocks {
            all,
            ways,
            shares,
            number,
            has_checks: _,
        } = &mut self.blocks;
        empty(all);
        empty(ways);
        empty(shares);
        empty(number);
        empty(&mut self.order);
        empty(&mut self.back);
        empty(&mut self.way);
        empty(&mut self.parts);
        empty(&mut self.loops);
        empty(&mut self.ranges);
        empty(&mut self.cuts);
        empty(&mut self.gains);
    }
}

/// Chooses the maps of a region that is entered at the step `entry`.
pub(crate) fn choose(
    region: &Region,
    entry: usize,
    plan: &RegisterMap,
    // The host registers of a unit's own that it has for something else, a bit for each.
    kept: u32,
    buffers: &mut Buffers,
) -> Maps {
    let steps = &region.steps[..];
    let mut maps = Maps::new(plan, steps, buffers);
    let branches_back = |(at, step): (usize, &Step)| step.to().is_some_and(|to| to <= at);
    if steps.len() < SMALL && !steps.iter().enumerate().any(branches_back) {
        return maps;
    }
    let first = blocks(region, entry, &mut buffers.blocks);
    order(first, buffers);
    parts(steps.len(), buffers);
    let Buffers {
        blocks,
        order,
        back,
        parts,
        gains,
        ..
    } = buffers;
    frequencies(blocks, order, first, parts);
    scan(blocks, parts, steps);
    flow(blocks, order, parts, back);
    count(blocks, parts);
    for at in 0..parts.len() {
        let around = parts[parts[at].parent].homes;
        parts[at].homes = own(&parts[at], around, kept, &mut maps.homes, gains);
    }
    if maps.homes.len() != 1 {
        fix(&mut maps, steps, blocks, parts);
    }
    buffers.empty();
    maps
}

/// Whether the registers are where the plan has them when this has been done, or as it is.
pub(crate) fn is_border(step: &Step) -> bool {
    match step.kind {
        Kind::Next | Kind::Jump | Kind::Cond => false,
        Kind::Call | Kind::Ret => true,
        Kind::JumpReg => step.switch.is_none(),
        Kind::Exception => is_system(&step.inst),
    }
}

/// Whether a host may go on in another unit from here, without a look at this one's rows.
pub(crate) fn is_system(inst: &Inst) -> bool {
    matches!(inst, Inst::Exc { op: ExcOp::Svc, .. } | Inst::Eret { .. })
}

/// Goes through each block once, and notes what doesn't depend on the ways to it.
fn scan(blocks: &mut Blocks, parts: &mut [Part], steps: &[Step]) {
    for block in &mut blocks.all {
        let own = &steps[block.start..block.end];
        let mut rest = own.len();
        for few in own.chunks(Sums::PAIRS) {
            let mut sums = Sums::default();
            for step in few {
                let (uses, defs) = (set(step.uses), set(step.defs));
                sums.add(uses, defs);
                block.reads |= (uses | defs & VECTORS) & !block.used;
                block.used |= uses | defs;
                block.defs |= defs;
            }
            rest -= few.len();
            if rest == 0 {
                block.sums = sums;
            } else {
                parts[block.part].add(sums, [0; 2], block.often);
            }
        }
        debug_assert!(own.iter().rev().skip(1).all(|step| !is_border(step)));
    }
}

/// Finds what is in hand where each block begins. `back` are the ways back, from one block to another. What
/// they lead through is gone through twice, and what isn't settled by then costs a move too many.
fn flow(blocks: &mut Blocks, order: &[u16], parts: &mut [Part], back: &[(u16, u16)]) {
    // From the first place in the order that a way leads back to, to the last that one comes from.
    let place = |block: u16| order.iter().position(|&at| at == block);
    let first = back.iter().filter_map(|&(_, to)| place(to)).min();
    let last = back.iter().filter_map(|&(from, _)| place(from)).max();
    let loops = first.zip(last).map(|(first, last)| first..last + 1);
    backwards(blocks, order);
    if let Some(loops) = loops.clone() {
        backwards(blocks, &order[loops]);
    }
    let mut at = 0;
    for number in 1..parts.len() {
        if !parts[number].is_loop() {
            parts[number].writes = parts[parts[number].parent].writes;
            continue;
        }
        let part = &mut parts[number];
        while blocks.all[at].start != part.start {
            at += 1;
        }
        let inside = blocks.all[at..].iter().take_while(|b| b.start < part.end);
        let writes = inside.fold(0, |all, block| all | block.defs);
        let head = &mut blocks.all[part.head];
        (head.loop_start, head.loop_end) = (part.start, part.end);
        head.loop_writes = writes;
        part.writes = writes;
    }
    forwards(blocks, order);
    if let Some(loops) = loops {
        forwards(blocks, &order[loops.start..]);
    }
}

/// [`Block::wanted`] and [`Block::replaced`], from what the blocks behind it say.
fn backwards(blocks: &mut Blocks, order: &[u16]) {
    for &at in order.iter().rev() {
        let at = usize::from(at);
        let (mut wanted, mut replaced) = (0, 0);
        for to in blocks.to(at) {
            wanted |= blocks.all[to].wanted;
            replaced |= blocks.all[to].replaced;
        }
        let block = &mut blocks.all[at];
        // Behind a border nothing is in hand, so nothing goes through.
        let through = if block.border { 0 } else { !block.used };
        block.wanted = block.reads | wanted & through;
        block.replaced = block.defs & !block.reads | replaced & through;
    }
}

/// [`Block::comes`] and [`Block::changed`], from what the blocks before it leave.
fn forwards(blocks: &mut Blocks, order: &[u16]) {
    for &at in order {
        let block = &mut blocks.all[usize::from(at)];
        // One that is written next would be stored for nothing on the ways that have it, so it is worth a
        // load on those that don't.
        block.comes = block.from_some & block.wanted | block.from_main & block.replaced;
        block.changed = block.from_changed & block.comes;
        let (has, changed, start) = (block.has(), block.changes(), block.start);
        let (two, more) = (block.to, block.more.clone());
        let mut leave = |to: u16| {
            let to = &mut blocks.all[usize::from(to)];
            to.from_some |= has;
            if to.main == at {
                to.from_main = has;
            }
            // What a loop doesn't write is stored on the way in, not at each border in it.
            let is_way_in = to.loop_end != 0 && !(to.loop_start..to.loop_end).contains(&start);
            to.from_changed |= if is_way_in {
                changed & to.loop_writes
            } else {
                changed
            };
        };
        two.into_iter().for_each(&mut leave);
        for way in more {
            leave(blocks.ways[way as usize]);
        }
    }
}

/// Says for each step that needs it where the registers are.
fn fix(maps: &mut Maps, steps: &[Step], blocks: &Blocks, parts: &[Part]) {
    let mut before = PLAN;
    for block in blocks.real() {
        let part = parts[block.part].homes;
        maps.part[block.start..block.end].fill(part);
        let last = block.end - 1;
        let dies = |to: usize| blocks.all[usize::from(blocks.number[to])].dies;
        if steps[last].kind == Kind::Cond && !steps[last].to().is_some_and(dies) {
            maps.leans.push((last as u32, parts[block.part].writes));
        }
        if steps[block.start].leader || part != before {
            let homes = &maps.homes[usize::from(part)];
            let own = block.comes & homes.own;
            let held = Held {
                part,
                plan: homes.plan,
                own,
                changed: block.changed & own,
            };
            // Looking for one that is the same would take longer than they save.
            maps.states.push(held);
            maps.fixed[block.start] = maps.states.len() as u16 - 1;
        }
        before = part;
    }
}

/// Finds the blocks, and gives the number of the one that begins at `entry`.
fn blocks(region: &Region, entry: usize, blocks: &mut Blocks) -> usize {
    let steps = &region.steps[..];
    let Blocks {
        all, ways, number, ..
    } = blocks;
    all.clear();
    ways.clear();
    number.clear();
    // The word that would go on with the block.
    let mut goes_on = None;
    for (at, step) in steps.iter().enumerate() {
        if step.leader || goes_on != Some(step.word) {
            if let Some(last) = all.last_mut() {
                last.end = at;
            }
            all.push(Block {
                start: at,
                main: NOBODY,
                ..Block::default()
            });
        }
        number.push(all.len() as u16 - 1);
        goes_on = (step.next && !step.jumps()).then_some(step.word + 1);
    }
    if let Some(last) = all.last_mut() {
        last.end = steps.len();
    }
    let none = all.len() as u16;
    // Whether the last one was a short call, and whether two such came one after the other: few units have that.
    let (mut is_short, mut has_rows) = (false, false);
    for (at, block) in all.iter_mut().enumerate() {
        let last = &steps[block.end - 1];
        let next = steps.get(block.end);
        let is_next = next.is_some_and(|next| next.word == last.word + 1);
        let next = if last.next && is_next {
            at as u16 + 1
        } else {
            none
        };
        let jump = last.to().map_or(none, |to| number[to]);
        block.to = [next, jump];
        let first = ways.len() as u32;
        if let Some(switch) = last.switch {
            let targets = region.switches[usize::from(switch)].iter();
            ways.extend(targets.map(|&to| number[to as usize]));
        }
        block.more = first..ways.len() as u32;
        // What goes to a register's address, returns or raises an exception leaves in one way too.
        let brk = last.kind == Kind::Exception
            && matches!(
                last.inst,
                Inst::Undefined(_) | Inst::Exc { op: ExcOp::Brk, .. }
            );
        // A call that nothing comes behind doesn't come back.
        block.border = is_border(last);
        block.dies = brk || calls(last) && !is_next || last.aside;
        // Where a branch with known targets goes to another one is not worth a guess.
        let all = u32::from(last.next) + u32::from(last.jumps());
        let known = u32::from(next != none) + u32::from(jump != none);
        block.out = all
            .max(1)
            .saturating_sub(known + (block.more.end - block.more.start));
        (block.cond, block.went) = (last.kind == Kind::Cond, last.went);
        let was_short = is_short;
        is_short = calls(last) && block.end - block.start <= SHORT;
        has_rows |= was_short && is_short;
    }
    blocks.has_checks = has_rows && find_checks(steps, all);
    all.push(Block {
        dies: true,
        seen: Seen::Done,
        ..Block::default()
    });
    blocks.shares.clear();
    blocks.shares.resize(blocks.ways.len(), 0);
    usize::from(blocks.number[entry])
}

/// Finds the calls that [checks](Block::fails) lead to, and says if there are some.
fn find_checks(steps: &[Step], all: &mut [Block]) -> bool {
    for at in 0..all.len() {
        let Block { cond, to, .. } = all[at];
        if cond && let Some(to) = all.get_mut(usize::from(to[1])) {
            to.checked = true;
        }
    }
    // Calls that a program makes one after the other look the same, but no branch leads to the second.
    let fails = |block: &Block| {
        block.checked && block.end - block.start <= SHORT && calls(&steps[block.end - 1])
    };
    let mut has_some = false;
    for at in 1..all.len() {
        if fails(&all[at - 1]) && fails(&all[at]) {
            (all[at - 1].fails, all[at].fails) = (true, true);
            has_some = true;
        }
    }
    has_some
}

fn calls(step: &Step) -> bool {
    step.kind == Kind::Call
}

/// Finds the blocks that `first` leads to, each behind those that lead to it, but for the ways back: from a
/// block to one that the way to it went through.
fn order(first: usize, buffers: &mut Buffers) {
    let Buffers {
        blocks,
        order,
        back,
        way,
        loops,
        ..
    } = buffers;
    order.clear();
    back.clear();
    loops.clear();
    way.clear();
    way.push((first as u16, 0));
    blocks.all[first].seen = Seen::Open;
    while let Some((at, taken)) = way.last_mut() {
        let (at, number) = (*at, usize::from(*taken));
        let block = &blocks.all[usize::from(at)];
        let to = match block.to.get(number) {
            Some(&to) => to,
            None => match blocks.more(usize::from(at)).get(number - 2) {
                Some(&to) => to,
                None => {
                    blocks.all[usize::from(at)].seen = Seen::Done;
                    order.push(at);
                    way.pop();
                    continue;
                }
            },
        };
        *taken += 1;
        let seen = &mut blocks.all[usize::from(to)].seen;
        match *seen {
            Seen::No => {
                *seen = Seen::Open;
                way.push((to, 0));
            }
            Seen::Open => {
                back.push((at, to));
                // One that is entered in its middle comes back there from what lies before.
                let (mut first, mut last) = (at.min(to), at.max(to));
                if at < to {
                    let round = way.iter().rev().map(|&(block, _)| block);
                    for block in round.take_while(|&block| block != to) {
                        (first, last) = (first.min(block), last.max(block));
                    }
                }
                loops.push((first, last, to));
            }
            Seen::Done => {}
        }
    }
    order.reverse();
}

/// Finds the parts, each behind the one around it, by their starts.
fn parts(len: usize, buffers: &mut Buffers) {
    let Buffers {
        blocks,
        parts,
        loops,
        ..
    } = buffers;
    parts.clear();
    parts.push(Part::new(0, len, NO_LOOP, 0));
    loops.sort_unstable_by_key(|&(first, last, _)| (first, Reverse(last)));
    let mut inner = 0;
    for &mut (first, last, head) in loops {
        let [first, last, head] = [first, last, head].map(usize::from);
        let (start, end) = (blocks.all[first].start, blocks.all[last].end);
        while parts[inner].end <= start {
            inner = parts[inner].parent;
        }
        if inner != 0 && parts[inner].start == start {
            // The same loop, by another way back.
            continue;
        }
        // One that begins inside another ends there too.
        let mut around = inner;
        while parts[around].end < end {
            parts[around].end = end;
            around = parts[around].parent;
        }
        parts.push(Part::new(start, end, head, inner));
        inner = parts.len() - 1;
    }
    between_borders(len, buffers);
}

/// Adds what lies between two borders. Of a loop with a border in it, the start and the end divide it as borders do, so each part is inside
/// another or beside it.
fn between_borders(len: usize, buffers: &mut Buffers) {
    let Buffers {
        blocks,
        parts,
        ranges,
        cuts,
        ..
    } = buffers;
    cuts.clear();
    let borders = blocks.real().iter().filter(|block| block.border);
    cuts.extend(borders.map(|block| block.end));
    let borders = cuts.len();
    ranges.clear();
    for part in &parts[1..] {
        ranges.push((part.start, part.end, part.head));
        // The first border behind its start.
        let first = cuts[..borders].partition_point(|&border| border <= part.start);
        if cuts[..borders]
            .get(first)
            .is_some_and(|&border| border <= part.end)
        {
            cuts.extend([part.start, part.end]);
        }
    }
    cuts.extend([0, len]);
    cuts.sort_unstable();
    let loops = ranges.len();
    for ends in cuts.windows(2) {
        let own = (ends[0], ends[1]);
        let is_known = own == (0, len)
            || ranges[..loops]
                .iter()
                .any(|&(start, end, _)| (start, end) == own);
        if own.1 - own.0 >= FEW && !is_known {
            ranges.push((own.0, own.1, NO_LOOP));
        }
    }
    if ranges.len() == loops {
        return;
    }
    ranges.sort_unstable_by_key(|&(start, end, _)| (start, Reverse(end)));
    parts.truncate(1);
    let mut inner = 0;
    for &mut (start, end, head) in ranges {
        while parts[inner].end <= start {
            inner = parts[inner].parent;
        }
        debug_assert!(
            end <= parts[inner].end,
            "a part that ends behind the one around it"
        );
        parts.push(Part::new(start, end, head, inner));
        inner = parts.len() - 1;
    }
}

/// Fills in how often each block runs, and each part's ways in and out.
fn frequencies(blocks: &mut Blocks, order: &[u16], first: usize, parts: &mut [Part]) {
    let has_loops = parts.len() != 1;
    if has_loops {
        let (mut part, mut next) = (0, 1);
        let real = blocks.all.len() - 1;
        for block in &mut blocks.all[..real] {
            while parts[part].end <= block.start {
                part = parts[part].parent;
            }
            while parts
                .get(next)
                .is_some_and(|next| next.start == block.start)
            {
                part = next;
                next += 1;
            }
            block.part = part;
        }
        for (number, part) in parts.iter().enumerate().filter(|(_, part)| part.is_loop()) {
            let head = &mut blocks.all[part.head];
            let mut around = head.part;
            while around != 0 && !parts[around].is_loop() {
                around = parts[around].parent;
            }
            head.goes_round = around == number;
        }
    }
    for &at in order.iter().rev() {
        let at = usize::from(at);
        let Block { out, dies, .. } = blocks.all[at];
        blocks.all[at].dies = dies || out == 0 && blocks.to(at).all(|to| blocks.all[to].dies);
    }
    (blocks.all[first].often, blocks.all[first].most) = (ONCE, ONCE);
    parts[blocks.all[first].part].plan = ONCE;
    for &number in order {
        let at = usize::from(number);
        // From here on, that it is done.
        blocks.all[at].seen = Seen::No;
        let Block {
            start,
            out,
            part,
            to: two,
            ..
        } = blocks.all[at];
        let turns = if blocks.all[at].goes_round { TURNS } else { 1 };
        let often = (blocks.all[at].often * turns).clamp(1, MOST);
        blocks.all[at].often = often;
        // Of the ways that it has, one that was seen to be taken when the other was not is the only one.
        let Block { cond, went, .. } = blocks.all[at];
        let only = matches!(went, 1 | 2).then_some(usize::from(went == 2));
        let none = blocks.all.len() - 1;
        let out = match only {
            Some(way) if out != 0 => u32::from(usize::from(two[way]) == none),
            _ => out,
        };
        let lives = match only {
            None => blocks.to(at).filter(|&to| !blocks.all[to].dies).count() as u32,
            Some(way) => {
                let to = blocks.all.get(usize::from(two[way]));
                u32::from(to.is_some_and(|to| !to.dies))
            }
        };
        // One of its two ways is a check that fails.
        let is_check = blocks.has_checks && cond && went == 0 && out + lives == 2 && {
            let fails = |to: &usize| !blocks.all[*to].dies && blocks.all[*to].fails;
            blocks.to(at).filter(fails).count() == 1
        };
        let [each, rare] = if is_check {
            [often - often / RARE, often / RARE]
        } else {
            [often / (out + lives).max(1); 2]
        };
        parts[part].plan += out * each;
        blocks.all[at].leaves = out * each;
        let more = blocks.all[at].more.clone();
        // Behind a border everything is as the plan has it, whatever part comes.
        let moves = !blocks.all[at].border;
        let mut take = |to: u16| {
            let to = &mut blocks.all[usize::from(to)];
            // Each time round takes one of the ways, but a way out only the last.
            let mut share = match (to.dies, to.fails) {
                (true, _) => 0,
                (_, true) => rare,
                (_, false) => each,
            };
            if to.part != part && share != 0 {
                let mut inner = part;
                while !parts[inner].has(to.start) {
                    if parts[inner].is_loop() {
                        share = (often / TURNS).min(share);
                    }
                    parts[inner].ways += if moves { share } else { 0 };
                    inner = parts[inner].parent;
                }
                let mut into = to.part;
                while into != inner && !parts[into].has(start) {
                    parts[into].ways += if moves { share } else { 0 };
                    into = parts[into].parent;
                }
            }
            // A loop's way back rather than the way in: a loop that matters goes round more often than it is taken to here.
            let weight = share << u32::from(to.seen == Seen::No);
            if weight >= to.most {
                (to.main, to.most) = (number, weight);
            }
            if to.seen != Seen::No {
                to.often += share;
            }
            share
        };
        let shares = match only {
            None => two.map(&mut take),
            Some(0) => [take(two[0]), 0],
            Some(_) => [0, take(two[1])],
        };
        for way in more {
            let way = way as usize;
            blocks.shares[way] = take(blocks.ways[way]);
        }
        blocks.all[at].shares = shares;
    }
}

/// Counts for the parts that this way leaves what has to be stored, and for those that it enters what has to be loaded.
fn cross(parts: &mut [Part], from: &Block, to: &Block, share: u32) {
    let (stores, loads) = (from.changes() & to.changed, to.comes & from.has());
    let mut add = |part: usize, registers: Set| {
        for at in members(registers) {
            parts[part].crosses[at] += share;
        }
        parts[part].parent
    };
    let (mut out, mut into) = (from.part, to.part);
    // Parts have the numbers of those around them before their own.
    while out != into {
        if out > into {
            out = add(out, stores);
        } else {
            into = add(into, loads);
        }
    }
}

/// Counts what depends on the ways to each block, and adds to each part what the ones inside it have.
fn count(blocks: &Blocks, parts: &mut [Part]) {
    for block in blocks.real() {
        let (has, changed) = (block.has(), block.changes());
        // At a border it goes to the vCPU, wherever it was written.
        let stores = if block.border {
            block.defs | block.changed
        } else {
            0
        };
        let loads = block.reads & !block.comes;
        let part = &mut parts[block.part];
        part.add(block.sums, [loads, stores], block.often);
        part.moves(changed, block.leaves);
        let mut lead = |to: u16, share: u32| {
            if share == 0 {
                return;
            }
            let to = &blocks.all[usize::from(to)];
            let moves = to.comes & !has | changed & !to.changed;
            parts[block.part].moves(moves, share);
            if to.part != block.part && !block.border {
                cross(parts, block, to, share);
            }
        };
        lead(block.to[0], block.shares[0]);
        lead(block.to[1], block.shares[1]);
        for way in block.more.clone() {
            let way = way as usize;
            lead(blocks.ways[way], blocks.shares[way]);
        }
        let next = usize::from(block.to[0]);
        if block.border && next < blocks.real().len() {
            // It is left, and what comes behind it entered.
            parts[block.part].plan += block.often;
            parts[blocks.all[next].part].plan += block.often;
        }
    }
    for at in (1..parts.len()).rev() {
        let (before, rest) = parts.split_at_mut(at);
        let (part, around) = (&rest[0], &mut before[rest[0].parent]);
        for (all, uses) in around.uses.iter_mut().zip(part.uses) {
            *all += uses;
        }
        for (all, moves) in around.moves.iter_mut().zip(part.moves) {
            *all += moves;
        }
        around.used |= part.used;
        around.plan += part.plan;
    }
}

/// The number of the homes for a part, from those around it.
fn own(part: &Part, around: u16, kept: u32, homes: &mut Vec<Homes>, gains: &mut Vec<u64>) -> u16 {
    let from = &homes[usize::from(around)];
    if part.used & !(from.own | from.plan) == 0 {
        return around;
    }
    let mut own = from.clone();
    let plan = &homes[usize::from(PLAN)];
    let mut any = false;
    for class in [!VECTORS, VECTORS] {
        any |= exchange(part, &mut own, plan, class, kept, gains);
    }
    if !any {
        return around;
    }
    homes.push(own);
    homes.len() as u16 - 1
}

/// Who has the host registers of a class, and what each loses without.
struct Hosts {
    taken: u32,
    loss: [u32; 32],
    who: [u8; 32],
}

impl Hosts {
    fn give(&mut self, host: u8, loss: u32, who: usize) {
        let at = usize::from(host);
        self.taken |= 1 << host;
        (self.loss[at], self.who[at]) = (loss, who as u8);
    }

    /// The one whose loss is the least, the first of several.
    fn least(&self) -> Option<u8> {
        let all = members(self.taken.into());
        all.min_by_key(|&host| self.loss[host])
            .map(|host| host as u8)
    }
}

/// Gives host registers to those of a class that gain most. False: to none.
fn exchange(
    part: &Part,
    own: &mut Homes,
    plan: &Homes,
    class: Set,
    kept: u32,
    gains: &mut Vec<u64>,
) -> bool {
    let gain = |at: usize| part.uses[at].saturating_sub(part.moves[at]);
    // One that has none around the part comes in and goes out besides.
    let gain_alone = |at: usize| gain(at).saturating_sub(part.crosses[at]);
    // What one that has a home loses without it: its uses, and the moves out and in at each border, or at
    // the ways in and out of the part.
    let loss = |at: usize, in_plan: bool| {
        if in_plan {
            part.uses[at]
                .saturating_add(part.ways)
                .saturating_add(part.plan)
        } else {
            gain(at).saturating_add(part.crosses[at])
        }
    };
    let held = (own.own | own.plan) & class;
    // The one that gains most comes last, and of two that are as good the first one.
    gains.clear();
    for at in members(part.used & !held & class) {
        let gain = if plan.host(at).is_some() {
            part.uses[at]
        } else {
            gain_alone(at)
        };
        if gain != 0 {
            gains.push(u64::from(gain) << 6 | (63 - at as u64));
        }
    }
    if gains.is_empty() {
        return false;
    }
    gains.sort_unstable();
    let mut hosts = Hosts {
        taken: 0,
        loss: [0; 32],
        who: [0; 32],
    };
    for at in members(held) {
        if let Some(host) = own.host(at) {
            hosts.give(host, loss(at, own.plan >> at & 1 != 0), at);
        }
    }
    let free = |taken: u32| {
        let mut free = OWN.into_iter().filter(|_| class != VECTORS);
        free.find(|&host| (taken | kept) >> host & 1 == 0)
    };
    let mut any = false;
    let mut full = false;
    for &gain in gains.iter().rev() {
        let (gains, new) = ((gain >> 6) as u32, 63 - (gain & 63) as usize);
        // One that the plan has at home goes there or nowhere.
        let only = plan.host(new);
        let host = match only {
            Some(host) => host,
            None if full => continue,
            None => {
                let Some(host) = free(hosts.taken).or_else(|| hosts.least()) else {
                    break;
                };
                host
            }
        };
        if hosts.taken >> host & 1 != 0 {
            let old = usize::from(hosts.who[usize::from(host)]);
            if gains <= hosts.loss[usize::from(host)] {
                // Those that come later gain less.
                full |= only.is_none();
                continue;
            }
            own.of[old] = plan.of[old];
            own.own &= !(1 << old);
            own.plan &= !(1 << old);
        }
        own.of[new] = host;
        if only.is_some() {
            own.plan |= 1 << new;
        } else {
            own.own |= 1 << new;
        }
        hosts.give(host, loss(new, only.is_some()), new);
        any = true;
    }
    any
}

#[cfg(test)]
mod tests {
    use state::{Features, Plan};
    use unit::{Ctx, NoPeek};

    use super::*;
    use crate::region::{self, region};

    const RET: u32 = 0xd65f_03c0;
    /// `add x4, x5, x6`: none of them is in a host register by the plan.
    const ADD: u32 = 0x8b06_00a4;
    /// `cbnz x4, .` and `b .`, by so many words.
    const fn cbnz(words: i32) -> u32 {
        0xb500_0004 | (words as u32 & 0x7_ffff) << 5
    }
    const fn b(words: i32) -> u32 {
        0x1400_0000 | words as u32 & 0x03ff_ffff
    }

    fn reach(code: &[u32]) -> Region {
        let buffers = &mut region::Buffers::default();
        region(
            code,
            0,
            100,
            Ctx(0),
            [&unit::Words::NONE; 2],
            &mut NoPeek,
            buffers,
        )
    }

    /// The blocks and the parts.
    fn parted(code: &[u32]) -> (Blocks, Vec<Part>) {
        parted_region(&reach(code))
    }

    fn parted_region(region: &Region) -> (Blocks, Vec<Part>) {
        let mut buffers = Buffers::default();
        let first = blocks(region, 0, &mut buffers.blocks);
        order(first, &mut buffers);
        parts(region.steps.len(), &mut buffers);
        let Buffers {
            mut blocks,
            order,
            mut parts,
            ..
        } = buffers;
        frequencies(&mut blocks, &order, first, &mut parts);
        (blocks, parts)
    }

    fn found(code: &[u32]) -> Vec<(usize, usize, usize)> {
        let (_, parts) = parted(code);
        parts.iter().map(|p| (p.start, p.end, p.parent)).collect()
    }

    fn often(code: &[u32]) -> Vec<(usize, u32)> {
        let (blocks, _) = parted(code);
        blocks.real().iter().map(|b| (b.start, b.often)).collect()
    }

    #[test]
    fn a_loop_keeps_what_it_uses_in_host_registers() {
        let code = [ADD, ADD, ADD, ADD, cbnz(-3), RET];
        let plan = Plan::new(Features::default()).map;
        let maps = choose(&reach(&code), 0, &plan, 0, &mut Buffers::default());
        let there = maps.fixed(1).unwrap();
        for used in [4, 5, 6] {
            assert!(maps.host(&there, used).is_some(), "x{used}");
        }
        assert_eq!(
            there.changed,
            1 << 4,
            "x4 alone is written, and is not stored each time round"
        );
    }

    /// A sum over two tables as an engine for JavaScript makes it: a check of each sum and of each index leads out, to a call that
    /// ends the function's fast code.
    #[test]
    fn a_loop_with_checks_keeps_its_counter_in_a_host_register() {
        /// `b.vs .` and `b.hs .`, by so many words.
        const fn vs(words: u32) -> u32 {
            0x5400_0006 | words << 5
        }
        const fn hs(words: u32) -> u32 {
            0x5400_0002 | words << 5
        }
        const LOOP: [u32; 18] = [
            0x2b06_00aa, // adds w10, w5, w6
            vs(17),
            0x6b07_015f, // cmp w10, w7
            hs(16),
            0xb86a_586b, // ldr w11, [x3, w10, uxtw #2]
            0x2b0c_00aa, // adds w10, w5, w12
            vs(14),
            0x6b07_015f, // cmp w10, w7
            hs(13),
            0xb86a_588d, // ldr w13, [x4, w10, uxtw #2]
            0x2b0d_016b, // adds w11, w11, w13
            vs(11),
            0x0b0b_01ce, // add w14, w14, w11
            0x1100_04a5, // add w5, w5, #1
            0x7101_80bf, // cmp w5, #96
            0x54ff_fe2b, // b.lt to the first
            RET,
            RET,
        ];
        let mut code = LOOP.to_vec();
        code.extend([CALL; 5]);
        for plan in [Plan::new, Plan::for_macos] {
            let plan = plan(Features::default()).map;
            let maps = choose(&reach(&code), 0, &plan, 0, &mut Buffers::default());
            let there = maps.fixed(0).unwrap();
            // And what is made anew in each turn isn't stored for the next one either.
            for (used, what) in [(5, "counter"), (14, "sum"), (10, "index"), (11, "element")] {
                assert!(maps.host(&there, used).is_some(), "the {what} is in memory");
                let is_kept = (there.plan | there.changed) >> used & 1 != 0;
                assert!(is_kept, "the {what} is stored each time round");
            }
        }
        // Its end is reached nearly as often as its start, though five ways lead out before.
        let runs = often(&code);
        assert!(runs[5].1 > TURNS * ONCE * 2 / 3, "{runs:?}");
        // Two calls that a program makes one behind the other are no such place.
        let runs = often(&[cbnz(3), ADD, RET, CALL, CALL, RET]);
        assert_eq!(runs[2], (3, ONCE / 2));
    }

    #[test]
    fn a_branch_that_was_seen_goes_where_it_went() {
        let code = [ADD, cbnz(3), ADD, RET, ADD, RET];
        // Whether it went on, and whether to its target.
        let often = |went: [bool; 2]| {
            let mut seen = [unit::Words::NONE; 2];
            for (seen, _) in seen.iter_mut().zip(went).filter(|(_, went)| *went) {
                seen.add(1);
            }
            let mut region = reach(&code);
            region.put_aside([&seen[0], &seen[1]], &mut region::Buffers::default());
            let (blocks, _) = parted_region(&region);
            [blocks.all[1].often, blocks.all[2].often]
        };
        assert_eq!(often([false, false]), [ONCE / 2; 2]);
        assert_eq!(often([true, true]), [ONCE / 2; 2]);
        assert_eq!(often([true, false]), [ONCE, 1]);
        assert_eq!(often([false, true]), [1, ONCE]);
    }

    /// A loop with its condition behind the rest, where it is entered.
    const ENTERED_AT_ITS_END: [u32; 7] = [b(4), ADD, ADD, ADD, ADD, cbnz(-4), RET];

    #[test]
    fn a_loop_that_is_entered_at_its_end_is_a_part_like_others() {
        assert_eq!(found(&ENTERED_AT_ITS_END), [(0, 7, 0), (1, 6, 0)]);
        // Where it is entered comes once more than the rest.
        let runs = [(0, 1), (1, 1), (4, TURNS), (6, 1)];
        let runs = runs.map(|(at, runs)| (at, runs * ONCE));
        assert_eq!(often(&ENTERED_AT_ITS_END), runs);
        let plan = Plan::new(Features::default()).map;
        let maps = choose(
            &reach(&ENTERED_AT_ITS_END),
            0,
            &plan,
            0,
            &mut Buffers::default(),
        );
        for start in [1, 4] {
            let there = maps.fixed(start).unwrap();
            for used in [4, 5, 6] {
                assert!(maps.host(&there, used).is_some(), "x{used} at {start}");
            }
        }
    }

    #[test]
    fn a_loop_entered_in_its_middle_that_holds_another_is_around_it() {
        // Into the middle, and there a loop of one block; then back to the first ADD.
        let code = [b(2), ADD, ADD, cbnz(-1), ADD, cbnz(-4), RET];
        assert_eq!(found(&code), [(0, 7, 0), (1, 6, 0), (2, 4, 1)]);
    }

    #[test]
    fn what_a_loop_with_a_call_only_reads_is_stored_before_it() {
        /// `mov x5, x0`, `bl` far away, and `add x4, x4, x5`.
        const CODE: [u32; 7] = [
            0xaa00_03e5,
            0x8b05_0084,
            0x9400_1000,
            0x8b05_0084,
            cbnz(-3),
            ADD,
            RET,
        ];
        let plan = Plan::new(Features::default()).map;
        let maps = choose(&reach(&CODE), 0, &plan, 0, &mut Buffers::default());
        let there = maps.fixed(1).unwrap();
        assert_eq!(there.own >> 4 & 0b11, 0b11, "both are in hand");
        assert_eq!(there.changed >> 4 & 0b11, 0b01);
    }

    #[test]
    fn a_block_behind_the_end_that_branches_back_is_no_loop() {
        // CBNZ to the last ADD, which goes back to behind the CBNZ.
        assert_eq!(
            found(&[ADD, cbnz(4), ADD, ADD, RET, ADD, b(-4)]),
            [(0, 7, 0)]
        );
    }

    /// `add x9, x10, x11`, and `bl` far away.
    const OTHER: u32 = 0x8b0b_0149;
    const CALL: u32 = 0x9400_1000;

    #[test]
    fn what_lies_between_two_calls_has_homes_of_its_own() {
        let mut code = [[ADD; 15], [OTHER; 15], [ADD; 15]]
            .map(|few| [&few[..], &[CALL]].concat())
            .concat();
        code.push(RET);
        assert_eq!(
            found(&code),
            [(0, 49, 0), (0, 16, 0), (16, 32, 0), (32, 48, 0)]
        );
        let plan = Plan::new(Features::default()).map;
        let maps = choose(&reach(&code), 0, &plan, 0, &mut Buffers::default());
        for (from, registers) in [(0, [4, 5, 6]), (16, [9, 10, 11]), (32, [4, 5, 6])] {
            for register in registers {
                assert!(
                    maps.own_host(from, register).is_some(),
                    "x{register} at {from}"
                );
            }
        }
        // Nothing is moved from one to the next: a call finds all where the plan has it.
        for from in [16, 32] {
            assert_eq!(maps.fixed(from).unwrap().own, 0);
        }
    }

    #[test]
    fn a_loop_with_a_call_is_divided_and_one_without_is_not() {
        let around = [cbnz(-8), RET];
        let code =
            |inside: u32| [&[ADD, ADD, ADD, ADD][..], &[inside], &[ADD; 3], &around].concat();
        assert_eq!(found(&code(ADD)), [(0, 10, 0), (0, 9, 0)]);
        // What is left of it behind the call is too little for a part.
        assert_eq!(found(&code(CALL)), [(0, 10, 0), (0, 9, 0)]);
        let long = [&[ADD; 15][..], &[CALL], &[OTHER; 16], &[cbnz(-32), RET]].concat();
        assert_eq!(
            found(&long),
            [(0, 34, 0), (0, 33, 0), (0, 16, 1), (16, 33, 1)]
        );
        // The loop goes round twice, though a part begins with it.
        assert_eq!(often(&long)[0], (0, TURNS * ONCE));
    }

    #[test]
    fn a_loop_in_a_loop_is_a_part_of_its_own() {
        let code = [ADD, ADD, ADD, cbnz(-1), cbnz(-3), RET];
        assert_eq!(found(&code), [(0, 6, 0), (1, 5, 0), (2, 4, 1)]);
        let runs = [(0, 1), (1, TURNS), (2, TURNS * TURNS), (4, TURNS), (5, 1)];
        assert_eq!(often(&code), runs.map(|(at, runs)| (at, runs * ONCE)));
        let (_, parts) = parted(&code);
        // Into it and out of it.
        let ways: Vec<_> = parts
            .iter()
            .map(|p| (p.ways / ONCE, p.plan / ONCE))
            .collect();
        assert_eq!(ways, [(0, 2), (2, 0), (2 * TURNS, 0)]);
    }

    #[test]
    fn what_ends_in_a_panic_hardly_ever_runs() {
        const BRK: u32 = 0xd420_0020;
        let code = [cbnz(3), ADD, RET, ADD, BRK];
        assert_eq!(often(&code), [(0, ONCE), (1, ONCE), (3, 1)]);
        assert_eq!(often(&[cbnz(3), ADD, RET, ADD, RET])[2], (3, ONCE / 2));
    }
}
