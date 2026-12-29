//! Loads and stores of general registers.
//!
//! A guest address is used as it is, so a load is a load. x86 keeps loads in order, stores in order, and
//! no store before an earlier load, so an acquiring load is a plain one. A releasing store is an exchange,
//! which later acquiring loads don't pass.
//!
//! x86 has no page for an address with a tag. As most have none, taking it out costs nothing until an
//! instruction has met one: see [`Emitter::takes_tag_out`].

use core::mem::offset_of;

use a64::{Addr, Extend, Fill, Inst, Order, Reg, Size, Wb};
use state::{Private, Vcpu};

use crate::asm::{Ahead, Alu, Cc, Gpr, Mem, RAX, RCX, RDX, Rm, Shift, Width, Xmm};
use crate::emit::{Away, Done, Emitter, Uncovered};
use crate::maker::base;
use crate::vop::VXORPS;

pub(crate) fn width(size: Size) -> Result<Width, Uncovered> {
    match size {
        Size::B => Ok(Width::B8),
        Size::H => Ok(Width::B16),
        Size::S => Ok(Width::B32),
        Size::D => Ok(Width::B64),
        Size::Q => Err(Uncovered),
    }
}

/// An address, and what its base becomes after the access.
#[derive(Clone, Copy)]
pub(crate) struct Place {
    pub(crate) at: Mem,
    back: Option<(Reg, i32)>,
}

/// Which addresses are known to be in the right half, by the base that they are counted from: for accesses
/// with EL0's rights, and for all others. Where [`Tested::REACH`] is added to an address of the low half, no
/// page is there or it is still in it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tested([Option<(Reg, i64)>; 2]);

impl Tested {
    /// From the address that was tested to the end of an access that needs no test.
    const REACH: i32 = 4096;

    /// The base, and what is added to it for the access.
    fn split(addr: Addr) -> Option<(Reg, i64)> {
        match addr {
            Addr::Imm { rn, wb, off } => Some((rn, if wb == Wb::Post { 0 } else { off.into() })),
            Addr::Reg { .. } => None,
        }
    }

    fn has(self, user: bool, addr: Addr) -> bool {
        let (Some((base, from)), Some((rn, at))) = (self.0[usize::from(user)], Self::split(addr))
        else {
            return false;
        };
        // An access has 16 bytes at most.
        base == rn && (from..=from + i64::from(Self::REACH) - 16).contains(&at)
    }

    fn add(&mut self, user: bool, addr: Addr) {
        if let Some(tested) = Self::split(addr) {
            self.0[usize::from(user)] = Some(tested);
        }
    }

    /// Behind this instruction, which writes these integer registers, the base is another one, or holds
    /// something else.
    pub(crate) fn pass(&mut self, inst: &Inst, writes: u32) {
        for tested in &mut self.0 {
            *tested = tested.and_then(|(base, from)| {
                if writes >> base.0 & 1 == 0 {
                    return Some((base, from));
                }
                Some((base, from - moves(inst, base)?))
            });
        }
    }
}

/// What the instruction adds to the register, if that is all it does to it.
fn moves(inst: &Inst, register: Reg) -> Option<i64> {
    let written = |rn: Reg, wb: Wb, off: i32, loaded: &[Reg]| {
        (rn == register && wb != Wb::No && !loaded.contains(&register)).then_some(off.into())
    };
    match *inst {
        Inst::AddSubImm {
            sf: true,
            sub,
            rd,
            rn,
            imm,
            ..
        } if rd == register && rn == register => {
            let imm = i64::from(imm);
            Some(if sub { -imm } else { imm })
        }
        Inst::Load {
            rt,
            addr: Addr::Imm { rn, wb, off },
            ..
        } => written(rn, wb, off, &[rt]),
        Inst::Store {
            addr: Addr::Imm { rn, wb, off },
            ..
        }
        | Inst::StorePair { rn, wb, off, .. } => written(rn, wb, off, &[]),
        Inst::LoadPair {
            rt,
            rt2,
            rn,
            wb,
            off,
            ..
        } => written(rn, wb, off, &[rt, rt2]),
        _ => None,
    }
}

impl Emitter<'_> {
    /// The instructions of this module.
    pub(crate) fn memory(&mut self, inst: &Inst) -> Done {
        match *inst {
            Inst::Load {
                size,
                fill,
                user,
                rt,
                addr,
                ..
            } => {
                let w = width(size)?;
                let place = self.allowed(user, addr);
                self.load(w, fill, rt, place.at);
                self.write_back(place);
                self.go_where_it_leads(rt);
            }
            Inst::LoadAuth {
                rt, rn, wb, off, ..
            } => {
                let place = self.place(Addr::Imm { rn, wb, off });
                self.load(Width::B64, Fill::Zero, rt, place.at);
                self.write_back(place);
            }
            Inst::LoadLit {
                size,
                fill,
                rt,
                off,
            } => {
                let w = width(size)?;
                self.guest_address(RCX, i64::from(self.word()) * 4 + i64::from(off));
                self.load(w, fill, rt, Mem::at(RCX, 0));
            }
            Inst::Store {
                size,
                order,
                user,
                rt,
                addr,
            } => {
                let w = width(size)?;
                let place = self.allowed(user, addr);
                if order == Order::No {
                    self.store(w, place.at, rt);
                } else {
                    self.copy(Width::B64, RAX, rt);
                    self.asm.xchg(w, place.at, RAX);
                }
                self.write_back(place);
            }
            Inst::LoadPair {
                size,
                fill,
                rt,
                rt2,
                rn,
                wb,
                off,
                ..
            } => {
                let place = self.allowed(false, Addr::Imm { rn, wb, off });
                match size {
                    Size::S => self.load_words(fill, rt, rt2, place.at),
                    Size::D => {
                        let off = if wb == Wb::Post { 0 } else { off };
                        let whole = self.loads_whole(rn, off, place.at);
                        let stored = self.half_stored_soon(rn, off, [rt, rt2]);
                        self.load_pair(whole, stored, rt, rt2, place);
                    }
                    _ => return Err(Uncovered),
                }
                self.write_back(place);
            }
            Inst::StorePair {
                size,
                rt,
                rt2,
                rn,
                wb,
                off,
                ..
            } => {
                let place = self.allowed(false, Addr::Imm { rn, wb, off });
                match size {
                    Size::S => self.store_words(rt, rt2, place.at),
                    Size::D => self.store_pair(is_stack(rn), rt, rt2, place.at),
                    _ => return Err(Uncovered),
                }
                self.write_back(place);
            }
            Inst::Prefetch { op, addr } => {
                if let Some(ahead) = Ahead::of(op) {
                    // Without the check of the address, as neither CPU's instruction ever faults.
                    let place = self.place(addr);
                    self.asm.prefetch(ahead, place.at);
                }
            }
            Inst::PrefetchLit { op, off } => {
                if let Some(ahead) = Ahead::of(op) {
                    self.guest_address(RCX, i64::from(self.word()) * 4 + i64::from(off));
                    self.asm.prefetch(ahead, Mem::at(RCX, 0));
                }
            }
            _ => return Err(Uncovered),
        }
        Ok(())
    }

    // ------------------------------------------------------------------ addresses

    /// A host register, a home or `scratch`, with the address in `rn` as an access takes it.
    pub(crate) fn base(&mut self, rn: Reg, scratch: Gpr) -> Gpr {
        if !self.takes_tag_out(rn) {
            return self.read(rn, scratch);
        }
        let from = self.operand(rn, scratch);
        self.without_tag(scratch, from);
        scratch
    }

    /// `to` = an address, which is in another register or in memory, without its tag if it is one of the
    /// low half. One of the high half stays, so that it leads or fails as it would have.
    fn without_tag(&mut self, to: Gpr, from: Rm) {
        self.asm.mov(Width::B64, to, from);
        self.asm.shift(Width::B64, Shift::Shl, to, 8);
        self.asm.shift(Width::B64, Shift::Sar, to, 8);
        self.asm.alu(Width::B64, Alu::And, to, from);
    }

    /// The base for an address that is `off` bytes from it, and the rest of `off`.
    fn based(&mut self, rn: Reg, off: i32) -> Mem {
        if off >= 0 || !self.takes_tag_out(rn) {
            return Mem::at(self.base(rn, RCX), off);
        }
        // Below the start of the low half is the high one, but not for an address with a tag.
        let base = self.read(rn, RDX);
        self.asm.lea(Width::B64, RDX, Mem::at(base, off));
        self.without_tag(RCX, RDX.into());
        Mem::at(RCX, 0)
    }

    /// The value of `rn`, whose address is in `base`: that or, if a tag was taken out, a home or `scratch`.
    pub(crate) fn with_tag(&mut self, rn: Reg, base: Gpr, scratch: Gpr) -> Gpr {
        if self.takes_tag_out(rn) {
            self.read(rn, scratch)
        } else {
            base
        }
    }

    /// Uses `rcx` and `rdx` at most, and leaves EFLAGS alone where there is no tag to take out.
    pub(crate) fn place(&mut self, addr: Addr) -> Place {
        match addr {
            Addr::Imm { rn, wb, off } => {
                let (off, back) = match wb {
                    Wb::No => (off, None),
                    Wb::Pre => (off, Some((rn, off))),
                    Wb::Post => (0, Some((rn, off))),
                };
                let at = self.based(rn, off);
                Place { at, back }
            }
            Addr::Reg { rn, rm, ext, shift } => {
                let base = self.read(rn, RCX);
                let mut index = match ext {
                    Extend::Uxtw => {
                        let m = self.operand(rm, RDX);
                        self.asm.mov(Width::B32, RDX, m);
                        RDX
                    }
                    Extend::Sxtw => {
                        let m = self.operand(rm, RDX);
                        self.asm.sign_extend(Width::B64, Width::B32, RDX, m);
                        RDX
                    }
                    _ => self.read(rm, RDX),
                };
                let mut scale = shift;
                if scale > 3 {
                    self.asm.lea_scaled(Width::B64, RDX, index, 3);
                    index = RDX;
                    scale -= 3;
                }
                let mut at = Mem::indexed(base, index, scale, 0);
                if self.takes_tag_out(rn) {
                    self.asm.lea(Width::B64, RDX, at);
                    self.without_tag(RCX, RDX.into());
                    at = Mem::at(RCX, 0);
                }
                Place { at, back: None }
            }
        }
    }

    /// The new base, once the access is done. `rcx` is still what [`Emitter::place`] left there.
    pub(crate) fn write_back(&mut self, place: Place) {
        if let Some((rn, by)) = place.back {
            let base = self.with_tag(rn, place.at.base, RCX);
            let to = self.dest(rn, RCX);
            // A pair that loads its own base has overwritten it, which ARM leaves open.
            self.asm.lea(Width::B64, to, Mem::at(base, by));
            self.write(rn, to);
        }
    }

    // ------------------------------------------------------------------ accesses

    /// The place, if the access may be done here; otherwise it is done by hand. Uses `rax` as well, and
    /// overwrites EFLAGS, in the only two cases where that is a question:
    ///
    /// - LDTR and STTR at EL1 have EL0's rights. While `Private::low_end` is the end of the low half, a page
    ///   there that is in the CPU's tables is one that programs may reach, by docs/interfaces.md, section 8,
    ///   and a write is allowed to both or none. So the CPU checks all, now that PAN does not stand in the
    ///   way, and only what lies from `low_end` on is not for it.
    /// - Any other access of EL1 while the pages of programs are open for one of those: PAN does stand in its
    ///   way, unless it goes to the high half.
    ///
    /// One test does for all accesses that follow in the same page or so, up from there, and from the same
    /// base: [`Tested`].
    fn allowed(&mut self, user: bool, addr: Addr) -> Place {
        let start = self.asm.position();
        let place = self.place(addr);
        // The code for the other way of an instruction is reached behind the test.
        if !self.is_open() || self.is_again() || self.tested.has(user, addr) {
            return place;
        }
        self.have_saved();
        self.asm.lea(Width::B64, RAX, place.at);
        if user {
            let end = offset_of!(Vcpu, private) + offset_of!(Private, low_end);
            self.asm.alu(Width::B64, Alu::Cmp, RAX, Mem::state(end));
            self.by_hand_if(Cc::Ae, Some(start));
        } else {
            // As signed numbers the high half is below 0. From its last page on they may go round to 0.
            self.asm.alu_imm(Width::B64, Alu::Cmp, RAX, -Tested::REACH);
            self.by_hand_if(Cc::Ge, None);
        }
        self.tested.add(user, addr);
        place
    }

    fn load(&mut self, w: Width, fill: Fill, rt: Reg, at: Mem) {
        // Into ZR it is still an access.
        let to = self.dest(rt, RAX);
        self.filled(w, fill, to, at);
        self.write(rt, to);
    }

    fn filled(&mut self, w: Width, fill: Fill, to: Gpr, at: Mem) {
        match fill {
            Fill::Zero => self.asm.zero_extend(w, to, at),
            Fill::Sign32 => self.asm.sign_extend(Width::B32, w, to, at),
            Fill::Sign64 => self.asm.sign_extend(Width::B64, w, to, at),
        }
    }

    fn store(&mut self, w: Width, at: Mem, rt: Reg) {
        if rt == Reg::ZR {
            return self.asm.store_imm(w, at, 0);
        }
        let from = self.read(rt, RAX);
        self.asm.store(w, at, from);
    }

    /// Whether to load the 16 bytes of a pair in one access. At a multiple of 16 it has to be one, as
    /// nobody may see half of a store (docs/interfaces.md, rule 9). But such a load waits for the caches
    /// if a half of it was just stored, some 20 cycles, where two accesses get it from the store at once.
    /// So it is two at the other addresses, and on the stack, as the stores it reads were.
    ///
    /// Bases are mostly multiples of 16: then the offset says which it is, and the other way is a jump
    /// away. Code that is made as the program runs has its addresses in its instructions, half of them no
    /// such multiples, and there is nothing to test. Overwrites EFLAGS.
    pub(crate) fn loads_whole(&mut self, base: Reg, off: i32, at: Mem) -> bool {
        if is_stack(base) {
            return false;
        }
        if let Some((value, since)) = self.constant_before(base) {
            // As for a MOVK: whoever comes in here may have another base.
            self.count_on_since(since);
            return value.wrapping_add_signed(off.into()) & 8 == 0;
        }
        let whole = at.disp & 8 == 0;
        if self.is_again() {
            return !whole;
        }
        self.asm.test_imm(Width::B32, at.base, 8);
        self.again_if(Cc::Ne);
        whole
    }

    /// Two registers of 64 bits.
    fn load_pair(&mut self, whole: bool, stored: [bool; 2], rt: Reg, rt2: Reg, place: Place) {
        let at = place.at;
        // Each half goes straight into its register's home. The second access may fault behind the first, and then the instruction starts
        // again with the first register changed, as ARM allows. So the address, and the new base, may not be made of what is changed.
        let made_of =
            |home: Gpr| at.base == home || at.index.is_some_and(|(index, _)| index == home);
        let [first, second] = [(rt, RAX), (rt2, RDX)].map(|(register, scratch)| {
            let to = self.dest(register, scratch);
            if made_of(to) || rt == rt2 {
                scratch
            } else {
                to
            }
        });
        if !whole {
            self.asm.mov(Width::B64, first, at);
            self.asm.mov(Width::B64, second, above(at, 8));
            self.write(rt2, second);
            return self.write(rt, first);
        }
        let [both, ..] = self.plan.vector_scratch().map(Xmm);
        // The new base is made of what `rcx` holds.
        let has_room = place.back.is_none() || at.base != RCX;
        let soon = [(rt, stored[0]), (rt2, stored[1])]
            .map(|(register, stored)| has_room && (stored || self.leads_on(register)));
        self.asm.vector_load_all(both, at);
        // The one access says what the halves are (docs/interfaces.md, rule 9). But out of a vector register they come some 5
        // cycles later than by a load of their own.
        let mut differs = [None; 2];
        for (n, to) in [first, second].into_iter().enumerate() {
            if soon[n] {
                self.asm.mov(Width::B64, to, above(at, 8 * n as i32));
            }
        }
        for (n, to) in [first, second].into_iter().enumerate() {
            let its = if soon[n] { RCX } else { to };
            if n == 0 {
                self.asm.low_half(its, both);
            } else {
                self.asm.high_half(its, both);
            }
            if soon[n] {
                self.asm.alu(Width::B64, Alu::Cmp, RCX, to);
                differs[n] = Some(self.asm.jump_if(Cc::Ne));
            }
        }
        let back = self.asm.position();
        let changed = self.asm.changed().is_some();
        for jump in differs.into_iter().flatten() {
            self.leave(jump, Away::Whole(back, [first, second]), changed);
        }
        self.write(rt2, second);
        self.write(rt, first);
    }

    /// Which half of a pair one of the next instructions stores, from the same base. Memory is given out so:
    /// where the free part begins and where it ends are loaded, and a new beginning is stored. The next to
    /// ask loads the pair before that store is in the cache, and only a load of the half alone gets it.
    fn half_stored_soon(&self, base: Reg, off: i32, loaded: [Reg; 2]) -> [bool; 2] {
        const NEXT: usize = 12;
        let none = [false; 2];
        if loaded.contains(&base) {
            return none;
        }
        let (steps, here) = (self.steps(), self.here());
        for (step, before) in steps[here + 1..].iter().zip(&steps[here..]).take(NEXT) {
            if !before.next || step.word != before.word + 1 {
                return none;
            }
            if let Inst::Store {
                size: Size::D,
                addr: Addr::Imm { rn, wb, off: at },
                ..
            } = step.inst
                && rn == base
            {
                let at = if wb == Wb::Post { 0 } else { at };
                if [off, off + 8].contains(&at) {
                    return [at == off, at != off];
                }
            }
            if step.defs.x >> base.0 & 1 != 0 {
                return none;
            }
        }
        none
    }

    /// Whether an address of one of the next instructions, or where a branch goes, is made of what is loaded into this register here.
    /// It looks no further than some instructions in a row: what comes later does not wait for the load.
    fn leads_on(&self, register: Reg) -> bool {
        const NEXT: usize = 12;
        let bit = |register: Reg| 1_u32.checked_shl(register.0.into()).unwrap_or(0);
        let mut made = bit(register);
        let (steps, here) = (self.steps(), self.here());
        for (step, before) in steps[here + 1..].iter().zip(&steps[here..]).take(NEXT) {
            if made == 0 || !before.next || step.word != before.word + 1 {
                return false;
            }
            let address = match step.inst {
                Inst::BranchReg { rn, .. } => bit(rn),
                Inst::Load {
                    addr: Addr::Reg { rn, rm, .. },
                    ..
                } => bit(rn) | bit(rm),
                _ => base(&step.inst).map_or(0, bit),
            };
            if address & made != 0 {
                return true;
            }
            if step.uses.x & made == 0 {
                made &= !step.defs.x;
            } else if address == 0 {
                made |= step.defs.x;
            }
        }
        false
    }

    fn store_pair(&mut self, stack: bool, rt: Reg, rt2: Reg, at: Mem) {
        let [both, ..] = self.plan.vector_scratch().map(Xmm);
        if [rt, rt2] == [Reg::ZR; 2] {
            // The CPU has the first done as it names registers.
            self.asm.vector(VXORPS, both, both, both);
            return self.asm.vector_store_all(at, both);
        }
        if stack {
            self.store(Width::B64, at, rt);
            return self.store(Width::B64, above(at, 8), rt2);
        }
        let first = self.operand(rt, RAX);
        self.asm.low_from(both, first);
        if rt2 != Reg::ZR {
            let second = self.operand(rt2, RAX);
            self.asm.insert_high(both, second);
        }
        self.asm.vector_store_all(at, both);
    }

    /// Two registers of 32 bits, in one access of 8 bytes.
    fn load_words(&mut self, fill: Fill, rt: Reg, rt2: Reg, at: Mem) {
        self.asm.mov(Width::B64, RAX, at);
        self.write_words(fill, rt, rt2);
    }

    /// The two registers = the halves of `rax`.
    pub(crate) fn write_words(&mut self, fill: Fill, rt: Reg, rt2: Reg) {
        self.asm.rorx(Width::B64, RDX, RAX, 32);
        for (register, half) in [(rt, RAX), (rt2, RDX)] {
            let to = self.dest(register, half);
            if fill == Fill::Zero {
                self.asm.mov(Width::B32, to, half);
            } else {
                self.asm.sign_extend(Width::B64, Width::B32, to, half);
            }
            self.write(register, to);
        }
    }

    fn store_words(&mut self, rt: Reg, rt2: Reg, at: Mem) {
        if rt == Reg::ZR && rt2 == Reg::ZR {
            return self.asm.store_imm(Width::B64, at, 0);
        }
        // The address is in `rcx` at most, as a pair has no index.
        self.copy(Width::B32, RAX, rt2);
        self.asm.rorx(Width::B64, RAX, RAX, 32);
        if rt != Reg::ZR {
            self.copy(Width::B32, RDX, rt);
            self.asm.lea(Width::B64, RAX, Mem::indexed(RAX, RDX, 0, 0));
        }
        self.asm.store(Width::B64, at, RAX);
    }
}

/// Whether pairs from this base are two accesses.
pub(crate) fn is_stack(base: Reg) -> bool {
    matches!(base, Reg::SP | Reg(29))
}

pub(crate) fn above(at: Mem, by: i32) -> Mem {
    Mem {
        disp: at.disp + by,
        ..at
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use a64::decode;

    use super::*;

    /// Which of the accesses of a straight run need no test.
    fn known(words: &[u32]) -> Vec<bool> {
        let mut tested = Tested::default();
        let mut known = Vec::new();
        for inst in words.iter().map(|&word| decode(word)) {
            let access = match inst {
                Inst::Load { user, addr, .. } | Inst::Store { user, addr, .. } => {
                    Some((user, addr))
                }
                Inst::LoadPair { rn, wb, off, .. } | Inst::StorePair { rn, wb, off, .. } => {
                    Some((false, Addr::Imm { rn, wb, off }))
                }
                _ => None,
            };
            if let Some((user, addr)) = access {
                known.push(tested.has(user, addr));
                if !tested.has(user, addr) {
                    tested.add(user, addr);
                }
            }
            tested.pass(&inst, inst.defs().x);
        }
        known
    }

    #[test]
    fn one_test_of_an_address_does_for_those_that_follow_it() {
        const LDP_POST: u32 = 0xa8c1_1023; // ldp x3, x4, [x1], #16
        const STTR: u32 = 0xf800_0803; // sttr x3, [x0]
        const STTR_8: u32 = 0xf800_8804; // sttr x4, [x0, #8]
        const ADD_16: u32 = 0x9100_4000; // add x0, x0, #16
        const SUB_16: u32 = 0xd100_4000; // sub x0, x0, #16
        const ADD_4080: u32 = 0x913f_c000; // add x0, x0, #4080
        const LDR: u32 = 0xf940_0003; // ldr x3, [x0]
        const LDR_X0: u32 = 0xf840_8400; // ldr x0, [x0], #8, whichever is written
        const LDR_INDEX: u32 = 0xf862_6803; // ldr x3, [x0, x2]
        // As Linux copies.
        let round = [LDP_POST, STTR, STTR_8, ADD_16];
        let rounds = known(&round.repeat(4));
        assert_eq!(rounds[..3], [false, false, true]);
        assert!(rounds[3..].iter().all(|&known| known));
        // Not before the address, as that may be in the other half, nor far behind it.
        assert_eq!(known(&[STTR_8, STTR]), [false, false]);
        assert_eq!(known(&[STTR, SUB_16, STTR]), [false, false]);
        assert_eq!(known(&[STTR, ADD_4080, STTR, STTR_8]), [false, true, false]);
        assert_eq!(known(&[STTR, ADD_4080, ADD_16, STTR]), [false, false]);
        // Each kind has tests of its own, and a base that is loaded is another one.
        assert_eq!(known(&[STTR, LDR, STTR, LDR]), [false, false, true, true]);
        assert_eq!(known(&[STTR, LDR_X0, STTR]), [false, false, false]);
        assert_eq!(known(&[LDR_INDEX, LDR_INDEX]), [false, false]);
    }
}
