//! The translator as the runtime asks for it.

use a64::{Addr, Extend, Inst, Reg, Wb, decode};
use runtime::{Hints, Host, Peek, Reach, Translate, Undone};
use state::{Cpu, Plan, Vcpu};
use unit::{Ctx, Unit};
use xlate::{MadeBy, Maker, base, cleans_address, goes_on, learns};

use crate::{memory, soft};

/// Translates for one machine's plan.
#[derive(Clone, Debug)]
pub struct Translator(Maker);

impl Translator {
    #[must_use]
    pub fn new(plan: Plan) -> Translator {
        Translator(Maker::new(plan))
    }

    /// What its units depend on.
    #[must_use]
    pub fn made_by(&self) -> MadeBy {
        self.0.made_by()
    }
}

impl Translate for Translator {
    fn translate(
        &mut self,
        words: &[u32],
        entry: u32,
        ctx: Ctx,
        hints: &Hints<'_>,
        peek: &mut dyn Peek,
        out: &mut Unit,
    ) -> bool {
        self.0.make(words, entry, ctx, hints, peek, out);
        true
    }

    fn goes_on(&self, word: u32, ctx: Ctx) -> bool {
        goes_on(word, ctx)
    }

    fn learns(&self, word: u32) -> bool {
        learns(word)
    }

    fn operate(&mut self, number: u16, cpu: &mut Cpu, word: u32) {
        let done = soft::operate(cpu, number, word);
        assert!(
            done,
            "a unit asks for Op({number}) of {word:#010x}, which is not there"
        );
    }

    fn access(
        &mut self,
        number: u16,
        vcpu: &mut Vcpu,
        word: u32,
        host: &mut dyn Host,
    ) -> Result<(), Undone> {
        if number == 0 {
            memory::access(vcpu, word, host)
        } else {
            Err(Undone::Unknown)
        }
    }

    fn reach(&mut self, vcpu: &Vcpu, word: u32) -> Option<Reach> {
        reach(vcpu, &decode(word))
    }
}

/// [`Translate::reach`], for whoever has the instruction and no translator at hand.
#[must_use]
pub fn reach(vcpu: &Vcpu, inst: &Inst) -> Option<Reach> {
    if let Inst::Sys { op, rt } = *inst
        && cleans_address(op)
    {
        // Its code reads a byte there.
        return Some(Reach {
            va: register(&vcpu.cpu, rt),
            bytes: 1,
            read: true,
            write: false,
            user: false,
        });
    }
    let access = inst.access()?;
    Some(Reach {
        va: match *inst {
            Inst::LoadLit { off, .. } | Inst::VLoadLit { off, .. } => {
                vcpu.cpu.pc.wrapping_add_signed(off.into())
            }
            _ => address(&vcpu.cpu, inst)?,
        },
        bytes: access.bytes.into(),
        read: access.load,
        write: access.store,
        user: access.user,
    })
}

pub(crate) fn register(cpu: &Cpu, register: Reg) -> u64 {
    match register {
        Reg::SP => cpu.sp,
        _ => cpu.x.get(usize::from(register.0)).copied().unwrap_or(0),
    }
}

/// The register of an address as it is added.
pub(crate) const fn extended(index: u64, extend: Extend) -> u64 {
    match extend {
        Extend::Uxtw => index & 0xffff_ffff,
        Extend::Sxtw => index as i32 as u64,
        _ => index,
    }
}

/// The first address that an instruction accesses. `None`: it is not one that takes it from a register.
pub(crate) fn address(cpu: &Cpu, inst: &Inst) -> Option<u64> {
    let based = |rn: Reg, wb: Wb, off: i32| {
        let off = if wb == Wb::Post { 0 } else { off };
        register(cpu, rn).wrapping_add_signed(off.into())
    };
    Some(match *inst {
        Inst::Load { addr, .. }
        | Inst::Store { addr, .. }
        | Inst::VLoad { addr, .. }
        | Inst::VStore { addr, .. } => match addr {
            Addr::Imm { rn, wb, off } => based(rn, wb, off),
            Addr::Reg { rn, rm, ext, shift } => {
                let index = extended(register(cpu, rm), ext);
                register(cpu, rn).wrapping_add(index << shift)
            }
        },
        Inst::LoadPair { rn, wb, off, .. }
        | Inst::StorePair { rn, wb, off, .. }
        | Inst::VLoadPair { rn, wb, off, .. }
        | Inst::VStorePair { rn, wb, off, .. }
        | Inst::LoadAuth { rn, wb, off, .. } => based(rn, wb, off),
        _ => register(cpu, base(inst)?),
    })
}
