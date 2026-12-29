//! What an access to memory may end in, and the registers that say how an address is translated. `mmu` finds out which.

/// The registers as the ARM system wrote them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Registers {
    pub sctlr: u64,
    pub tcr: u64,
    pub ttbr0: u64,
    pub ttbr1: u64,
    pub mair: u64,
    /// The width of physical addresses that the CPU's ID register gives.
    pub pa_bits: u32,
    /// The high half may have 48 bits of address, as the low one may: a [wide](crate::wide) machine.
    pub wide: bool,
}

/// What is asked of a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    Fetch,
}

/// A level of the tables, 0 to 3, as fault codes give it.
pub type Level = u8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// The address leads outside of physical memory's width.
    AddressSize,
    /// There is no mapping.
    Translation,
    /// The mapping's access flag is clear.
    AccessFlag,
    /// The mapping doesn't allow it.
    Permission,
    /// A table lies where there is no memory.
    External,
}

/// Why an access does not go through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    pub reason: Reason,
    pub level: Level,
}

impl Fault {
    /// The fault status code of ESR_EL1 and PAR_EL1.
    pub fn status(self) -> u8 {
        let kind = match self.reason {
            Reason::AddressSize => 0b00_0000,
            Reason::Translation => 0b00_0100,
            Reason::AccessFlag => 0b00_1000,
            Reason::Permission => 0b00_1100,
            Reason::External => 0b01_0100,
        };
        kind | self.level
    }
}

/// What a mapping allows, both levels at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attributes {
    /// EL0 may read it. EL1 always may.
    pub user: bool,
    /// Those who may read it may also write it.
    pub write: bool,
    pub run_user: bool,
    pub run_kernel: bool,
    /// The same in every address space.
    pub global: bool,
    /// Mapped as a device's memory.
    pub device: bool,
    /// The memory attribute's byte of MAIR, and the shareability bits, as PAR_EL1 returns them.
    pub memory: u8,
    pub shareability: u8,
}

/// A mapping: `1 << bits` bytes at `va` are those at `pa`, both multiples of that size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leaf {
    pub va: u64,
    pub pa: u64,
    pub bits: u32,
    pub level: Level,
    pub allows: Attributes,
}

impl Leaf {
    /// The physical address that `va` is at.
    pub fn at(&self, va: u64) -> u64 {
        self.pa | va & ((1 << self.bits) - 1)
    }

    /// Whether EL0 (`user`) or EL1 may do this. `pan` keeps EL1's data accesses off what EL0 may
    /// touch.
    ///
    /// # Errors
    /// The permission fault it raises instead.
    pub fn check(&self, access: Access, user: bool, pan: bool) -> Result<(), Fault> {
        let a = &self.allows;
        let allowed = match (access, user) {
            (Access::Read, true) => a.user,
            (Access::Write, true) => a.user && a.write,
            (Access::Fetch, true) => a.run_user,
            (Access::Read, false) => !(pan && a.user),
            (Access::Write, false) => a.write && !(pan && a.user),
            (Access::Fetch, false) => a.run_kernel,
        };
        if allowed {
            Ok(())
        } else {
            Err(Fault {
                reason: Reason::Permission,
                level: self.level,
            })
        }
    }
}
