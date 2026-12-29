//! Where a wide machine, whose kernel has 48 bits of address in each half, has its addresses in x86's one space of 48 bits
//! (docs/interfaces.md, section 8).

/// What is added to an address for the CPU, by accesses with the rights of EL0 and of EL1.
pub const EL0: u64 = u64::MAX << 47;
pub const EL1: u64 = (1 << 47) + SHIFT;
/// By so much the kernel's half begins higher than a program's.
pub const SHIFT: u64 = 1 << 40;
/// A part is 2^39 bytes: what one entry of x86's top table is for.
pub const PART: u8 = 39;

/// An address's number is its bits from here on, 8 of them: it says which TiB of its half that is.
pub const NUMBER: u8 = 40;
/// The number of all addresses in the monitor's part, `abi::WIDE_SLOT`, of the low half and of the high one.
pub const USERS_NUMBER: u8 = 150;
pub const KERNELS_NUMBER: u8 = 149;

/// Where the CPU has an ARM address, if it has it at all. The low half is where EL0's accesses find it.
#[must_use]
pub const fn to_x86(va: u64) -> Option<u64> {
    if va >> 48 == 0 {
        Some(va.wrapping_add(EL0))
    } else if va >= HIGH && va < SHIFT.wrapping_neg() {
        Some(va.wrapping_add(EL1))
    } else {
        None
    }
}

/// The start of the high half.
pub const HIGH: u64 = u64::MAX << 48;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_half_has_all_of_x86s_addresses_but_for_the_kernels_last() {
        assert_eq!(to_x86(0), Some(0xffff_8000_0000_0000));
        assert_eq!(to_x86((1 << 47) - 1), Some(u64::MAX));
        assert_eq!(to_x86(1 << 47), Some(0));
        assert_eq!(to_x86((1 << 48) - 1), Some(0x7fff_ffff_ffff));
        assert_eq!(to_x86(1 << 48), None);
        assert_eq!(to_x86(HIGH - 1), None);
        assert_eq!(to_x86(HIGH), Some(0xffff_8100_0000_0000));
        assert_eq!(to_x86(u64::MAX - SHIFT), Some(0x7fff_ffff_ffff));
        assert_eq!(to_x86(SHIFT.wrapping_neg()), None);
        assert_eq!(to_x86(u64::MAX), None);
    }
}
