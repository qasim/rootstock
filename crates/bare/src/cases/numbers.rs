//! What a JavaScript engine does to see if a number is an integer of 32 bits: it converts it, or rounds it to one, and compares. Most
//! numbers are none, and some that programs have often are out of reach: times in milliseconds, infinity, no number at all. A loop does one
//! such instruction and nothing else, with a number that is in reach and with others. Then the same for 4 at once, as programs for images
//! do it, and to numbers of 16 bits; and the other way, from an integer without a sign; and how compilers count the ones of an integer.
use core::arch::asm;

use crate::cases::{Samples, now};
use crate::mmu::{Granule, climb};

const TIMES: u64 = 4096;

pub(crate) fn run() -> ! {
    climb(Granule::K16, main)
}

macro_rules! part {
    ($name:expr, $number:expr, $code:literal) => {{
        let number: f64 = $number;
        let round = || {
            // SAFETY: the code changes these registers alone, and this program doesn't use those of floating point otherwise.
            unsafe {
                asm!(".arch_extension fp", ".arch_extension simd", "fmov d1, {number}", "fcvt s2, d1", "dup v3.4s, v2.s[0]", ".balign 64", "2:", $code,
                    "subs {n}, {n}, #1", "b.ne 2b", ".arch_extension nosimd", ".arch_extension nofp",
                    number = in(reg) number.to_bits(), n = inout(reg) TIMES => _, out("x4") _, out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    options(nostack))
            }
        };
        (0..64).for_each(|_| round());
        let mut samples = Samples::begin($name);
        while !samples.is_full() {
            let since = now();
            (0..4).for_each(|_| round());
            samples.add(now() - since, 4 * TIMES);
        }
        samples.tell();
    }};
}

const TIME: f64 = 1_800_000_000_000.25;

extern "C" fn main() {
    // Floating point for both levels.
    set!("cpacr_el1", 3 << 20);
    part!("FCVTZS of 3.5", 3.5, "fcvtzs w4, d1");
    part!("FCVTZS of a time", TIME, "fcvtzs w4, d1");
    part!("FCVTZS of no number", f64::NAN, "fcvtzs w4, d1");
    part!("FCVTNS of a time", TIME, "fcvtns w4, d1");
    part!("FCVTZU of a time", TIME, "fcvtzu w4, d1");
    // By their words, as an assembler wants to be told of a CPU that has them.
    part!("FRINT32Z of 3.5", 3.5, ".inst 0x1e684020");
    part!("FRINT32Z of a time", TIME, ".inst 0x1e684020");
    part!("FRINT32Z of no number", f64::NAN, ".inst 0x1e684020");
    part!("FRINT32X of a time", TIME, ".inst 0x1e68c020");
    part!("FRINT64Z of a time", TIME, ".inst 0x1e694020");
    part!("FRINT64Z of infinity", f64::INFINITY, ".inst 0x1e694020");
    part!("FRINT32Z of a time as a single", TIME, ".inst 0x1e284040");
    part!("4 at once: FCVTZS of 3.5", 3.5, "fcvtzs v0.4s, v3.4s");
    part!("4 at once: FCVTZU of 3.5", 3.5, "fcvtzu v0.4s, v3.4s");
    part!("4 at once: FCVTZU of -3.5", -3.5, "fcvtzu v0.4s, v3.4s");
    part!("4 at once: FCVTNU of 3.5", 3.5, "fcvtnu v0.4s, v3.4s");
    part!("4 at once: FCVTNU of -3.5", -3.5, "fcvtnu v0.4s, v3.4s");
    part!(
        "4 at once: FCVTZS of 3.5 with 15 bits behind the point",
        3.5,
        "fcvtzs v0.4s, v3.4s, #15"
    );
    part!(
        "4 at once: FCVTZU of 3.5 with 15 bits behind the point",
        3.5,
        "fcvtzu v0.4s, v3.4s, #15"
    );
    part!("UCVTF of 64 bits", TIME, "ucvtf d0, {number}");
    part!(
        "UCVTF of 64 bits after UBFX",
        TIME,
        "ubfx x4, {number}, #3, #50\n ucvtf d0, x4"
    );
    part!(
        "the ones of 64 bits",
        TIME,
        "fmov d0, {number}\n cnt v0.8b, v0.8b\n addv b0, v0.8b\n fmov w4, s0"
    );
    part!("BFCVT of 3.51", 3.51, ".inst 0x1e634040");
    part!("4 at once: BFCVTN of 3.51", 3.51, ".inst 0x0ea16860");
}
