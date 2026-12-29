//! A program calls its kernel, which copies nothing, or 16 bytes from the program and back, or 4 KiB from it or to it: by `LDTR` and `STTR`,
//! 64 bytes in a round, with PAN on. That is how a kernel reads and writes what a program gives it.
use core::arch::asm;

use crate::cases::{Samples, now};
use crate::cpu::{SVC, enter, user};
use crate::mmu::{Granule, MEMORY, READ_ONLY, Tables, USER, UXN, climb, fresh, reach, use_low};

const LOW: u64 = 0x10_0000_0000;
const PAGE: u64 = Granule::K16.page();
const CALLS: u64 = 1000;
const LEN: u64 = 4096;
/// `svc #0`, and back to it.
const CODE: [u32; 2] = [0xd400_0001, 0x17ff_ffff];
/// Of `SCTLR_EL1`: an exception leaves PAN as it is.
const SPAN: u64 = 1 << 23;

pub(crate) fn run() -> ! {
    climb(Granule::K16, main)
}

/// Copies a multiple of 64 bytes from the program at `from`.
#[inline(never)]
fn from_program(to: u64, from: u64, len: u64) {
    // SAFETY: `to` is memory of ours, and the program's page is there.
    unsafe {
        asm!(
            ".balign 64", "2:",
            "ldtr x9, [x1]", "ldtr x10, [x1, #8]", "ldtr x11, [x1, #16]", "ldtr x12, [x1, #24]",
            "ldtr x13, [x1, #32]", "ldtr x14, [x1, #40]", "ldtr x15, [x1, #48]", "ldtr x16, [x1, #56]",
            "add x1, x1, #64",
            "stp x9, x10, [x0]", "stp x11, x12, [x0, #16]", "stp x13, x14, [x0, #32]", "stp x15, x16, [x0, #48]",
            "add x0, x0, #64",
            "subs x2, x2, #64",
            "b.ne 2b",
            inout("x0") to => _, inout("x1") from => _, inout("x2") len => _, clobber_abi("C"),
        );
    }
}

/// The same to the program at `to`.
#[inline(never)]
fn to_program(to: u64, from: u64, len: u64) {
    // SAFETY: as above.
    unsafe {
        asm!(
            ".balign 64", "2:",
            "ldp x9, x10, [x1]", "ldp x11, x12, [x1, #16]", "ldp x13, x14, [x1, #32]", "ldp x15, x16, [x1, #48]",
            "add x1, x1, #64",
            "sttr x9, [x0]", "sttr x10, [x0, #8]", "sttr x11, [x0, #16]", "sttr x12, [x0, #24]",
            "sttr x13, [x0, #32]", "sttr x14, [x0, #40]", "sttr x15, [x0, #48]", "sttr x16, [x0, #56]",
            "add x0, x0, #64",
            "subs x2, x2, #64",
            "b.ne 2b",
            inout("x0") to => _, inout("x1") from => _, inout("x2") len => _, clobber_abi("C"),
        );
    }
}

/// 16 bytes from the program and 16 to it, as for a structure that names a time.
#[inline(never)]
fn a_little(at: u64) {
    // SAFETY: the program's page is there.
    unsafe {
        asm!("ldtr x9, [{at}]", "ldtr x10, [{at}, #8]", "add x9, x9, #1", "sttr x9, [{at}, #16]", "sttr x10, [{at}, #24]",
            at = in(reg) at, out("x9") _, out("x10") _);
    }
}

extern "C" fn main() {
    let tables = Tables::new(Granule::K16);
    let (code, data, own) = (fresh(1), fresh(1), reach::<u8>(fresh(1)) as u64);
    for (at, word) in (code..).step_by(4).zip(CODE) {
        // SAFETY: a page of ours.
        unsafe { reach::<u32>(at).write_volatile(word) };
    }
    maintain!("dc cvau", reach::<u8>(code) as u64);
    maintain!("ic ialluis");
    let theirs = LOW + PAGE;
    tables.map(LOW, 3, code, MEMORY | USER | READ_ONLY);
    tables.map(theirs, 3, data, MEMORY | USER | UXN);
    use_low(tables.root);
    set!("sctlr_el1", read!("sctlr_el1") & !SPAN);
    // `msr pan, #1`.
    // SAFETY: nothing here reaches a program's page but by the functions above.
    unsafe { asm!(".inst 0xd500419f", "isb") };

    let mut frame = user(LOW, 0, 0);
    let mut part = |name, copy: &dyn Fn()| {
        let mut calls = || {
            let since = now();
            for _ in 0..CALLS {
                enter(&mut frame);
                copy();
            }
            assert!(frame.class() == SVC, "the program did something else");
            now() - since
        };
        calls();
        let mut samples = Samples::begin(name);
        while !samples.is_full() {
            samples.add(calls(), CALLS);
        }
        samples.tell();
    };
    part("a call without a copy", &|| ());
    part("a call that copies 16 bytes each way", &|| a_little(theirs));
    part("a call that copies 4 KiB from the program", &|| {
        from_program(own, theirs, LEN)
    });
    part("a call that copies 4 KiB to it", &|| {
        to_program(theirs, own, LEN)
    });
}
