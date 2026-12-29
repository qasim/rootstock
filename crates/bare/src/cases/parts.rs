//! A program that has a page at every address below 2^48, all of them the same 2 MiB of memory, and asks for the same word all over: once in
//! each 512 GiB, and once in each MiB where the monitor is. All these are addresses that a program may have, so each read has to give
//! what is there. Then the kernel does the same in its half. It measures nothing.
//!
//! Its half has 48 bits of address, so only a machine for such kernels can run it.
use crate::cpu::{SVC, enter, user};
use crate::mmu::{
    Granule, HIGH, MEMORY, PXN, READ_ONLY, TABLE, USER, UXN, VALID, WIDE, climb, fresh, reach,
    settle, use_low,
};

const WORD: u64 = 0x5bd1_e995_0bad_cafe;
const PART: u64 = 1 << 39;
const BLOCK: u64 = 1 << 21;
/// Where the code is in each block, behind the words.
const CODE_AT: u64 = 1 << 20;
/// Where the monitor is, as docs/interfaces.md, section 8, has it: this part of a program's addresses and this one of the kernel's.
const PROGRAMS: u64 = 300;
const KERNELS: u64 = 298;
/// `ldr x5, [x0]`, `cmp x5, x4`, `cinc x3, x3, ne`, `add x0, x0, x2`, `subs x1, x1, #1`, `b.ne` to the first, `svc #0`
const READS: [u32; 7] = [
    0xf940_0005,
    0xeb04_00bf,
    0x9a83_0463,
    0x8b02_0000,
    0xf100_0421,
    0x54ff_ff61,
    0xd400_0001,
];
/// The same with `str x4, [x0]` before the first.
const WRITES: [u32; 8] = [
    0xf900_0004,
    0xf940_0005,
    0xeb04_00bf,
    0x9a83_0463,
    0x8b02_0000,
    0xf100_0421,
    0x54ff_ff41,
    0xd400_0001,
];

pub(crate) fn run() -> ! {
    climb(Granule::K4, main)
}

extern "C" fn main() {
    if !WIDE {
        say!("not tried: this kernel has not 48 bits of address");
        return;
    }
    let block = fresh(BLOCK >> 14);
    for at in (block..block + BLOCK).step_by(8) {
        // SAFETY: memory of ours.
        unsafe { reach::<u64>(at).write_volatile(WORD) };
    }
    let codes = [(CODE_AT, &READS[..]), (CODE_AT + 64, &WRITES[..])];
    for (at, code) in codes {
        for (n, word) in code.iter().enumerate() {
            // SAFETY: as above.
            unsafe { reach::<u32>(block + at + 4 * n as u64).write_volatile(*word) };
        }
    }
    maintain!("dc cvau", reach::<u8>(block + CODE_AT) as u64);
    maintain!("dc cvau", reach::<u8>(block + CODE_AT + 64) as u64);
    maintain!("ic ialluis");
    // Each table has 512 entries for the same.
    let table = |entry: u64| {
        let table = fresh(1);
        for n in 0..512 {
            // SAFETY: a table of ours.
            unsafe { reach::<u64>(table + 8 * n).write_volatile(entry) };
        }
        table
    };
    let second = table(block | MEMORY | USER | UXN);
    let first = table(second | VALID | TABLE);
    let root = table(first | VALID | TABLE);
    // The code by itself, in the first block, which is there for reading alone.
    let own = table(block | MEMORY | USER | UXN);
    // SAFETY: as above.
    unsafe { reach::<u64>(own).write_volatile(block | MEMORY | USER | READ_ONLY) };
    let above = table(own | VALID | TABLE);
    // SAFETY: as above.
    unsafe { reach::<u64>(root).write_volatile(above | VALID | TABLE) };
    settle();
    use_low(root);

    let ask = |code: u64, from: u64, count: u64, apart: u64| {
        let mut frame = user(code, from, count);
        frame.x[2] = apart;
        frame.x[4] = WORD;
        enter(&mut frame);
        if frame.class() != SVC {
            say!("esr {:08x} at address {:x}", frame.esr, frame.x[0]);
        }
        frame.x[3]
    };
    let wrong = ask(CODE_AT + 64, PART + BLOCK * 77 + 8, 511, PART);
    say!("one word written and read in each part but the first: {wrong} of 511 wrong");
    let words = PART >> 20;
    let wrong = ask(CODE_AT, PROGRAMS * PART + 0x3008, words, 1 << 20);
    say!("where the monitor is, a program: {wrong} of {words} words wrong");

    let second = table(block | MEMORY | PXN | UXN);
    let first = table(second | VALID | TABLE);
    let root = read!("ttbr1_el1") & 0xffff_ffff_f000;
    let start = HIGH + KERNELS * PART;
    // SAFETY: the kernel's own root, which has nothing there.
    unsafe { reach::<u64>(root + 8 * KERNELS).write_volatile(first | VALID | TABLE) };
    settle();
    let reads = (0..words).map(|n| start + 0x3008 + (n << 20));
    // SAFETY: the memory that is there from here on, for reading alone.
    let wrong = reads.filter(|&at| unsafe { (at as *const u64).read_volatile() } != WORD);
    let wrong = wrong.count();
    say!("where the monitor is, the kernel: {wrong} of {words} words wrong");
}
