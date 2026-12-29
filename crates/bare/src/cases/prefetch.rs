//! Reads from anywhere in 512 MiB, each only when the one before is there, but asked for by PRFM eight reads ahead: as programs do
//! that know the next address and whose CPU can't guess it. A compressor goes through its hash table so, and a collector of garbage
//! through what is to be looked at. Beside it the same without the PRFM.
use bare::FAR;

use crate::cases::common::{DATA, END, PAGE, Program, RUN, TEXT, frame_of, run_el0};
use crate::cases::measure;
use crate::mmu::{Granule, climb};

const LOADS: u64 = 1 << 16;
const BYTES: u64 = 512 << 20;

/// `nop` in place of the PRFM.
const NOTHING: u32 = 0xd503_201f;
/// `prfm pldl1keep, [x1, x6]`
const ASK: u32 = 0xf8a6_6820;

/// Reads `x0` times from the 512 MiB at `x1`, which are all zero: where the product of the number of the read and a constant leads.
const fn read(ahead: u32) -> [u32; 19] {
    [
        0xd28f_82a7, // mov x7, #0x7c15
        0xf2af_e947, // movk x7, #0x7f4a, lsl #16
        0xf2cf_3727, // movk x7, #0x79b9, lsl #32
        0xf2f3_c6e7, // movk x7, #0x9e37, lsl #48
        0xd280_0004, // mov x4, #0
        0xd100_2006, // sub x6, x0, #8
        0x9b07_7cc6, // mul x6, x6, x7
        0xd363_fcc6, // lsr x6, x6, #35
        0x927d_64c6, // and x6, x6, #0x1ffffff8
        ahead,
        0x9b07_7c03, // mul x3, x0, x7
        0xd363_fc63, // lsr x3, x3, #35
        0x927d_6463, // and x3, x3, #0x1ffffff8
        0x8b04_0063, // add x3, x3, x4
        0xf863_6824, // ldr x4, [x1, x3]
        0xf100_0400, // subs x0, x0, #1
        0x54ff_fea1, // b.ne, the sub
        END,
        0,
    ]
}

/// Writes to each 4 KiB of the `x0` from `x1` on. Before that a host may have one page of zeros for all.
const WRITE: [u32; 6] = [
    0xf900_003f, // str xzr, [x1]
    0x9140_0421, // add x1, x1, #4096
    0xf100_0400, // subs x0, x0, #1
    0x54ff_ffa1, // b.ne, the first one
    END,
    0,
];

pub(crate) fn run() -> ! {
    climb(Granule::K16, main)
}

extern "C" fn main() {
    let program = Program::new(1);
    let [write, ask, plain] = [TEXT, TEXT + PAGE, TEXT + 2 * PAGE];
    program.code(write, frame_of(0, &WRITE));
    program.code(ask, frame_of(0, &read(ASK)));
    program.code(plain, frame_of(0, &read(NOTHING)));
    for n in 0..BYTES / RUN {
        program.block(DATA + n * RUN, FAR + n * RUN);
    }
    program.go_first();
    run_el0(write, BYTES / 4096, DATA);
    for (name, at) in [("asked for before", ask), ("not asked for", plain)] {
        measure(name, LOADS, || {
            run_el0(at, LOADS, DATA);
        });
    }
}
