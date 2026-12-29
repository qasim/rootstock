//! x86's three instructions for SHA-512, done by a signal's handler where the CPU doesn't have them: few have, and what is
//! translated for those is tested on every machine so. Each does what its operation in Intel's manual says.

use std::arch::x86_64::__cpuid_count;
use std::mem::{offset_of, zeroed};
use std::ptr;
use std::sync::Once;

use libc::{REG_RIP, SA_ONSTACK, SA_SIGINFO, SIGILL, c_int, c_void, siginfo_t, ucontext_t};

/// From here on the process has the instructions, if by hand.
pub(crate) fn have() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        assert_eq!(__cpuid_count(0xd, 2).ebx as usize, offset_of!(Saved, upper));
        let handler: unsafe extern "C" fn(c_int, *mut siginfo_t, *mut c_void) = handle;
        // SAFETY: plain numbers, for which zero is a value.
        let mut action: libc::sigaction = unsafe { zeroed() };
        action.sa_sigaction = handler as libc::sighandler_t;
        // `rsp` is no stack in translated code.
        action.sa_flags = SA_SIGINFO | SA_ONSTACK;
        // SAFETY: the mask is `action`'s own.
        unsafe { libc::sigfillset(&raw mut action.sa_mask) };
        // SAFETY: `handle` neither allocates nor locks.
        let done = unsafe { libc::sigaction(SIGILL, &raw const action, ptr::null_mut()) };
        assert_eq!(done, 0);
    });
}

/// The start of what XSAVE writes, as the system hands it to a handler.
#[repr(C, align(64))]
struct Saved {
    _before: [u64; 20],
    lower: [[u64; 2]; 16],
    _between: [u64; 12],
    /// Which parts were written. The others are all zero.
    written: u64,
    _header: [u64; 7],
    upper: [[u64; 2]; 16],
}

impl Saved {
    const UPPER: u64 = 1 << 2;

    fn read(&self, register: usize) -> [u64; 4] {
        let [a, b] = self.lower[register];
        let is_there = self.written & Saved::UPPER != 0;
        let [c, d] = if is_there {
            self.upper[register]
        } else {
            [0; 2]
        };
        [a, b, c, d]
    }

    fn write(&mut self, register: usize, [a, b, c, d]: [u64; 4]) {
        if self.written & Saved::UPPER == 0 {
            self.upper = [[0; 2]; 16];
            self.written |= Saved::UPPER;
        }
        self.lower[register] = [a, b];
        self.upper[register] = [c, d];
    }
}

unsafe extern "C" fn handle(_: c_int, _: *mut siginfo_t, context: *mut c_void) {
    /// All of them have so many bytes.
    const LENGTH: i64 = 5;
    // SAFETY: the system's own, for this handler alone to use until it returns.
    let machine = unsafe { &mut (*context.cast::<ucontext_t>()).uc_mcontext };
    let behind = (&raw const *machine)
        .cast::<*mut Saved>()
        .wrapping_add(machine.gregs.len());
    // SAFETY: the system puts the address behind the general registers.
    let saved = unsafe { behind.read() };
    // SAFETY: it is there, and nobody else's.
    let saved = unsafe { &mut *saved };
    let rip = &mut machine.gregs[REG_RIP as usize];
    // SAFETY: the CPU has read an instruction there, of no fewer bytes if it is one of these; and a unit doesn't end with one.
    let bytes = unsafe { (*rip as *const [u8; LENGTH as usize]).read() };
    if !operate(saved, bytes) {
        // Not ours: it ends the process as it does by itself, when the instruction runs again.
        // SAFETY: the default action.
        unsafe { libc::signal(SIGILL, libc::SIG_DFL) };
        return;
    }
    *rip += LENGTH;
}

/// Does the instruction, if it is one of the three.
fn operate(saved: &mut Saved, bytes: [u8; 5]) -> bool {
    let [0xc4, high, low, op, operands] = bytes else {
        return false;
    };
    // The map 0F38; W0, 256 bits, F2; and registers alone.
    if high & 0x1f != 2 || low & 0x87 != 0x07 || operands < 0xc0 {
        return false;
    }
    // All bits that a register's number has here are the other way round.
    let to = usize::from(operands >> 3 & 7 | (!high >> 7) << 3);
    let from = usize::from(operands & 7 | (!high >> 5 & 1) << 3);
    let first = usize::from(!low >> 3 & 15);
    let (d, s) = (saved.read(to), saved.read(from));
    let result = match op {
        0xcb => two_rounds(d, saved.read(first), [s[0], s[1]]),
        0xcc => {
            let next = [d[1], d[2], d[3], s[0]];
            [0, 1, 2, 3].map(|n| {
                let w: u64 = next[n];
                let sigma = w.rotate_right(1) ^ w.rotate_right(8) ^ w >> 7;
                d[n].wrapping_add(sigma)
            })
        }
        0xcd => {
            let sigma = |w: u64| w.rotate_right(19) ^ w.rotate_right(61) ^ w >> 6;
            let a = d[0].wrapping_add(sigma(s[2]));
            let b = d[1].wrapping_add(sigma(s[3]));
            let [c, d] = [(d[2], a), (d[3], b)].map(|(w, before)| w.wrapping_add(sigma(before)));
            [a, b, c, d]
        }
        _ => return false,
    };
    saved.write(to, result);
    true
}

fn two_rounds([h, g, d, c]: [u64; 4], [f, e, b, a]: [u64; 4], sums: [u64; 2]) -> [u64; 4] {
    let mut state = [a, b, c, d, e, f, g, h];
    for sum in sums {
        let [a, b, c, d, e, f, g, h] = state;
        let of_e = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
        let of_a = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
        let first = [e & f ^ !e & g, of_e, sum]
            .iter()
            .fold(h, |all, &more| all.wrapping_add(more));
        let second = of_a.wrapping_add(a & b ^ a & c ^ b & c);
        state = [
            first.wrapping_add(second),
            a,
            b,
            c,
            d.wrapping_add(first),
            e,
            f,
            g,
        ];
    }
    let [a, b, .., e, f, _, _] = state;
    [f, e, b, a]
}
