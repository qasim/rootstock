//! What a thread needs to run translated code: the way in and out, a return stack, and the ways out
//! that code does not choose, a fault and an interruption.
//!
//! [`Thread::enter`] is a hot path.

mod context;
mod signals;
#[cfg(test)]
mod tests;
mod way;

use std::marker::PhantomData;
use std::mem;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use runtime::{Frame, Left};
use state::{Features, Plan, Vcpu};
use unit::Stub;

use crate::code::{self, Code};
use crate::memory::{Error, Mapping};
use context::upper_vectors;
use signals::Inside;
use way::Way;
pub(crate) use way::{LEFT, way_from_call, way_from_jump};

/// Bytes of a return stack: 4096 pairs. A push into the page below empties it.
const RETURNS: usize = 1 << 16;

/// Runs translated code on the thread that made it.
///
/// It keeps its own data in the last [`Thread::REGS`] of [`state::Private::regs`].
pub struct Thread {
    code: Code,
    returns: Mapping,
    selectors: [u64; 2],
    shared: Arc<Shared>,
    /// See [`Thread::interrupt_after`].
    interrupt_after: u32,
    /// See [`Thread::interrupt_at`].
    interrupt_at: Option<u64>,
    /// [`upper_vectors`], if units use them.
    upper: Option<usize>,
    /// The plan is a wide machine's, whose units add something to each address.
    is_wide: bool,
    /// The signals' stack, and the thread to interrupt, are the current thread's.
    this_thread_only: PhantomData<*const ()>,
}

/// Interrupts a [`Thread`] from any other one.
#[derive(Clone)]
pub struct Interrupter(Arc<Shared>);

struct Shared {
    /// Asked for, and not yet reported by [`Thread::enter`].
    interrupt: AtomicBool,
    /// Whom to send the signal, while there is a [`Thread`]: a `pthread_t`, which is a pointer in musl.
    thread: Mutex<Option<usize>>,
}

impl Interrupter {
    /// Makes [`Thread::enter`] return [`Left::Interrupted`]: the call that runs now, or else the next
    /// one. Several of these before that are one.
    pub fn interrupt(&self) {
        self.0.interrupt.store(true, Ordering::SeqCst);
        let thread = self.0.thread.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(thread) = *thread {
            signals::interrupt(thread as libc::pthread_t);
        }
    }
}

impl Thread {
    /// How many of a vCPU's [`state::Private::regs`] this takes, from the end.
    pub const REGS: usize = way::REGS;

    /// For the current thread and the units in `code`, which keep to `plan`.
    ///
    /// The first call in a process takes over SIGSEGV, SIGBUS, SIGTRAP, SIGFPE and SIGURG. What does not come
    /// from translated code still goes to who had them before.
    ///
    /// # Errors
    /// What the system says.
    ///
    /// # Panics
    /// If the plan has 32 vector registers, and this process has not.
    pub fn new(code: Code, plan: &Plan) -> Result<Thread, Error> {
        let upper = if plan.features.has(Features::AVX512) {
            let upper = upper_vectors();
            assert!(upper.is_some(), "a plan with 32 vector registers");
            upper
        } else {
            None
        };
        let returns = Mapping::guarded(RETURNS)?;
        let lookup = code.address(Stub::Lookup).unwrap_or_default();
        let empty = empty_returns(&returns) as *mut [u64; 2];
        // SAFETY: the last 16 bytes of the stack, which nobody uses yet. No instruction has address 1.
        unsafe { empty.write([1, lookup]) };
        signals::install()?;
        // SAFETY: it only asks who is running.
        let this = unsafe { libc::pthread_self() };
        Ok(Thread {
            code,
            returns,
            selectors: way::selectors(),
            shared: Arc::new(Shared {
                interrupt: AtomicBool::new(false),
                thread: Mutex::new(Some(this as usize)),
            }),
            interrupt_after: 0,
            interrupt_at: None,
            upper,
            is_wide: plan.wide,
            this_thread_only: PhantomData,
        })
    }

    #[must_use]
    pub fn interrupter(&self) -> Interrupter {
        Interrupter(Arc::clone(&self.shared))
    }

    /// Makes the next [`Thread::enter`] return [`Left::Interrupted`] once this many host instructions of
    /// units have run, unless it returns for another reason before. 0 is none.
    ///
    /// Until then the unit keeps all that it has in registers. It does not if the caller lets it run one
    /// instruction at a time, as a [`Frame`] has no room for the upper halves of `ymm`.
    pub fn interrupt_after(&mut self, instructions: u32) {
        self.interrupt_after = instructions;
    }

    /// How many of these were still to run when the last [`Thread::enter`] returned. What made it return
    /// counts as one.
    pub(crate) fn instructions_left(&self) -> u32 {
        self.interrupt_after
    }

    /// The same as [`Thread::interrupt_after`], for when it comes to this host instruction, after one at
    /// least.
    pub(crate) fn interrupt_at(&mut self, instruction: u64) {
        self.interrupt_at = Some(instruction);
    }

    /// [`runtime::Host::empty_returns`], for the one stack there is.
    #[must_use]
    pub fn empty_returns(&self) -> u64 {
        empty_returns(&self.returns)
    }

    /// [`runtime::Host::enter`]. It leaves [`Frame::v`] alone from `xmm16` on if the
    /// plan has 16 vector registers.
    ///
    /// # Safety
    ///
    /// That of [`runtime::Host::enter`]. All that the unit reads and writes beside the vCPU and the
    /// return stack is guest memory.
    pub unsafe fn enter(&mut self, vcpu: &mut Vcpu, frame: &mut Frame) -> Left {
        let state = way::state(vcpu);
        frame.gpr[usize::from(state::host::STATE)] = state as u64;
        if self.is_wide {
            // The program's addresses are this process's.
            frame.gpr[usize::from(state::host::ADDED)] = 0;
        }
        let until = mem::take(&mut self.interrupt_at);
        let traps = match mem::take(&mut self.interrupt_after) {
            _ if until.is_some() => {
                frame.eflags |= Frame::TRAP;
                u32::MAX
            }
            _ if frame.eflags & Frame::TRAP != 0 => 1,
            0 => 0,
            count => {
                frame.eflags |= Frame::TRAP;
                count
            }
        };
        // SAFETY: the vCPU is borrowed for the whole of this call.
        let way = unsafe { Way::prepare(state, frame, self.selectors, self.upper.is_some()) };
        let inside = Inside::new(self, way, traps, until);
        inside.publish();
        // An interruption that comes later finds `inside`, and turns the thread back on its way in.
        if !self.shared.interrupt.load(Ordering::SeqCst) {
            // SAFETY: `prepare` was just called, and the rest is the caller's word.
            unsafe { way::enter(state) };
        }
        Inside::withdraw();
        // SAFETY: `prepare` filled it, and nobody uses it now.
        let number = unsafe { (*way).left } as u32;
        let left = match (inside.left.get(), code::stub(number)) {
            (Some(left), _) => left,
            (None, Some(stub)) => Left::Stub(stub),
            // It never got in, and the frame is as it was.
            (None, None) => Left::Interrupted,
        };
        if left == Left::Interrupted {
            self.shared.interrupt.store(false, Ordering::SeqCst);
        }
        if until.is_none() {
            self.interrupt_after = inside.traps.get().saturating_sub(1);
        }
        frame.eflags &= !Frame::TRAP;
        left
    }
}

impl Drop for Thread {
    fn drop(&mut self) {
        let thread = &self.shared.thread;
        *thread.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// The last pair of the stack.
fn empty_returns(returns: &Mapping) -> u64 {
    returns.inside().end - 16
}
