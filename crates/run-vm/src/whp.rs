//! The Windows Hypervisor Platform, as much of it as this machine uses: the numbers and layouts of its public
//! [documentation](https://learn.microsoft.com/en-us/virtualization/api/hypervisor-platform/hypervisor-platform).
//!
//! A program that uses it only starts where Windows has the feature of that name switched on: the library comes with it.
use crate::Error;
use crate::mov::Mov;
use crate::start::{BOOT, IMAGE, TABLES};
use std::ffi::c_void;
use std::mem::offset_of;
use std::ptr::null_mut;
use std::time::Duration;

type Handle = *mut c_void;

#[link(name = "WinHvPlatform", kind = "raw-dylib")]
unsafe extern "system" {
    fn WHvGetCapability(code: u32, to: *mut c_void, len: u32, written: *mut u32) -> i32;
    fn WHvCreatePartition(to: *mut Handle) -> i32;
    fn WHvSetupPartition(of: Handle) -> i32;
    fn WHvDeletePartition(of: Handle) -> i32;
    fn WHvSetPartitionProperty(of: Handle, code: u32, from: *const c_void, len: u32) -> i32;
    fn WHvMapGpaRange(of: Handle, from: *mut c_void, at: u64, len: u64, flags: u32) -> i32;
    fn WHvCreateVirtualProcessor(of: Handle, vcpu: u32, flags: u32) -> i32;
    fn WHvRunVirtualProcessor(of: Handle, vcpu: u32, to: *mut c_void, len: u32) -> i32;
    fn WHvCancelRunVirtualProcessor(of: Handle, vcpu: u32, flags: u32) -> i32;
    fn WHvGetVirtualProcessorRegisters(
        of: Handle,
        vcpu: u32,
        names: *const u32,
        count: u32,
        to: *mut Value,
    ) -> i32;
    fn WHvSetVirtualProcessorRegisters(
        of: Handle,
        vcpu: u32,
        names: *const u32,
        count: u32,
        from: *const Value,
    ) -> i32;
    fn WHvGetVirtualProcessorCounters(
        of: Handle,
        vcpu: u32,
        set: u32,
        to: *mut c_void,
        len: u32,
        written: *mut u32,
    ) -> i32;
    fn WHvRequestInterrupt(of: Handle, what: *const Interrupt, len: u32) -> i32;
}

/// What the platform can do, asked of the host.
const PRESENT: u32 = 0;
const CLOCK: u32 = 0x1004;
const APIC_CLOCK: u32 = 0x1005;
/// What a machine is to have, set before it is made.
const CPUID_RESULTS: u32 = 0x1004;
const APIC_MODE: u32 = 0x1005;
const CPUS: u32 = 0x1fff;
const X2APIC: u32 = 2;
const READ_WRITE_RUN: u32 = 7;

/// Registers by the platform's numbers; the first 16 are as x86-64 counts them.
pub(crate) const RSI: u32 = 6;
pub(crate) const RDI: u32 = 7;
pub(crate) const RIP: u32 = 0x10;
const RFLAGS: u32 = 0x11;
const ES: u32 = 0x12;
const CS: u32 = 0x13;
const GS: u32 = 0x17;
const LDTR: u32 = 0x18;
const TR: u32 = 0x19;
const CR0: u32 = 0x1c;
pub(crate) const CR2: u32 = 0x1d;
pub(crate) const CR3: u32 = 0x1e;
const CR4: u32 = 0x1f;
const EFER: u32 = 0x2001;
/// What a vCPU waits for before it runs.
const ACTIVITY: u32 = 0x8000_0005;

const EXIT_MEMORY: u32 = 1;
const EXIT_PORT: u32 = 2;
const EXIT_CANCELED: u32 = 0x2001;

/// A register's value, in the form that the platform wants.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
struct Value([u64; 2]);

/// An interrupt by the number of the vCPU's APIC, once for each request: all that has a number here is 0.
#[repr(C)]
struct Interrupt {
    kind: u64,
    to: u32,
    vector: u32,
}

/// The CPU's answer to `cpuid`.
#[repr(C)]
struct CpuidResult {
    leaf: u32,
    reserved: [u32; 3],
    registers: [u32; 4],
}

/// Why a vCPU came out, as the platform writes it: its state then, and for the two that we know what they are about.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Context {
    reason: u32,
    reserved: u32,
    state: u16,
    /// Of the instruction, in the low 4 bits. It isn't said for memory.
    len: u8,
    more: [u8; 5],
    cs: [u64; 2],
    rip: u64,
    rflags: u64,
    code_len: u8,
    pad: [u8; 3],
    code: [u8; 16],
    /// For a port: bit 0 for a write, and the size from bit 1 on. For memory: 1 in the low 2 bits is a write.
    access: u32,
    /// The port, in its low half, or where in the machine's memory.
    at: u64,
    /// RAX, for a port.
    value: u64,
    rest: [u64; 17],
}

/// An answer of the platform's, if it isn't a failure's.
fn check(what: &str, answer: i32) -> Result<(), Error> {
    if answer < 0 {
        Err(Error::new(format!("{what}: {answer:#x}")))
    } else {
        Ok(())
    }
}

fn capability(what: &str, code: u32) -> Result<u64, Error> {
    let (mut value, mut written) = (0u64, 0);
    // SAFETY: it writes no more than the 8 bytes that are there.
    let answer = unsafe { WHvGetCapability(code, (&raw mut value).cast(), 8, &raw mut written) };
    check(what, answer)?;
    Ok(value)
}

/// The rate of the time-stamp counter, by the platform.
pub(crate) fn tsc_hz() -> Result<u64, Error> {
    capability("the rate of the time-stamp counter", CLOCK)
}

/// The rate at which the timers of the vCPUs' APICs count, by the platform.
pub(crate) fn apic_hz() -> Result<u64, Error> {
    capability("the rate of the APICs' timers", APIC_CLOCK)
}

/// Why a vCPU came out.
pub(crate) enum Exit {
    /// It wrote 4 bytes to a port, and is behind that.
    Port(u16, u32),
    /// It touched another port, or one in another way.
    OtherPort(u16),
    /// It reads or writes where no memory is, and waits for [`Partition::done`].
    Device(u64, Mov),
    /// [`Partition::cancel`], or the platform for a reason of its own.
    Nothing,
    Other(String),
}

/// One machine.
pub(crate) struct Partition(Handle);
// SAFETY: it is a name, which the platform takes from any thread.
unsafe impl Send for Partition {}
// SAFETY: as above.
unsafe impl Sync for Partition {}

impl Partition {
    pub(crate) fn new(cpus: u32) -> Result<Partition, Error> {
        if capability("asking for the hypervisor", PRESENT)? as u32 == 0 {
            return Err(Error::new(
                "this Windows runs no hypervisor: virtualization is off in the PC's BIOS, or the feature is",
            ));
        }
        let mut handle = null_mut();
        // SAFETY: it writes the handle.
        check("WHvCreatePartition", unsafe {
            WHvCreatePartition(&raw mut handle)
        })?;
        let partition = Partition(handle);
        partition.set("the number of vCPUs", CPUS, &cpus)?;
        partition.set("the local APICs", APIC_MODE, &X2APIC)?;
        // The platform doesn't say that the time-stamp counter has a constant rate, though this is the CPU's own.
        const POWER: u32 = 0x8000_0007;
        let own = std::arch::x86_64::__cpuid_count(POWER, 0);
        let power = CpuidResult {
            leaf: POWER,
            reserved: [0; 3],
            registers: [own.eax, own.ebx, own.ecx, own.edx],
        };
        partition.set("a leaf of CPUID", CPUID_RESULTS, &power)?;
        // SAFETY: the handle is good until it is dropped.
        check("WHvSetupPartition", unsafe { WHvSetupPartition(handle) })?;
        Ok(partition)
    }

    /// `value` is what the documentation has for `code`.
    fn set<T>(&self, what: &str, code: u32, value: &T) -> Result<(), Error> {
        let len = size_of::<T>() as u32;
        // SAFETY: it reads that many bytes of a value of ours.
        let answer =
            unsafe { WHvSetPartitionProperty(self.0, code, (&raw const *value).cast(), len) };
        check(what, answer)
    }

    /// Puts our memory at `from` into the machine.
    ///
    /// # Safety
    /// The memory stays there while the machine lives.
    pub(crate) unsafe fn add_memory(&self, from: *mut u8, at: u64, len: u64) -> Result<(), Error> {
        // SAFETY: the caller's.
        let answer = unsafe { WHvMapGpaRange(self.0, from.cast(), at, len, READ_WRITE_RUN) };
        check("WHvMapGpaRange", answer)
    }

    /// Makes a vCPU with the registers that `abi` promises at the first instruction.
    pub(crate) fn add_cpu(&self, number: u32) -> Result<(), Error> {
        // SAFETY: the handle is good.
        let answer = unsafe { WHvCreateVirtualProcessor(self.0, number, 0) };
        check("WHvCreateVirtualProcessor", answer)?;
        // The base, and then its limit, selector and attributes.
        let segment = |selector: u64, attributes: u64, limit: u32| {
            [0, u64::from(limit) | selector << 32 | attributes << 48]
        };
        let flat = u32::MAX;
        let one = |value: u64| [value, 0];
        let mut all = vec![
            (CS, segment(8, 0xa09b, flat)),
            (LDTR, segment(0, 0x82, 0)),
            (TR, segment(0, 0x8b, 0x67)),
            (CR0, one(1 << 31 | 1 << 5 | 1 << 4 | 1)),
            (CR3, one(TABLES)),
            (CR4, one(1 << 10 | 1 << 9 | 1 << 5)),
            (EFER, one(1 << 11 | 1 << 10 | 1 << 8)),
            (RIP, one(IMAGE)),
            (RDI, one(BOOT)),
            (RSI, one(number.into())),
            (RFLAGS, one(2)),
            // Every vCPU but the first would wait for another one's start signal.
            (ACTIVITY, one(0)),
        ];
        let data = (ES..=GS).filter(|&name| name != CS);
        all.extend(data.map(|name| (name, segment(0x10, 0xc093, flat))));
        let (names, values): (Vec<_>, Vec<_>) = all.into_iter().unzip();
        self.set_registers(number, &names, &values)
    }

    fn set_registers(&self, vcpu: u32, names: &[u32], values: &[[u64; 2]]) -> Result<(), Error> {
        let values: Vec<_> = values.iter().map(|&value| Value(value)).collect();
        let count = names.len().min(values.len()) as u32;
        // SAFETY: both lists are as long, and the vCPU doesn't run.
        let answer = unsafe {
            WHvSetVirtualProcessorRegisters(self.0, vcpu, names.as_ptr(), count, values.as_ptr())
        };
        check("WHvSetVirtualProcessorRegisters", answer)
    }

    /// Those of a vCPU that doesn't run.
    pub(crate) fn registers<const N: usize>(
        &self,
        vcpu: u32,
        names: [u32; N],
    ) -> Result<[u64; N], Error> {
        let mut values = [Value::default(); N];
        // SAFETY: both lists are as long.
        let answer = unsafe {
            WHvGetVirtualProcessorRegisters(
                self.0,
                vcpu,
                names.as_ptr(),
                N as u32,
                values.as_mut_ptr(),
            )
        };
        check("WHvGetVirtualProcessorRegisters", answer)?;
        Ok(values.map(|value| value.0[0]))
    }

    /// Runs a vCPU, on the one thread that ever does, until it needs something.
    pub(crate) fn run(&self, vcpu: u32) -> Result<Exit, Error> {
        // SAFETY: all of it are numbers.
        let mut context: Context = unsafe { std::mem::zeroed() };
        let len = size_of::<Context>() as u32;
        // SAFETY: it writes no more than that.
        let answer =
            unsafe { WHvRunVirtualProcessor(self.0, vcpu, (&raw mut context).cast(), len) };
        check("WHvRunVirtualProcessor", answer)?;
        Ok(match context.reason {
            EXIT_PORT => {
                let port = context.at as u16;
                let behind = context.rip + u64::from(context.len & 15);
                self.set_registers(vcpu, &[RIP], &[[behind, 0]])?;
                // A write, of 4 bytes, and neither from memory nor again and again.
                if context.access & 0x3f == 4 << 1 | 1 {
                    Exit::Port(port, context.value as u32)
                } else {
                    Exit::OtherPort(port)
                }
            }
            EXIT_MEMORY => {
                let code = &context.code[..usize::from(context.code_len).min(16)];
                match Mov::of(code) {
                    Ok(mov) => Exit::Device(context.at, mov),
                    Err(told) => Exit::Other(format!("at {:#x}: {told}", context.at)),
                }
            }
            0 | EXIT_CANCELED => Exit::Nothing,
            other => Exit::Other(format!(
                "the platform's exit {other:#x} at {:#x}",
                context.rip
            )),
        })
    }

    /// What a `mov` to a device writes.
    pub(crate) fn written(&self, vcpu: u32, mov: Mov) -> Result<u64, Error> {
        let [value] = self.registers(vcpu, [mov.register])?;
        Ok(mov.written(value))
    }

    /// Goes on behind a `mov` from or to a device, which a read has brought `value`.
    pub(crate) fn done(&self, vcpu: u32, mov: Mov, value: u64) -> Result<(), Error> {
        let [rip, before] = self.registers(vcpu, [RIP, mov.register])?;
        let after = if mov.write {
            before
        } else {
            mov.read(before, value)
        };
        let values = [[rip + mov.len, 0], [after, 0]];
        self.set_registers(vcpu, &[RIP, mov.register], &values)
    }

    /// For how long a vCPU has had a CPU.
    pub(crate) fn ran(&self, vcpu: u32) -> Result<Duration, Error> {
        /// In 100 ns: all of it, and then the hypervisor's part.
        const RUNTIME: u32 = 0;
        let (mut times, mut written) = ([0u64; 2], 0);
        let len = size_of_val(&times) as u32;
        let to = (&raw mut times).cast();
        // SAFETY: it writes no more than the two numbers.
        let answer = unsafe {
            WHvGetVirtualProcessorCounters(self.0, vcpu, RUNTIME, to, len, &raw mut written)
        };
        check("WHvGetVirtualProcessorCounters", answer)?;
        Ok(Duration::from_nanos(100 * times[0]))
    }

    /// Has a vCPU come out of [`Partition::run`].
    pub(crate) fn cancel(&self, vcpu: u32) {
        // Whoever wants it out asks until it is, so a failure is no matter.
        // SAFETY: any thread may, and it reads nothing of ours.
        unsafe { WHvCancelRunVirtualProcessor(self.0, vcpu, 0) };
    }

    pub(crate) fn interrupt(&self, vcpu: u32, vector: u8) -> Result<(), Error> {
        let what = Interrupt {
            kind: 0,
            to: vcpu,
            vector: vector.into(),
        };
        // SAFETY: it reads the structure, whose length is given.
        let answer =
            unsafe { WHvRequestInterrupt(self.0, &raw const what, size_of::<Interrupt>() as u32) };
        check("WHvRequestInterrupt", answer)
    }
}

impl Drop for Partition {
    fn drop(&mut self) {
        // SAFETY: nobody has the handle any more.
        unsafe { WHvDeletePartition(self.0) };
    }
}

const _: () = {
    assert!(size_of::<Interrupt>() == 16 && size_of::<CpuidResult>() == 32);
    assert!(size_of::<Value>() == 16 && size_of::<Context>() == 224);
    assert!(offset_of!(Context, len) == 10 && offset_of!(Context, rip) == 32);
    assert!(offset_of!(Context, code) == 52 && offset_of!(Context, access) == 68);
    assert!(offset_of!(Context, at) == 72 && offset_of!(Context, value) == 80);
};
