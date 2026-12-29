//! What the monitor's calls, its log and the machine's end mean, the same on every host.
use abi::{Call, Shared};
use std::sync::atomic::Ordering::SeqCst;

/// How a run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum End {
    Off,
    Reset,
    /// The monitor gave up; the log says why.
    Crash,
    /// The limit passed first.
    Late,
    /// It was suspended, and [`Outcome::saved`](crate::Outcome) has it.
    Suspended,
    /// The monitor can't go on from the state that it was given; the log says why.
    NoState,
    /// It can, which is all that [`Machine::looks_only`](crate::Machine) asked.
    Fits,
    /// The ARM system asks for something that this machine doesn't have; a line of the log says what: [`abi::Call::Refused`].
    Refused,
    /// Something no monitor should do, or the hypervisor's own error.
    Broken(String),
}

/// What a vCPU asks for by what it writes to [`abi::PORT`].
pub(crate) enum Asked {
    Log,
    Ready,
    Parked,
    /// The machine is to go on as a wide one.
    Wider,
    /// Nothing that the vCPU waits for: a list for the translation file.
    Save,
    /// Of the translation file, at so many places from the first one on.
    Read {
        place: u32,
        count: u32,
    },
    Ends(End),
}

impl Asked {
    pub(crate) fn of(value: u32) -> Asked {
        match value {
            v if v == Call::Log as u32 => Asked::Log,
            v if v == Call::Ready as u32 => Asked::Ready,
            v if v == Call::Parked as u32 => Asked::Parked,
            v if v == Call::Save as u32 => Asked::Save,
            v if v == Call::Off as u32 => Asked::Ends(End::Off),
            v if v == Call::Reset as u32 => Asked::Ends(End::Reset),
            v if v == Call::Crash as u32 => Asked::Ends(End::Crash),
            v if v == Call::NoState as u32 => Asked::Ends(End::NoState),
            v if v == Call::Fits as u32 => Asked::Ends(End::Fits),
            v if v == Call::Wider as u32 => Asked::Wider,
            v if v == Call::Refused as u32 => Asked::Ends(End::Refused),
            v if v & 0xff == Call::Read as u32 => Asked::Read {
                place: v >> 8 & 0xff,
                count: v >> 16,
            },
            _ => Asked::Ends(End::Broken(format!("the monitor called {value}"))),
        }
    }
}

/// The monitor's log as far as it has been taken.
#[derive(Default)]
pub(crate) struct Log {
    pub(crate) bytes: Vec<u8>,
    /// How much of the log's bytes, as `log_end` counts, is there.
    taken: u64,
    /// How much of it was given out by lines.
    seen: usize,
}

impl Log {
    pub(crate) fn take(&mut self, shared: &Shared) {
        let end = shared.log_end.load(SeqCst);
        if end - self.taken > abi::LOG_LEN as u64 {
            self.bytes
                .extend_from_slice(b"[some of the log was lost]\n");
            self.taken = end - abi::LOG_LEN as u64;
        }
        for n in self.taken..end {
            let at = shared.log.0[(n % abi::LOG_LEN as u64) as usize].get();
            // SAFETY: the monitor writes no byte before `log_end` again until the log is taken.
            self.bytes.push(unsafe { at.read_volatile() });
        }
        self.taken = end;
    }

    /// The next whole line that was not given out yet.
    pub(crate) fn line(&mut self) -> Option<String> {
        let left = self.bytes.get(self.seen..)?;
        let len = left.iter().position(|byte| *byte == b'\n')?;
        let line = String::from_utf8_lossy(&left[..len]).into_owned();
        self.seen += len + 1;
        Some(line)
    }
}

/// Moves a line as `abi` says it. The monitor hears of it by [`abi::VECTOR`] at the vCPU that this gives.
pub(crate) fn move_line(shared: &Shared, spi: usize, up: bool) -> u32 {
    let (word, bit) = (spi / 64, 1u64 << (spi % 64));
    if up {
        shared.level[word].fetch_or(bit, SeqCst);
        shared.raised[word].fetch_or(bit, SeqCst);
    } else {
        shared.level[word].fetch_and(!bit, SeqCst);
    }
    shared.irq_cpu.load(SeqCst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_log_is_given_out_by_whole_lines_and_says_what_it_lost() {
        let shared = Shared::default();
        let say = |text: &str| {
            for byte in text.bytes() {
                let end = shared.log_end.fetch_add(1, SeqCst);
                let at = shared.log.0[(end % abi::LOG_LEN as u64) as usize].get();
                // SAFETY: nobody else has it.
                unsafe { at.write(byte) };
            }
        };
        let mut log = Log::default();
        say("one\ntw");
        log.take(&shared);
        assert_eq!(log.line().as_deref(), Some("one"));
        assert_eq!(log.line(), None);
        say("o\n");
        log.take(&shared);
        assert_eq!(log.line().as_deref(), Some("two"));
        say(&"x".repeat(abi::LOG_LEN));
        say("\nlast\n");
        log.take(&shared);
        assert_eq!(log.line().as_deref(), Some("[some of the log was lost]"));
        assert_eq!(log.line().map(|line| line.len()), Some(abi::LOG_LEN - 6));
        assert_eq!(log.line().as_deref(), Some("last"));
    }
}
