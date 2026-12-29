//! Runs the measuring programs of [`bare`] on one or more monitors, by turns: `case [--wide] PROGRAMS [--counts | --small-pages | --code | --file | --forgotten | --rest | --own | --x86 KERNEL | --rounds N]
//! MONITOR... -- [NAME...]`. `cargo xtask case` builds the files and starts this. With `--counts`, ROOTSTOCK_TIMELINE=FILE leaves what each vCPU did when in
//! FILE-NAME, one for each case: the form is in the monitor's `timeline.rs`. With `--rest` each monitor starts with an empty translation
//! file, once with some seconds of rest in the case and behind it and once with none, and then once more with what is in that file. With `--own`
//! each has a vCPU of its own for work that can wait, and then none. With `--rounds` each is started once a round, and what a part takes is compared
//! with the first one's in the same round, and for the last monitor with the best that it ever took: many times that is an error.

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod apart;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod best;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod whose;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod on_kvm {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use abi::Span;
    use bare::{CASES, COUNTED, Case, DISK, ENGINE, FAR, FAR_LEN, LOAD, PROGRAMS, RAM, RESTS_AT};
    use run_vm::{Control, End, Machine, Wide, flat};

    use crate::apart::{against, word};
    use crate::best;
    use crate::whose::Whose;

    type Error = Box<dyn std::error::Error>;

    const STARTS: usize = 5;
    /// Of `--rest`, in seconds.
    const REST: u64 = 4;
    /// The entry that makes a monitor with self-tests run one, by the number in `arm_x0`.
    const SELFTEST: u64 = u64::MAX;
    /// What a case writes for this program alone.
    const MARKS: [&str; 4] = ["begin ", "skip ", "turn ", "end "];

    /// Cases that leave the machine only between their parts.
    const STAYS: [&str; 1] = ["relay"];

    /// For an event that is to count in ARM's code alone.
    const RING_3: u64 = 1 << 16;
    /// Always counted.
    const ALWAYS: [(&str, u64); 2] = [("cycles", 0x76), ("instrs", 0xc0)];
    /// A guest has five counters, so these take turns within each part of a case, and each start begins with others. By AMD's
    /// numbers, with what [`Machine::count`] says of them.
    const BY_TURNS: [[(&str, u64); 3]; 11] = [
        // Slots for operations that nothing came for from the front end; branches that the decoder had to find, as nothing
        // foretold them; and those foretold wrongly.
        [
            ("no code", 0x1_0000_01a0),
            ("unseen", 0x91),
            ("wrong", 0xc3),
        ],
        // Of the wrong ones, returns and jumps to an address in a register or in memory. All that were taken.
        [("wrong ret", 0xc9), ("wrong ind", 0xca), ("taken", 0xc4)],
        // Of the wrong ones, those that were taken, and those that were conditional and went the other way. All conditional ones.
        [
            ("wrong tkn", 0xc5),
            ("wrong dir", 0x1_0000_00c7),
            ("cond", 0xd1),
        ],
        // Code that wasn't in the cache of decoded operations, in L1 and in L2.
        [
            ("no opc", 0x2_0000_048f),
            ("no L1i", 0x1_0000_188e),
            ("no L2i", 0x0164),
        ],
        // Code whose address only the second TLB had, or none; and data whose address none had.
        [("TLB2 i", 0x84), ("walk i", 0x0f85), ("walk d", 0xf045)],
        // Data that wasn't in L1; loads that had to wait for a store that overlaps; and cycles in which nothing was retired.
        [("no L1d", 0x5f43), ("overlap", 0x0224), ("idle", 0x1bd6)],
        // Of the last, those in which there was nothing to retire, and those in which the oldest waited for a load. Operations
        // that were retired.
        [("none", 0x01d6), ("load", 0xa2d6), ("retired", 0xc1)],
        // All that were sent off; and slots for one that got none as nothing behind it had room, or as it was the turn of the
        // core's other thread.
        [
            ("sent", 0x07aa),
            ("no room", 0x1_0000_1ea0),
            ("other's", 0x1_0000_60a0),
        ],
        // Data whose address only the second TLB had; and data that came from L3, and from memory.
        [
            ("TLB2 d", 0x0f45),
            ("from L3", 0x0243),
            ("from mem", 0x4843),
        ],
        // Cycles in which not one operation came, of those with room for six; branches that the second table of targets had, and not the
        // first; and operations that the decoder sent, not the cache of them.
        [
            ("none came", 0x1_0600_01a0),
            ("BTB 2", 0x8b),
            ("decoded", 0x01aa),
        ],
        // Lines of code that came into L1 from L2 and from beyond; and operations from the cache of decoded ones.
        [
            ("L1i of L2", 0x82),
            ("L1i of far", 0x83),
            ("cached", 0x02aa),
        ],
    ];
    /// So that three starts have each of them first, second or third.
    const NEXT_START: usize = 3;
    /// A CPU sends off so many operations at most in a cycle.
    const SLOTS: f64 = 6.0;

    pub(super) fn main() -> Result<(), Error> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let at = args.iter().position(|&arg| arg == "--");
        let (files, names) = args.split_at(at.unwrap_or(args.len()));
        let (is_wide, files) = match files {
            ["--wide", rest @ ..] => (true, rest),
            _ => (false, files),
        };
        let names = names.get(1..).unwrap_or_default();
        let (programs, how, monitors) = match files {
            [programs, "--x86", _, monitors @ ..] => (programs, "--x86", monitors),
            [programs, "--rounds", _, monitors @ ..] => (programs, "--rounds", monitors),
            [programs, how, monitors @ ..] if how.starts_with("--") => (programs, *how, monitors),
            [programs, monitors @ ..] => (programs, "", monitors),
            [] => {
                return Err(
                    "usage: case [--wide] PROGRAMS [--counts | --small-pages | --code | --file | --forgotten | --rest | --own | --x86 KERNEL | --rounds N] MONITOR... -- [NAME...]"
                        .into(),
                );
            }
        };
        let (counts, small) = (how == "--counts", how == "--small-pages");
        let rings = if how == "--code" { RING_3 } else { 0 };
        // With it nothing is counted, but for a case that leaves the machine only between its parts: a guest with counters pays some
        // microseconds more for each way out of the machine and back.
        let kernel = match files {
            [_, "--x86", kernel, ..] => Some(monitor(kernel)?),
            _ => None,
        };
        let rounds: Option<usize> = match files {
            [_, "--rounds", rounds, ..] => Some(rounds.parse()?),
            _ => None,
        };
        let programs = Programs {
            file: std::fs::read(programs)?,
            is_wide,
        };
        let loaded: Vec<_> = monitors
            .iter()
            .map(|file| monitor(file))
            .collect::<Result<_, _>>()?;
        for name in names {
            if *name == DISK {
                return Err("the disk is QEMU's: cargo xtask disk".into());
            }
            if *name == ENGINE {
                return Err(
                    "only QEMU's vmapple board has the AES engine: see the crate aes".into(),
                );
            }
            if !CASES.iter().any(|case| case.name == *name) {
                return Err(format!("there is no case {name}").into());
            }
        }
        let mut over = 0;
        for (number, case) in CASES.iter().enumerate() {
            if names.is_empty() && ![DISK, ENGINE].contains(&case.name)
                || names.contains(&case.name)
            {
                println!("{}", case.name);
                if let Some(rounds) = rounds {
                    over += by_rounds(monitors, &loaded, rounds, case.name, |monitor| {
                        let place = Place {
                            monitor,
                            small_pages: false,
                            is_x86: false,
                            store: None,
                            has_own: false,
                            forgotten: false,
                        };
                        run(place, &programs, number, case, Look::Times, rings)
                    })?;
                } else if counts {
                    for (file, monitor) in monitors.iter().zip(&loaded) {
                        let place = Place {
                            monitor,
                            small_pages: false,
                            is_x86: false,
                            store: None,
                            has_own: false,
                            forgotten: false,
                        };
                        let told = run(place, &programs, number, case, Look::Whose, rings)?;
                        if let Some(file) = std::env::var_os("ROOTSTOCK_TIMELINE") {
                            let file = format!("{}-{}", file.display(), case.name);
                            std::fs::write(file, &told.timeline)?;
                        }
                        println!("{file}");
                        tell_parts(&told);
                        let gone = thrown_out(&told.log);
                        // These are about it.
                        if gone != 0 && !["apps", "full", "day"].contains(&case.name) {
                            return Err(format!(
                                "the cache was full and threw out {gone} units: the numbers are of that, not of {}",
                                case.name
                            )
                            .into());
                        }
                    }
                } else {
                    let sizes: &[bool] = if small { &[true, false] } else { &[false] };
                    let stores: Vec<_> = (0..2 * monitors.len()).map(store).collect();
                    let forgotten = how == "--forgotten";
                    let (has_file, rests) = (how == "--file" || forgotten, how == "--rest");
                    let (mut names, mut places): (Vec<_>, Vec<_>) = monitors
                        .iter()
                        .zip(&loaded)
                        .flat_map(|(file, monitor)| {
                            sizes.iter().map(move |&small_pages| {
                                let pages = if small_pages { ", small pages" } else { "" };
                                let place = Place {
                                    monitor,
                                    small_pages,
                                    is_x86: false,
                                    store: None,
                                    has_own: false,
                                    forgotten: false,
                                };
                                (format!("{file}{pages}"), place)
                            })
                        })
                        .unzip();
                    if rests || forgotten {
                        (names, places) = (Vec::new(), Vec::new());
                    }
                    if how == "--own" {
                        let with: Vec<_> = (places.iter())
                            .map(|place| Place {
                                has_own: true,
                                ..*place
                            })
                            .collect();
                        let its = names
                            .iter()
                            .map(|name| format!("{name}, with a vCPU of its own"));
                        names = its.chain(names.iter().cloned()).collect();
                        places = with.into_iter().chain(places).collect();
                    }
                    let (own, _) = stores.as_chunks::<2>();
                    for ((file, monitor), [store, other]) in monitors.iter().zip(&loaded).zip(own) {
                        let place = Place {
                            monitor,
                            small_pages: false,
                            is_x86: false,
                            store: Some((store, None)),
                            has_own: false,
                            forgotten: false,
                        };
                        for (store, rest) in
                            [(store, 0), (other, REST)].into_iter().filter(|_| rests)
                        {
                            for (new, has) in [(Some(rest), "empty"), (None, "as that left it")] {
                                names.push(format!("{file}, file {has}, rest {rest} s"));
                                let store = Some((store.as_path(), new));
                                places.push(Place { store, ..place });
                            }
                        }
                        if has_file {
                            // What the others find there.
                            run(place, &programs, number, case, Look::Times, rings)?;
                            names.push(format!(
                                "{file}, with what an earlier start has put into the file"
                            ));
                            places.push(place);
                        }
                        if forgotten {
                            // One of its own, as the other place's lies in the host's memory.
                            let store = Some((other.as_path(), None));
                            let place = Place { store, ..place };
                            run(place, &programs, number, case, Look::Times, rings)?;
                            names
                                .push(format!("{file}, and the host forgets it 20 times a second"));
                            places.push(Place { forgotten, ..place });
                        }
                    }
                    if let Some(kernel) = kernel.as_ref().filter(|_| !case.x86.is_empty()) {
                        names.push("an x86-64 kernel in place of all that".to_owned());
                        places.push(Place {
                            monitor: kernel,
                            small_pages: false,
                            is_x86: true,
                            store: None,
                            has_own: false,
                            forgotten: false,
                        });
                    }
                    let counted = kernel.is_none() || STAYS.contains(&case.name);
                    let look = |turn| {
                        if counted {
                            Look::Cpu(turn)
                        } else {
                            Look::Times
                        }
                    };
                    let told = compare(&names, &places, counted, |place, turn| {
                        run(place, &programs, number, case, look(turn), rings)
                    });
                    for store in stores.iter().filter(|store| store.exists()) {
                        std::fs::remove_file(store)?;
                    }
                    told?;
                }
            }
        }
        if rounds.is_some() {
            println!("SPEED done");
        }
        if over != 0 {
            return Err(format!(
                "{over} parts are far from the best that they ever took: the lines with SPEED over"
            )
            .into());
        }
        Ok(())
    }

    /// What the monitor counted in each part, and what each vCPU did meanwhile.
    fn tell_parts(told: &Told) {
        for line in told.console.lines() {
            if !MARKS.iter().any(|mark| line.starts_with(mark)) {
                println!("  {line}");
            }
        }
        let mut parts = told.whose.iter();
        // Behind the last part it tells once more, of the end.
        for (_, line) in told
            .log
            .lines()
            .filter_map(|line| line.split_once("counts: "))
        {
            if line.contains(" on all vCPUs together") {
                match parts.next() {
                    Some((name, Some(whose))) => println!("  {name}\n{whose}"),
                    Some((name, None)) => println!("  {name}"),
                    None => println!("  behind them"),
                }
            }
            println!("    {line}");
        }
    }

    /// How many units went to make room for others, by the last that the monitor's log says of it.
    fn thrown_out(log: &str) -> u64 {
        let last = |name| {
            let (_, said) = log.rsplit_once(name)?;
            said.split([',', ' ']).next()?.parse::<u64>().ok()
        };
        let gone = ["gone_for_notes: ", "gone_for_code: "].map(last);
        gone.into_iter().flatten().sum()
    }

    /// As the linker made it, or flat already.
    fn monitor(file: &str) -> Result<Vec<u8>, Error> {
        let bytes = std::fs::read(Path::new(file)).map_err(|error| format!("{file}: {error}"))?;
        Ok(if bytes.starts_with(b"\x7fELF") {
            flat(&bytes)?
        } else {
            bytes
        })
    }

    /// The file of `bare`.
    struct Programs {
        file: Vec<u8>,
        /// Their kernel has 48 bits of address, and so a wide machine.
        is_wide: bool,
    }

    /// Where a case runs.
    #[derive(Clone, Copy)]
    struct Place<'a> {
        monitor: &'a [u8],
        /// The host has only small ones for the ARM memory.
        small_pages: bool,
        /// Its self-tests do as an x86-64 kernel what the ARM programs do.
        is_x86: bool,
        /// The translation file, and for a new one the seconds of rest in the case and behind it.
        store: Option<(&'a Path, Option<u64>)>,
        /// It has a vCPU of its own for work that can wait.
        has_own: bool,
        /// The host gives up what it has of that all the time.
        forgotten: bool,
    }

    /// Where the translation file of a monitor is meanwhile.
    fn store(which: usize) -> PathBuf {
        std::env::temp_dir().join(format!("case-{}-{which}.store", std::process::id()))
    }

    /// What a start is to tell.
    #[derive(Clone, Copy)]
    enum Look {
        Times,
        /// And what the CPU counts, from this turn on.
        Cpu(usize),
        /// And what the monitor counts, with who worked and who waited.
        Whose,
    }

    struct Told {
        console: String,
        log: String,
        timeline: Vec<u8>,
        /// The parts of a case, if the monitor counts, with who worked and who waited.
        whose: Vec<(String, Option<Whose>)>,
        counted: Vec<Counted>,
    }

    /// What a turn counted of a part of a case, in the vCPU that tells of it.
    struct Counted {
        part: String,
        /// How often the part was done meanwhile.
        times: f64,
        turn: usize,
        of: Vec<u64>,
        /// The same in all vCPUs together, if there are others.
        all: Option<Vec<u64>>,
    }

    /// What is counted in a turn.
    fn events(turn: usize) -> impl Iterator<Item = (&'static str, u64)> {
        let some = BY_TURNS[turn % BY_TURNS.len()];
        ALWAYS.into_iter().chain(some)
    }

    fn numbers(turn: usize, rings: u64) -> Vec<u64> {
        events(turn).map(|(_, number)| number | rings).collect()
    }

    fn run(
        place: Place<'_>,
        programs: &Programs,
        number: usize,
        case: &Case,
        look: Look,
        rings: u64,
    ) -> Result<Told, Error> {
        let (mut part, mut turn, mut counted) = (None, 0, Vec::new());
        let mut whose = Vec::new();
        let mut begun = false;
        let others = |control: &Control, turn| {
            let several = case.cpus > 1;
            several.then(|| control.others(&numbers(turn, rings)))?
        };
        let mut machine = Machine::new(place.monitor.to_vec()).listen(|line, control| {
            let first = match look {
                Look::Times => return,
                Look::Cpu(first) => Some(first),
                Look::Whose => None,
            };
            let Some(first) = first else {
                if let Some(name) = line.strip_prefix("begin ") {
                    part = Some(name.to_owned());
                } else if line.starts_with("end ")
                    && let Some(name) = part.take()
                {
                    whose.push((name, Whose::read(&control.timeline())));
                }
                return;
            };
            if let Some(name) = line.strip_prefix("begin ") {
                turn = first;
                begun = others(control, turn).is_some();
                part = control
                    .count(&numbers(turn, rings))
                    .then(|| name.to_owned());
            } else if line.starts_with("skip ") && part.is_some() {
                // The same events from nothing.
                begun = others(control, turn).is_some();
                if !control.count(&numbers(turn, rings)) {
                    part = None;
                }
            } else if let Some((mark @ ("turn" | "end"), times)) = line.split_once(' ') {
                let Some(name) = part.take() else { return };
                let of = control.counts();
                let its = others(control, turn + 1);
                // Those of vCPUs that weren't told to count when the turn began are of something else.
                let answered = its.is_some();
                let its = its.filter(|_| begun);
                begun = answered;
                if let (Some(of), Ok(times)) = (of, times.parse()) {
                    let all = its.map(|its| its.iter().zip(&of).map(|(a, b)| a + b).collect());
                    counted.push(Counted {
                        part: name.clone(),
                        times,
                        turn,
                        of,
                        all,
                    });
                }
                turn += 1;
                if mark == "turn" && control.count(&numbers(turn, rings)) {
                    part = Some(name);
                }
            }
        });
        if let Look::Cpu(turn) = look {
            machine.count = numbers(turn, rings);
        }
        machine.cpus = case.cpus;
        machine.own_cpu = place.has_own;
        machine.small_pages = place.small_pages;
        machine.store = place.store.map(|(store, _)| store.to_owned());
        machine.forgets = place.forgotten.then_some(Duration::from_millis(50));
        machine.ram = Span {
            at: RAM,
            len: FAR + FAR_LEN - RAM,
        };
        machine.load.push((LOAD, programs.file.clone()));
        if programs.is_wide {
            machine.wide = Wide::Always;
        }
        machine.arm_entry = LOAD;
        machine.arm_x0 = (PROGRAMS.len() + number) as u64;
        if place.is_x86 {
            machine.arm_entry = SELFTEST;
            machine.arm_x0 = *case.x86.first().ok_or("no x86-64 kernel does this case")?;
        }
        if let Some((store, Some(rest))) = place.store {
            std::fs::File::create(store)?;
            machine.arm_x0 |= rest << RESTS_AT;
        }
        let whole = matches!(look, Look::Whose);
        if whole {
            machine.arm_x0 |= COUNTED << 32;
        }
        // A monitor that counts takes 32 MiB for its timeline, and is to keep as much code as others.
        let heap = case.room.max(256) + if whole { 32 } else { 0 };
        machine.heap = machine.heap.max(heap << 20);
        let limit = if ["full", "day"].contains(&case.name) {
            240
        } else {
            60
        };
        machine.limit = Duration::from_secs(limit);
        let outcome = machine.run()?;
        if outcome.end != End::Off {
            let (end, log, cpus) = (outcome.end, outcome.log, outcome.cpus);
            return Err(format!("ended by {end:?}\n{}\n{log}{cpus}", outcome.console).into());
        }
        for line in outcome.log.lines() {
            if line.contains("more is known of how") {
                println!("  {line}");
            }
        }
        // The last one has all.
        if let Some(line) = (outcome.log.lines()).rfind(|line| line.contains("regions: at ")) {
            // There is none where the job has no thread for it.
            let has_own = outcome.log.contains("has a vCPU of its own");
            let which = if has_own { "own vCPU" } else { "without" };
            println!("  {which}: {line}");
        }
        let fates = outcome
            .log
            .lines()
            .rev()
            .filter(|line| line.contains("fates: at "));
        for line in fates.take(2) {
            println!("  {line}");
        }
        if place.forgotten {
            let (times, long) = outcome.waits;
            let ran = outcome.ran;
            println!("  vCPUs waited {times} times for the disk, {long:?} of {ran:?}");
        }
        for line in outcome
            .log
            .lines()
            .filter(|line| line.contains("of the translation file:"))
        {
            println!("  {line}");
        }
        // The x86-64 kernel has nothing but the monitor's log.
        let console = if place.is_x86 {
            outcome.log.clone()
        } else {
            outcome.console
        };
        Ok(Told {
            console,
            log: outcome.log,
            timeline: outcome.timeline,
            whose,
            counted,
        })
    }

    /// A part of a case and its time, if the line says one.
    fn timed(line: &str) -> Option<(&str, f64)> {
        let (name, rest) = line.rsplit_once(": ")?;
        Some((name, rest.split(" ns").next()?.parse().ok()?))
    }

    /// Each monitor is started once a round, without counting, and each round begins with another one. A host with other work has another speed each
    /// minute, so a time is compared with the first monitor's in the same round. That one may be given several times, as a control: a part is only
    /// called slower or faster than it if it is so against each of them. One of the others that falls is said and left out from there on.
    fn by_rounds(
        files: &[&str],
        monitors: &[Vec<u8>],
        rounds: usize,
        case: &str,
        start: impl Fn(&[u8]) -> Result<Told, Error>,
    ) -> Result<usize, Error> {
        if rounds == 0 || monitors.len() < 2 {
            return Err("rounds are of two monitors or more".into());
        }
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo")?;
        let cpu = (cpuinfo.lines())
            .find_map(|line| line.strip_prefix("model name")?.split_once(": "))
            .map_or("?", |(_, name)| name);
        let mut names: Vec<String> = Vec::new();
        let mut times: BTreeMap<(String, usize), Vec<f64>> = BTreeMap::new();
        let last = monitors.len() - 1;
        let mut gone: Vec<&Vec<u8>> = Vec::new();
        for round in 0..rounds {
            for which in (0..monitors.len()).map(|place| (round + place) % monitors.len()) {
                let monitor = &monitors[which];
                if gone.contains(&monitor) {
                    continue;
                }
                let told = match start(monitor) {
                    Ok(told) => told,
                    Err(error) => {
                        // An old one may have a fault that is mended by now, and then says nothing of this tree's.
                        let is_last = *monitor == monitors[last];
                        let word = if is_last { "over" } else { "fell" };
                        let error = error.to_string();
                        println!(
                            "SPEED {word} {case} | {} | round {} | {cpu} | {}\n{error}",
                            error.lines().next().unwrap_or_default(),
                            round + 1,
                            files[which]
                        );
                        if is_last {
                            return Ok(1);
                        }
                        gone.push(monitor);
                        continue;
                    }
                };
                for (name, time) in told.console.lines().filter_map(timed) {
                    if !names.iter().any(|known| known == name) {
                        names.push(name.to_owned());
                    }
                    let its = times.entry((name.to_owned(), which)).or_default();
                    its.push(time);
                }
            }
        }
        let is_first = |which: &usize| monitors[*which] == monitors[0];
        for name in &names {
            let compared = |which: usize, other: usize| {
                let its = |which| times.get(&(name.clone(), which));
                against(its(which)?, its(other)?, rounds)
            };
            let controls: Vec<_> = (0..monitors.len()).filter(is_first).collect();
            let control = controls.get(1).and_then(|&which| compared(which, 0));
            let control = control.map_or("none".into(), |(by, _)| format!("x{by:.2}"));
            for which in (0..monitors.len()).filter(|which| !is_first(which)) {
                let beside = controls.iter().map(|&control| compared(which, control));
                let Some(all) = beside.collect::<Option<Vec<_>>>() else {
                    continue;
                };
                let (by, more) = all[0];
                let word = word(&all, rounds);
                println!(
                    "SPEED {word} {case} | {name} | x{by:.2} | {more} of {rounds} rounds | control {control} | {cpu} | {}",
                    files[which]
                );
            }
        }
        // Of this tree's, which is the last.
        let middles = names.iter().filter_map(|name| {
            let mut its = times.get(&(name.clone(), last))?.clone();
            its.sort_by(f64::total_cmp);
            Some((name.as_str(), its[its.len() / 2]))
        });
        let took: Vec<_> = middles.collect();
        let kept = best::of(include_str!("best.txt"), case);
        let lines = best::beside(&kept, &took);
        for (word, line) in &lines {
            println!("SPEED {word} {case} | {line} | {cpu} | {}", files[last]);
        }
        Ok(lines.iter().filter(|(word, _)| *word == "over").count())
    }

    /// The places take turns, and the middle of each one's starts counts.
    fn compare(
        files: &[String],
        places: &[Place<'_>],
        counts_too: bool,
        run: impl Fn(Place<'_>, usize) -> Result<Told, Error>,
    ) -> Result<(), Error> {
        let (mut names, mut times) = (Vec::new(), BTreeMap::new());
        let mut counts = Counts::default();
        for start in 0..STARTS {
            for (which, &place) in places.iter().enumerate() {
                let Told {
                    console, counted, ..
                } = run(place, start * NEXT_START)?;
                let mut sums: BTreeMap<_, (f64, f64)> = BTreeMap::new();
                for Counted {
                    part,
                    times,
                    turn,
                    of,
                    all,
                } in counted
                {
                    for (whose, of) in [(false, Some(of)), (true, all)] {
                        for ((event, _), count) in events(turn).zip(of.unwrap_or_default()) {
                            let sum = sums.entry((part.clone(), whose, event)).or_default();
                            *sum = (sum.0 + count as f64, sum.1 + times);
                        }
                    }
                }
                for ((part, whose, event), (count, times)) in sums {
                    let its: &mut BTreeMap<_, Vec<_>> =
                        counts.entry((part, which, whose)).or_default();
                    its.entry(event).or_default().push(count / times);
                }
                for line in console
                    .lines()
                    .filter(|line| !MARKS.iter().any(|mark| line.starts_with(mark)))
                {
                    let Some((name, time)) = timed(line) else {
                        // A monitor with self-tests says more than its times.
                        if !place.is_x86 {
                            println!("  {line}");
                        }
                        continue;
                    };
                    if !names.iter().any(|known| known == name) {
                        names.push(name.to_owned());
                    }
                    let its: &mut Vec<f64> = times.entry((name.to_owned(), which)).or_default();
                    its.push(time);
                }
            }
        }
        if files.len() > 1 {
            for (which, file) in files.iter().enumerate() {
                println!("  {}: {file}", which + 1);
            }
        }
        for name in &names {
            print!("  {name:56}");
            let mut first = None;
            for which in 0..places.len() {
                let Some(its) = times.get_mut(&(name.clone(), which)) else {
                    print!("{:>36}", "nothing");
                    continue;
                };
                its.sort_by(f64::total_cmp);
                let middle = its[its.len() / 2];
                let (least, most) = (its[0], its[its.len() - 1]);
                let first = *first.get_or_insert(middle);
                print!("{middle:10.1} ns ({least:.1} to {most:.1})");
                if which > 0 {
                    print!(" x{:.2}", middle / first);
                }
            }
            println!();
        }
        if counts_too {
            tell_counts(&names, &counts);
        }
        Ok(())
    }

    /// For each time that something was done, a number from each start, by the part, the monitor, whether it is of all vCPUs
    /// together or of the one that tells, and the name of what was counted.
    type Counts = BTreeMap<(String, usize, bool), BTreeMap<&'static str, Vec<f64>>>;

    /// What the CPU counted, below the times.
    fn tell_counts(names: &[String], counts: &Counts) {
        if counts.is_empty() {
            println!("  This KVM gives a guest no counters, or none that are like AMD's.");
            return;
        }
        let events = ALWAYS.iter().chain(BY_TURNS.iter().flatten());
        let columns: Vec<_> = events.map(|(name, _)| *name).collect();
        print!("  {:40}", "what the CPU counted, for each");
        for name in &columns {
            print!(" {name:>9}");
        }
        println!();
        for name in names {
            for ((_, which, all), its) in counts.iter().filter(|((part, ..), _)| part == name) {
                let whose = if *all {
                    "     all vCPUs together".to_owned()
                } else {
                    format!("{}: {name}", which + 1)
                };
                if whose.len() > 40 {
                    print!("  {whose}\n  {:40}", "");
                } else {
                    print!("  {whose:40}");
                }
                let mut spreads = format!("  {:40}", "     from the least to the most, in %");
                for column in &columns {
                    let mut all = its.get(column).cloned().unwrap_or_default();
                    all.sort_by(f64::total_cmp);
                    let (middle, spread) = match *all {
                        [] => ("-".into(), "-".into()),
                        _ if all[all.len() / 2] < 1.0 => {
                            (format!("{:.2}", all[all.len() / 2]), "-".into())
                        }
                        _ => {
                            let middle = all[all.len() / 2];
                            let digits = if middle < 100.0 { 2 } else { 0 };
                            let spread = (all[all.len() - 1] - all[0]) / middle * 100.0;
                            (format!("{middle:.digits$}"), format!("{spread:.0}"))
                        }
                    };
                    print!(" {middle:>9}");
                    spreads += &format!(" {spread:>9}");
                }
                println!("\n{spreads}");
                tell_idle(its);
            }
        }
    }

    /// What kept the CPU from doing more: it was not saturated, or worked for nothing.
    fn tell_idle(its: &BTreeMap<&'static str, Vec<f64>>) {
        let middle = |name: &str| -> Option<f64> {
            let mut all = its.get(name)?.clone();
            all.sort_by(f64::total_cmp);
            all.get(all.len() / 2).copied()
        };
        let share = |name, of: f64| middle(name).map(|count| count / of * 100.0);
        let Some(cycles) = middle("cycles").filter(|&cycles| cycles > 0.0) else {
            return;
        };
        let tell = |share: Option<f64>| share.map_or("-".into(), |share| format!("{share:.1}"));
        let idle = share("idle", cycles);
        let (none, load) = (share("none", cycles), share("load", cycles));
        let other = idle
            .zip(none)
            .zip(load)
            .map(|((idle, none), load)| idle - none - load);
        println!(
            "       nothing was done in {} % of the cycles: {} had no instructions, {} waited for a load, {} for anything else",
            tell(idle),
            tell(none),
            tell(load),
            tell(other)
        );
        let slots = cycles * SLOTS;
        let (sent, retired) = (share("sent", slots), share("retired", slots));
        println!(
            "       of all that it could have done, {} % was done, {} was done for nothing behind a wrong guess, {} had no instructions, {} no room, {} was the other thread's",
            tell(retired),
            tell(sent.zip(retired).map(|(sent, retired)| sent - retired)),
            tell(share("no code", slots)),
            tell(share("no room", slots)),
            tell(share("other's", slots))
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    on_kvm::main()
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("this needs Linux on x86-64");
}
