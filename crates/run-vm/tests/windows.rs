//! The ARM programs of `bare` on Windows, one after the other: the crate's README. `guests.rs` has them on Linux, with more that a user's
//! machine has.
#![cfg(all(windows, target_arch = "x86_64"))]
#[cfg(test)]
mod judge;
#[cfg(test)]
mod tests {
    use crate::judge::{file, judge, of_program};
    use bare::PROGRAMS;
    use run_vm::flat;

    /// `BARE_ONLY=NAME,NAME` for these alone.
    #[test]
    #[ignore = "needs the hypervisor platform, the monitor and the ARM programs"]
    fn bare_programs_see_what_they_see_on_a_real_chip() {
        let monitor = flat(&file("ROOTSTOCK_MONITOR")).unwrap();
        let programs = file("ROOTSTOCK_BARE");
        let only = std::env::var("BARE_ONLY").ok();
        let is_wanted = |name: &str| {
            let its = |only: &String| only.split(',').any(|only| only == name);
            only.as_ref().is_none_or(its)
        };
        let all = PROGRAMS.iter().enumerate();
        let mut ran = 0;
        let mut failed = Vec::new();
        for (number, program) in all.filter(|(_, program)| is_wanted(program.name)) {
            let mut machine = of_program(&monitor, &programs, number, program);
            // The monitor takes a machine for macOS's by where its firmware is, and has that one's plan of registers then.
            machine.firmware = (1 << 20, vec![0; 1 << 16]);
            let outcome = machine.run().unwrap();
            println!("{}: {:?}", program.name, outcome.took);
            if let Some(why) = judge(program, &outcome, false) {
                println!("{} FAILED:\n{why}", program.name);
                failed.push(program.name);
            }
            ran += 1;
        }
        assert!(ran > 0, "none is named so");
        assert!(failed.is_empty(), "{failed:?}");
    }
}
