//! `cargo xtask slips`: whether the random programs of `crates/xlate/tests/depends.rs` find a mistake in what they are there for, the rule
//! which store-exclusives go by the value. A copy of the tree gets one mistake after the other.

use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};

const RULE: &str = "crates/xlate/src/region.rs";

/// What is wrong then, what stands there, and what in its place.
const SLIPS: &[(&str, &str, &str)] = &[
    (
        "a load by an address made of the value is as any other",
        "if by_it || loads && by_old {",
        "if by_it {",
    ),
    (
        "what is made of such a load is forgotten",
        "if by_it || loads && by_old {",
        "if loads && by_old {",
    ),
    (
        "the value is lost in memory",
        "by_old || loads && held.is_stored ||",
        "by_old ||",
    ),
    (
        "nothing is made of the value",
        "by_old || loads && held.is_stored ||",
        "loads && held.is_stored ||",
    ),
    (
        "FPSR is made of nothing",
        " || is_flags(&step.inst) {",
        " {",
    ),
    ("such a load may be stored", "|| stores && by_it {", "{"),
    (
        "such a load may choose between two stores",
        "!(by_it && leads(straight_on(steps, at)) && leads(step.to()))",
        "true",
    ),
    (
        "the value is lost in the system's registers",
        "Inst::Exc { .. } => !is_empty || by_old,",
        "Inst::Exc { .. } => !is_empty,",
    ),
    (
        "such a load is forgotten where it is reckoned with",
        "after.by_it = after.by_it | step.defs;",
        "if loads {\n            after.by_it = after.by_it | step.defs;\n        }",
    ),
];

pub(crate) fn run(root: &Path) -> ExitCode {
    let missed = match all(root) {
        Ok(missed) => missed,
        Err(error) => {
            eprintln!("xtask: slips: {error}");
            return ExitCode::FAILURE;
        }
    };
    if missed == 0 {
        println!("slips: all {} found", SLIPS.len());
        ExitCode::SUCCESS
    } else {
        eprintln!("xtask: slips: {missed} of {} not found", SLIPS.len());
        ExitCode::FAILURE
    }
}

/// How many weren't found.
fn all(root: &Path) -> Result<usize, String> {
    let copy = root.join("target/slips");
    copy_tree(root, &copy)?;
    let rule = copy.join(RULE);
    let right = fs::read_to_string(&rule).map_err(|e| format!("reading {RULE}: {e}"))?;
    let test = |more: &[&str]| {
        Command::new("cargo")
            .args(["test", "--quiet", "--locked", "--package=xlate"])
            .args(["--test=depends"])
            .args(more)
            .env("CARGO_TARGET_DIR", root.join("target/slips-built"))
            .env("DEPENDS", "60")
            .current_dir(&copy)
            .output()
            .map_err(|e| format!("starting cargo: {e}"))
    };
    let mut missed = 0;
    for (what, there, wrong) in SLIPS {
        if right.matches(there).count() != 1 {
            return Err(format!("{RULE} doesn't have this once: {there}"));
        }
        fs::write(&rule, right.replace(there, wrong))
            .map_err(|e| format!("writing {RULE}: {e}"))?;
        let built = test(&["--no-run"])?;
        if !built.status.success() {
            let said = String::from_utf8_lossy(&built.stderr);
            return Err(format!("with \"{what}\" it doesn't build:\n{said}"));
        }
        let is_found = !test(&[])?.status.success();
        println!("{}: {what}", if is_found { "found" } else { "NOT FOUND" });
        missed += usize::from(!is_found);
    }
    Ok(missed)
}

/// All files that git knows, as they are now.
fn copy_tree(root: &Path, to: &Path) -> Result<(), String> {
    let listed = Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("starting git: {e}"))?;
    let listed = String::from_utf8(listed.stdout).map_err(|e| format!("git's list: {e}"))?;
    for file in listed.split('\0').filter(|file| !file.is_empty()) {
        let (from, to) = (root.join(file), to.join(file));
        // Deleted, and git hasn't been told yet, or a link to a directory.
        if !from.is_file() {
            continue;
        }
        let directory = to.parent().map_or(Ok(()), fs::create_dir_all);
        directory
            .and_then(|()| fs::copy(&from, &to))
            .map_err(|e| format!("copying {file}: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// So whoever changes the rule changes the mistakes with it.
    #[test]
    fn each_mistake_has_its_place_in_the_rule() {
        let rule = include_str!("../../crates/xlate/src/region.rs");
        for (what, there, _) in SLIPS {
            assert_eq!(rule.matches(there).count(), 1, "{what}: {there}");
        }
    }
}
