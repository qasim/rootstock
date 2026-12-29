//! `cargo xtask slips`: whether the random programs of some tests find a mistake in what they are there for. A copy of the tree gets one
//! mistake after the other.

use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};

struct Slips {
    /// The file that gets them.
    file: &'static str,
    /// What Cargo is to test, and with what in the environment.
    test: &'static [&'static str],
    many: (&'static str, &'static str),
    /// What is wrong then, what stands there, and what in its place.
    all: &'static [(&'static str, &'static str, &'static str)],
}

const SLIPS: [Slips; 4] = [PAIRS, ZEROS, LANES, SHORT];

/// Which store-exclusives go by the value.
const PAIRS: Slips = Slips {
    file: "crates/xlate/src/region.rs",
    test: &["--test=depends"],
    many: ("DEPENDS", "60"),
    all: &[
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
    ],
};

const LEARNT: &[&str] = &["--release", "--lib", "learnt"];

/// What floating-point code does with numbers that x86 leaves to it.
const ZEROS: Slips = Slips {
    file: "crates/xlate/src/fp.rs",
    test: LEARNT,
    many: ("LEARNT", "6000"),
    all: &[
        (
            "a quotient of zeros is told to nobody",
            "        self.tell_invalid();\n        // All of the exponent, and the first digit.",
            "        // All of the exponent, and the first digit.",
        ),
        (
            "a quotient that may be of zeros is taken for a number",
            "known == [true; 2] && !meets_zeros",
            "known == [true; 2]",
        ),
        (
            "half a large integer forgets its last bit",
            "Alu::And, RCX, 1)",
            "Alu::And, RCX, 0)",
        ),
        (
            "a number next to the limit is not rounded to it",
            "power_top(size, exponent) - u32::from(near)",
            "power_top(size, exponent)",
        ),
    ],
};

/// The same for lanes.
const LANES: Slips = Slips {
    file: "crates/xlate/src/fp/lanes.rs",
    test: LEARNT,
    many: ("LEARNT", "6000"),
    all: &[
        (
            "zero times infinity is infinity",
            "self.asm.vector(VPANDN, to, t, factor);",
            "self.asm.vector(VPAND, to, t, factor);",
        ),
        (
            "what is rounded to zero is out of reach",
            "Round::N => (LESS, power(Size::S, -1) | sign)",
            "Round::N => (LESS_OR_EQUAL, power(Size::S, -1) | sign)",
        ),
        (
            "a lane out of reach is told to nobody",
            "self.asm.alu_imm(Width::B32, Alu::Or, fpsr, 1);",
            "self.asm.alu_imm(Width::B32, Alu::Or, fpsr, 0);",
        ),
        (
            "a number with bits behind the point is too large for them",
            "} else { 127 } - i32::from(fbits);",
            "} else { 127 };",
        ),
        (
            "half is not rounded away from zero",
            "        self.round_lanes_away(shape, t, n);\n        self.cut_doubles(shape, vd, t);",
            "        self.round_lanes_away(shape, t, n);\n        self.cut_doubles(shape, vd, n);",
        ),
    ],
};

/// And for numbers that are shortened to 16 bits.
const SHORT: Slips = Slips {
    file: "crates/xlate/src/fp/products.rs",
    test: LEARNT,
    many: ("LEARNT", "6000"),
    all: &[(
        "what is lost is told if another bit of FPSR is not",
        "fpsr, 1 << INEXACT)",
        "fpsr, 1)",
    )],
};

pub(crate) fn run(root: &Path) -> ExitCode {
    let missed = match all(root) {
        Ok(missed) => missed,
        Err(error) => {
            eprintln!("xtask: slips: {error}");
            return ExitCode::FAILURE;
        }
    };
    let all: usize = SLIPS.iter().map(|slips| slips.all.len()).sum();
    if missed == 0 {
        println!("slips: all {all} found");
        ExitCode::SUCCESS
    } else {
        eprintln!("xtask: slips: {missed} of {all} not found");
        ExitCode::FAILURE
    }
}

/// How many weren't found.
fn all(root: &Path) -> Result<usize, String> {
    let copy = root.join("target/slips");
    copy_tree(root, &copy)?;
    let mut missed = 0;
    for slips in &SLIPS {
        missed += some(root, &copy, slips)?;
    }
    Ok(missed)
}

fn some(root: &Path, copy: &Path, slips: &Slips) -> Result<usize, String> {
    let Slips {
        file, test, many, ..
    } = slips;
    let path = copy.join(file);
    let right = fs::read_to_string(&path).map_err(|e| format!("reading {file}: {e}"))?;
    let write = |text: &str| fs::write(&path, text).map_err(|e| format!("writing {file}: {e}"));
    let test = |more: &[&str]| {
        Command::new("cargo")
            .args(["test", "--quiet", "--locked", "--package=xlate"])
            .args(*test)
            .args(more)
            .env("CARGO_TARGET_DIR", root.join("target/slips-built"))
            .env(many.0, many.1)
            .current_dir(copy)
            .output()
            .map_err(|e| format!("starting cargo: {e}"))
    };
    let mut missed = 0;
    for (what, there, wrong) in slips.all {
        if right.matches(there).count() != 1 {
            return Err(format!("{file} doesn't have this once: {there}"));
        }
        write(&right.replace(there, wrong))?;
        let built = test(&["--no-run"])?;
        if !built.status.success() {
            let said = String::from_utf8_lossy(&built.stderr);
            return Err(format!("with \"{what}\" it doesn't build:\n{said}"));
        }
        let is_found = !test(&[])?.status.success();
        println!("{}: {what}", if is_found { "found" } else { "NOT FOUND" });
        missed += usize::from(!is_found);
    }
    write(&right)?;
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

    /// So whoever changes the code changes the mistakes with it.
    #[test]
    fn each_mistake_has_its_place() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        for slips in &SLIPS {
            let text = fs::read_to_string(root.join(slips.file)).unwrap();
            for (what, there, _) in slips.all {
                assert_eq!(text.matches(there).count(), 1, "{what}: {there}");
            }
        }
    }
}
