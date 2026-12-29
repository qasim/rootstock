//! Every immediate and operation of every instruction against what a real ARM chip did with it.
//!
//! Each test takes some of the recorded forms. With all of them it is a few minutes of work, for after a
//! change to a recipe:
//!
//! ```sh
//! FORMS_EVERY=1 cargo nextest run --profile long --release -p xlate --test forms
//! ```
#![cfg(target_arch = "x86_64")]

use std::env;
use std::error::Error;

use a64_tests::Machine;
use a64_tests::answers::Group;
use a64_tests::forms::compare;
use a64_tests::table::Table;
use by_hand::Translator;
use run_user::{Tester, features};
use state::{Features, Plan};

mod told;

use told::Told;

/// Compares one form in `every`, or in as many as the environment's `FORMS_EVERY` says.
fn hold(group: Group, by_hand: bool, every: u32) -> Result<(), Box<dyn Error>> {
    let table = Table::new();
    // What every CPU has, and all that this one has: other registers, and other code. Both for either guest. They
    // take turns.
    let plans = [Features::default(), features()].map(|features| {
        [
            Plan::new(features),
            Plan::for_macos(features),
            Plan::for_wide(features),
        ]
    });
    let plans = plans.as_flattened();
    let turns = plans.len() as u32;
    let mut wrong = 0;
    for (turn, plan) in (0..).zip(plans) {
        let translator = Translator::new(plan.clone());
        let mut tester: Box<dyn Machine> = if by_hand {
            Box::new(Tester::by_hand(translator, plan.clone())?)
        } else {
            // Those that flush denormal numbers run with x86's own modes for them as well.
            Box::new(Told(Tester::new(translator, plan.clone())?))
        };
        let (first, step) = match env::var("FORMS_EVERY") {
            Ok(every) => (0, every.parse()?),
            Err(_) => (turn * every, turns * every),
        };
        let mut scores = compare(&mut *tester, &table, group, first, step)?;
        // The chip's kernel had addresses of 47 bits, and this one of 48.
        scores.retain(|score| !(plan.wide && score.name.starts_with("XPAC")));
        let sum = |of: fn(&a64_tests::forms::Score) -> usize| scores.iter().map(of).sum::<usize>();
        let (forms, unknown) = (sum(|s| s.forms as usize), sum(|s| s.unknown as usize));
        let nearly = sum(|s| s.nearly as usize);
        for score in scores.iter().filter(|score| !score.wrong.is_empty()) {
            let (name, numbers) = (score.name, &score.wrong);
            let some = &numbers[..numbers.len().min(40)];
            println!(
                "{name}: {} of {} wrong: {some:?}",
                numbers.len(),
                score.forms
            );
            println!("{}", score.example.as_deref().unwrap_or_default());
        }
        for score in scores.iter().filter(|score| score.nearly != 0) {
            println!("{}: {} of {} nearly", score.name, score.nearly, score.forms);
        }
        for score in scores.iter().filter(|score| score.unknown != 0) {
            println!(
                "{}: {} of {} unknown",
                score.name, score.unknown, score.forms
            );
        }
        println!(
            "{group:?}, plan {}, {:?}: {forms} forms, {unknown} unknown, {nearly} nearly",
            plan.id, plan.features
        );
        wrong += sum(|s| s.wrong.len());
    }
    assert_eq!(wrong, 0, "see above");
    Ok(())
}

#[test]
fn integer_forms() -> Result<(), Box<dyn Error>> {
    hold(Group::Integer, false, 16)
}

#[test]
fn memory_forms() -> Result<(), Box<dyn Error>> {
    hold(Group::Memory, false, 16)
}

#[test]
fn memory_forms_by_hand() -> Result<(), Box<dyn Error>> {
    hold(Group::Memory, true, 64)
}

#[test]
fn float_forms() -> Result<(), Box<dyn Error>> {
    hold(Group::Float, false, 16)
}

#[test]
fn vector_forms() -> Result<(), Box<dyn Error>> {
    hold(Group::Vector, false, 8)
}
