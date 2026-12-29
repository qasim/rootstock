//! Stores that several share. Each in turn wants more than there is, always something new, and the others go on with the few things that they
//! have. Whoever it is, he gets on, and they mostly find theirs again: what goes is in proportion to what is new.
use super::*;

/// What each of the others goes round.
const FEW: u64 = 3;

/// The kernel, and two programs. Of the pages of one, no two are in one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum User {
    Kernel,
    One,
    Other,
}

const ALL: [User; 3] = [User::Kernel, User::One, User::Other];

impl User {
    fn page(self, n: u64) -> Key {
        let at = (self as u64) << 20 | (n + 1);
        Key {
            ctx: if self == User::Kernel { EL1 } else { EL0 },
            ..key(at, at << 19)
        }
    }

    fn space(self) -> SpaceId {
        SpaceId::own(self as u16, 0)
    }
}

/// What is short.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Short {
    Code,
    Notes,
    Records,
    Marks,
}

/// Has a unit for the first word of a page. How often there was no room, if there was none.
fn have(b: &Bench, page: Key) -> Option<u32> {
    let cache = &b.cache;
    let own = |pages: &mut [Asked]| all(pages);
    if cache.find(0, &page, 0, cache.now(), own).is_some() {
        return None;
    }
    let unit = image(&piece(0, 0));
    let mut tries = 0;
    for _ in 0..1000 {
        let missing = match cache.place(page, cache.now(), None, &unit, &b.at) {
            Ok(_) => return Some(tries),
            Err(PlaceError::Later) => continue,
            Err(PlaceError::Full(missing)) => missing,
            Err(error) => panic!("{error:?}"),
        };
        let moment = cache.make_room(&page, missing, tries, &mut || false);
        tries += 1;
        for turn in 0.. {
            cache.quiet(0);
            if cache.passed(moment) {
                break;
            }
            assert!(turn < 10, "{moment:?} never comes");
        }
    }
    panic!("{page:?} never finds room");
}

#[test]
fn whoever_wants_all_the_room_gets_on_and_leaves_the_others_theirs() {
    // Much of the notes is for all together, and grows by large pieces.
    for (short, room, rounds) in [
        (Short::Code, 60, 300),
        (Short::Notes, 2000, 3000),
        (Short::Records, 60, 300),
        (Short::Marks, 60, 300),
    ] {
        for greedy in ALL {
            let code = if short == Short::Notes { 1 << 20 } else { CODE };
            let (b, _) = marking_in(bench_of(code));
            // The others are nowhere.
            b.cache.away(1);
            if short == Short::Notes {
                for n in 0..room {
                    have(&b, greedy.page(rounds + n));
                }
            }
            {
                let mut inner = b.cache.inner.lock();
                let inner = &mut *inner;
                match short {
                    Short::Code => {}
                    Short::Notes => inner.most_notes = inner.noted(),
                    Short::Records => inner.records.leave(room as usize),
                    Short::Marks => inner.runs.as_mut().unwrap().leave(room as usize),
                }
            }
            let (mut missed, mut most) = ([0; 3], 0);
            for round in 0..rounds {
                for user in ALL {
                    b.cache.go_to(0, user.space());
                    let pages = if user == greedy {
                        round..round + 1
                    } else {
                        0..FEW
                    };
                    for n in pages {
                        if let Some(tries) = have(&b, user.page(n)) {
                            missed[user as usize] += 1;
                            most = most.max(tries);
                        }
                    }
                }
            }
            assert!(most <= 2, "{short:?}, {greedy:?}: {most} tries");
            for user in ALL {
                let few = if user == greedy {
                    rounds
                } else {
                    rounds * FEW / 20
                };
                let its = missed[user as usize];
                assert!(its <= few, "{short:?}, {greedy:?}: {user:?} missed {its}");
            }
        }
    }
}

/// A vCPU asks for its table again only once some have gone. One context after another wants its first, and there is room for sixteen.
#[test]
fn a_context_in_use_keeps_its_lookup_table_while_others_want_theirs() {
    let b = bench();
    b.cache.quiet(0);
    let own = |n: u32| Ctx(n << 8);
    let (mut table, mut dropped, mut lost) = (b.cache.table(own(0)), b.cache.tables_dropped(), 0);
    let first = table;
    for n in 1..=200 {
        let mut tries = 0;
        while b.cache.table(own(n)).is_none() {
            assert!(tries < 2, "context {n} gets none");
            b.cache.drop_table(own(n));
            b.cache.quiet(0);
            tries += 1;
        }
        if b.cache.tables_dropped() != dropped {
            dropped = b.cache.tables_dropped();
            let now = b.cache.table(own(0));
            lost += u32::from(now != table);
            table = now;
        }
    }
    // Of the first sixteen it is the oldest.
    assert!(first.is_some() && lost <= 1, "it went {lost} times");
}
