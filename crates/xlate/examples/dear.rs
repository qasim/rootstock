//! Which instructions of real programs cost a multiple of what the others do: `cargo run --release -p xlate --example dear [--places] < LIST`.
//!
//! LIST has a line for each piece of ARM code: where it is in its file, how long it is, both in bytes, the address that it runs at, and the file. The answer has a
//! line for each form of an instruction that costs much, and why, with how often it is there; and with `--places` one for each place.
//!
//! No list says what is dear. Each word goes through the translator, and what comes out says it:
//!
//! - `runtime NAME`: the way that every vCPU takes leads to the runtime, which does the instruction in Rust. For what only some values
//!   lead there, as a number by zero, nothing can be told from the word.
//! - `pair WHY`: a pair of exclusives whose store is done by hand with all other vCPUs kept out, as something came between or is left of it.
//! - `ends the unit`: what follows is in another unit, though the instruction leads there.
//! - `long`: so much code that it is some 25 instructions or more.
//!
//! Tables that lie between functions are no code. A word counts as one of them if there is one near it that is no instruction which our CPU says
//! it has.
//!
//! The units are not those that a system would have: one instruction with three behind it, and for a pair some hundred words around its load.

use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write, stdin, stdout};
use std::ops::Range;

use a64::{BarrierOp, Flow, Inst, decode};
use state::{Features, Plan};
use unit::{Ctx, Hints, NoPeek, Reloc, Stub, Unit};
use xlate::Maker;

/// `add x9, x9, #1`, which has nothing to do with any other.
const PLAIN: u32 = 0x9100_0529;
/// `ldxr x2, [x0]` and `ret`: a unit that has to say that something came between.
const LEFT_OPEN: [u32; 2] = [0xc85f_7c02, 0xd65f_03c0];
/// The words of a page of 16 KiB, as Apple's systems have.
const PAGE: usize = 4096;
/// The words before a load-exclusive, and from it on, that its store is looked for in.
const PAIR: [usize; 2] = [128, 384];
/// Bytes of code.
const LONG: u32 = 100;
/// So many words on each side say whether one is in a table.
const NEAR: usize = 8;

type Way = &'static str;

struct Census {
    maker: Maker,
    ctx: Ctx,
    unit: Unit,
    /// The store that says that something came between a pair.
    says: Vec<u8>,
    /// What came out for a word before, if it is dear.
    dear: HashMap<u32, (Way, String)>,
    /// The words that aren't, a bit for each, by their upper halves: a system has tens of millions.
    plain: HashMap<u32, Box<[u64; 1024]>>,
    /// All load-exclusives.
    pairs: u64,
    /// Those pairs too that go by their value.
    tells_all: bool,
}

impl Census {
    fn new(plan: Plan, ctx: Ctx) -> Result<Census, String> {
        let mut census = Census {
            maker: Maker::new(plan),
            ctx,
            unit: Unit::default(),
            says: Vec::new(),
            dear: HashMap::new(),
            plain: HashMap::new(),
            pairs: 0,
            tells_all: false,
        };
        // `mov byte [REGISTER + DISPLACEMENT], BETWEEN`.
        let code = &census.make(&LEFT_OPEN, 0).code;
        let ends = |at: &usize| code.get(*at) == Some(&state::Cpu::BETWEEN);
        let its = |at: usize| {
            (1..=8).find_map(|back| {
                let from = at.checked_sub(back)?;
                (code[from] == 0xc6).then(|| code[from..=at].to_vec())
            })
        };
        let says = (0..code.len()).filter(ends).find_map(its);
        census.says = says.ok_or("a unit that is left with an open pair doesn't say so")?;
        Ok(census)
    }

    fn make(&mut self, words: &[u32], entry: u32) -> &Unit {
        self.unit = Unit::default();
        let (maker, hints) = (&mut self.maker, &Hints::NONE);
        maker.make(words, entry, self.ctx, hints, &mut NoPeek, &mut self.unit);
        &self.unit
    }

    /// Where the code of a word begins in the unit.
    fn begins(&self, word: u32) -> Option<u32> {
        let mut rows = self.unit.side.iter();
        rows.find(|row| row.word == word).map(|row| row.host)
    }

    /// Whether the word at this place is in the middle of code.
    fn is_code(words: &[u32], at: usize) -> bool {
        let near = &words[at.saturating_sub(NEAR)..words.len().min(at + NEAR + 1)];
        let is_none = |inst| {
            matches!(
                inst,
                Inst::Undefined(_) | Inst::Sve(_) | Inst::Sme(_) | Inst::Amx(_)
            )
        };
        let odd = near.iter().filter(|&&word| is_none(decode(word))).count();
        odd == usize::from(is_none(decode(words[at])))
    }

    fn of_word(&mut self, word: u32) -> Option<(Way, String)> {
        let inst = decode(word);
        self.make(&[word, PLAIN, PLAIN, PLAIN], 0);
        let next = self.begins(1);
        let last = self.unit.exits.first().map(|exit| exit.host);
        let end = next.or(last).unwrap_or(u32::MAX);
        for reloc in &self.unit.relocs {
            // What leads to other code is no work of the runtime's once it has been there.
            if let Reloc::Stub { at, id } = *reloc
                && at < end
                && !matches!(id, Stub::Lookup | Stub::Walk | Stub::Link | Stub::Site)
            {
                let id = format!("{id:?}");
                let id = id.split('(').next().unwrap_or_default();
                return Some(("runtime", id.to_owned()));
            }
        }
        if inst.flow() != Flow::Next {
            return None;
        }
        if !self.unit.used.iter().any(|words| words.contains(&1)) {
            return Some(("ends the unit", String::new()));
        }
        next.is_some_and(|next| next >= LONG)
            .then(|| ("long", String::new()))
    }

    /// Whether the two are done as one, in little code, as RBIT with a CLZ behind it.
    fn fuses(&mut self, word: u32, next: u32) -> bool {
        self.make(&[word, next, PLAIN, PLAIN], 0);
        let is_used = self.unit.used.iter().any(|words| words.contains(&1));
        let is_one = is_used && self.begins(1).is_none();
        is_one && self.begins(2).is_some_and(|next| next < LONG)
    }

    /// Why the store of the load-exclusive at this place goes the strict way, if it does.
    fn of_pair(&mut self, words: &[u32], at: usize, address: u64) -> Option<(Way, String)> {
        // A unit has words of one page.
        let word = (address / 4) as usize % PAGE;
        let from = at - PAIR[0].min(word).min(at);
        let to = words.len().min(at + PAIR[1].min(PAGE - word));
        let words = &words[from..to];
        let near = Near::new(words, at - from, &[]);
        if near.leads.is_empty() {
            return Some(("pair", "no store near it".to_owned()));
        }
        self.make(words, (at - from) as u32);
        let inst = |word: usize| decode(words[word]);
        let (rows, code) = (&self.unit.side, &self.unit.code);
        // Behind what falls through stand the ways out, for words that were there before.
        let mut seen = vec![false; words.len() + 1];
        let mut last = u32::MAX;
        let mut again = |row: &&unit::Row| {
            let is_same = std::mem::replace(&mut last, row.word) == row.word;
            !is_same && std::mem::replace(&mut seen[row.word as usize], true)
        };
        let end = rows.iter().find(|row| again(row));
        let end = end.map_or(code.len(), |row| row.host as usize);
        let said = (0..end).filter(|&at| code[at..].starts_with(&self.says));
        // On the way to a store, and not only on one that goes elsewhere.
        let said = said.filter_map(|at| {
            let word = unit::locate(rows, at as u32)?.word as usize;
            near.leads.contains(&word).then_some(word)
        });
        let said: Vec<_> = said.collect();
        let accesses = near.leads.iter().map(|&word| inst(word));
        let accesses = accesses.filter(|inst| inst.access().is_some() && !is_store(inst));
        let mut between: Vec<_> = accesses.map(|inst| form(&inst)).collect();
        between.dedup();
        let between = between.join("; ");
        let Some(&word) = said.first() else {
            return self
                .tells_all
                .then(|| ("pair", format!("by its value, of: {between}")));
        };
        let others = Near::new(words, at - from, &said);
        let some = if others.leads.is_empty() {
            ""
        } else {
            "on some ways, "
        };
        let inst = inst(word);
        Some(if is_store(&inst) {
            ("pair", format!("{some}something is left of: {between}"))
        } else {
            ("pair", format!("{some}by `{}`, of: {between}", form(&inst)))
        })
    }

    /// `address`: the word's.
    fn of(&mut self, words: &[u32], at: usize, address: u64) -> Option<(Way, String)> {
        let word = words[at];
        if matches!(decode(word), Inst::LoadEx { .. } | Inst::LoadExPair { .. }) {
            self.pairs += 1;
            return self.of_pair(words, at, address);
        }
        let (place, bit) = ((word & 0xffff) as usize / 64, 1 << (word % 64));
        let known = self.plain.get(&(word >> 16));
        if known.is_some_and(|plain| plain[place] & bit != 0) {
            return None;
        }
        if let Some(known) = self.dear.get(&word).cloned() {
            let is_one = known.0 == "long"
                && words
                    .get(at + 1)
                    .is_some_and(|&next| self.fuses(word, next));
            return (!is_one).then_some(known);
        }
        if let Some(found) = self.of_word(word) {
            self.dear.insert(word, found);
            return self.of(words, at, address);
        }
        let plain = self.plain.entry(word >> 16);
        plain.or_insert_with(|| Box::new([0; 1024]))[place] |= bit;
        None
    }
}

fn is_store(inst: &Inst) -> bool {
    matches!(inst, Inst::StoreEx { .. } | Inst::StoreExPair { .. })
}

/// Where an instruction leads to in these words, a call to what comes behind it.
fn ways(words: &[u32], at: usize) -> impl Iterator<Item = usize> {
    let (next, by) = match decode(words[at]).flow() {
        Flow::Next | Flow::Call(_) | Flow::CallReg => (true, None),
        Flow::Jump(by) => (false, Some(by)),
        Flow::Cond(by) => (true, Some(by)),
        Flow::JumpReg | Flow::Ret | Flow::Exception => (false, None),
    };
    let there = by.and_then(|by| at.checked_add_signed((by / 4) as isize));
    let all = next.then_some(at + 1).into_iter().chain(there);
    let len = words.len();
    all.filter(move |&at| at < len)
}

/// What comes behind a load-exclusive, up to a store-exclusive, another load-exclusive or CLREX on each way.
struct Near {
    /// The words from which some way leads to a store, and the stores, sorted.
    leads: Vec<usize>,
}

impl Near {
    /// Without the ways through the words `but`.
    fn new(words: &[u32], load: usize, but: &[usize]) -> Near {
        let inst = |at: usize| decode(words[at]);
        let is_end = |inst: &Inst| {
            let clears = matches!(
                inst,
                Inst::Barrier {
                    op: BarrierOp::Clrex,
                    ..
                }
            );
            clears
                || is_store(inst)
                || matches!(inst, Inst::LoadEx { .. } | Inst::LoadExPair { .. })
        };
        let mut seen = vec![false; words.len()];
        let mut left: Vec<_> = ways(words, load).collect();
        let mut near = Vec::new();
        while let Some(at) = left.pop() {
            if std::mem::replace(&mut seen[at], true) || but.contains(&at) {
                continue;
            }
            near.push(at);
            if !is_end(&inst(at)) {
                left.extend(ways(words, at));
            }
        }
        near.sort_unstable();
        let mut leads: Vec<_> = near.iter().map(|&at| is_store(&inst(at))).collect();
        loop {
            let mut changed = false;
            for place in (0..near.len()).rev() {
                if leads[place] || is_end(&inst(near[place])) {
                    continue;
                }
                let to = |at| near.binary_search(&at).is_ok_and(|at| leads[at]);
                leads[place] = ways(words, near[place]).any(to);
                changed |= leads[place];
            }
            if !changed {
                break;
            }
        }
        let leads = near.into_iter().zip(leads);
        Near {
            leads: leads
                .filter_map(|(at, leads)| leads.then_some(at))
                .collect(),
        }
    }
}

/// An instruction without its registers' numbers and its constants.
fn form(inst: &Inst) -> String {
    let text = inst.to_string();
    if matches!(inst, Inst::Undefined(_)) {
        return "undefined".to_owned();
    }
    let mut form = String::new();
    let is_part = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut rest = text.as_str();
    while let Some(first) = rest.chars().next() {
        let end = if is_part(first) {
            rest.find(|c| !is_part(c)).unwrap_or(rest.len())
        } else {
            first.len_utf8()
        };
        let (part, behind) = rest.split_at(end);
        rest = behind;
        let is_first = form.is_empty();
        let digits = part.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        let letters = part.len() - digits.len();
        let is_number = !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit());
        match part {
            _ if is_first => form.push_str(part),
            "xzr" => form.push('x'),
            "wzr" => form.push('w'),
            _ if part.starts_with("0x") || letters == 0 && is_number => {
                if !form.ends_with('#') {
                    form.push('#');
                }
            }
            _ if letters == 1 && is_number => form.push_str(&part[..1]),
            "-" | "#" => {}
            _ => form.push_str(part),
        }
    }
    form
}

/// A piece of a file.
struct Piece<'a> {
    bytes: Range<u64>,
    address: u64,
    file: &'a str,
}

fn piece(line: &str) -> Option<Piece<'_>> {
    let mut parts = line.splitn(4, ' ');
    let mut number = || parts.next()?.parse::<u64>().ok();
    let (from, len, address) = (number()?, number()?, number()?);
    Some(Piece {
        bytes: from..from.checked_add(len)?,
        address,
        file: parts.next()?,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |name: &str| args.iter().any(|arg| arg == name);
    let features = if has("--old-cpu") {
        Features::default()
    } else {
        Features::AVX512.with(Features::SHA).with(Features::GFNI)
    };
    let ctx = if has("--kernel") {
        Ctx::EL1
    } else {
        Ctx::default()
    };
    let mut census = Census::new(Plan::new(features), ctx)?;
    census.tells_all = has("--all-pairs");
    let mut forms: BTreeMap<(Way, String, String), u64> = BTreeMap::new();
    let mut all = 0_u64;
    let mut list = String::new();
    stdin().read_to_string(&mut list)?;
    let mut out = std::io::BufWriter::new(stdout().lock());
    let mut open: Option<(&str, File)> = None;
    for line in list.lines() {
        let piece = piece(line).ok_or_else(|| format!("OFFSET LENGTH ADDRESS FILE, not {line}"))?;
        if open.as_ref().is_none_or(|(name, _)| *name != piece.file) {
            let file =
                File::open(piece.file).map_err(|error| format!("{}: {error}", piece.file))?;
            open = Some((piece.file, file));
        }
        let Some((_, file)) = &mut open else { continue };
        file.seek(SeekFrom::Start(piece.bytes.start))?;
        let len = (piece.bytes.end - piece.bytes.start) / 4;
        let mut bytes = vec![0; usize::try_from(len * 4)?];
        file.read_exact(&mut bytes)?;
        let (words, _) = bytes.as_chunks::<4>();
        let words: Vec<_> = words.iter().map(|&word| u32::from_le_bytes(word)).collect();
        all += len;
        for at in 0..words.len() {
            let address = piece.address + 4 * at as u64;
            let Some((way, what)) = census.of(&words, at, address) else {
                continue;
            };
            if !Census::is_code(&words, at) {
                continue;
            }
            let form = form(&decode(words[at]));
            if has("--places") {
                writeln!(
                    out,
                    "at\t{address:#x}\t{way} {what}\t{form}\t{}",
                    piece.file
                )?;
            }
            *forms.entry((way, what, form)).or_default() += 1;
        }
    }
    let mut forms: Vec<_> = forms.into_iter().collect();
    forms.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    writeln!(out, "all\t{all}\nexclusives\t{}", census.pairs)?;
    for ((way, what, form), count) in forms {
        writeln!(out, "form\t{count}\t{way} {what}\t{form}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LDXR: u32 = 0xc85f_7c02; // ldxr x2, [x0]
    const STXR: u32 = 0xc803_7c02; // stxr w3, x2, [x0]
    const STR: u32 = 0xf900_0c29; // str x9, [x1, #24]
    const CBNZ: u32 = 0x35ff_ffc3; // cbnz w3, -8
    const RET: u32 = 0xd65f_03c0;
    const LDR: u32 = 0xf940_1044; // ldr x4, [x2, #32]
    const ADD: u32 = 0x8b04_0042; // add x2, x2, x4
    const CBZ: u32 = 0xb400_0084; // cbz x4, +16
    const BL: u32 = 0x9400_0100; // bl +1024
    const MOV: u32 = 0xaa1f_03e4; // mov x4, xzr

    #[test]
    fn what_the_translator_does_in_a_dear_way_is_found_without_a_list() -> Result<(), String> {
        let mut census = Census::new(Plan::new(Features::default()), Ctx::default())?;
        assert_eq!(census.of(&[PLAIN, RET], 0, 0x100), None);
        assert_eq!(census.of(&[LDXR, PLAIN, STXR, CBNZ, RET], 0, 0x100), None);
        assert_eq!(census.of(&[LDXR, STR, STXR, RET], 0, 0x100), None);
        let found = census.of(&[LDXR, LDR, BL, STXR, RET], 0, 0x100);
        let why = "by `bl #`, of: ldr x, [x, #]";
        assert_eq!(found, Some(("pair", why.to_owned())));
        // The value goes up by what was loaded, or a load has only a say in whether it goes up.
        let found = census.of(&[LDXR, LDR, ADD, STXR, RET], 0, 0x100);
        let why = "something is left of: ldr x, [x, #]";
        assert_eq!(found, Some(("pair", why.to_owned())));
        assert_eq!(
            census.of(&[LDXR, LDR, CBZ, MOV, STXR, RET, RET], 0, 0x100),
            None
        );
        // The store may stand before its load, where a compiler has turned the loop.
        let back = 0x17ff_fffb; // b -20
        let found = census.of(&[ADD, STXR, RET, LDXR, LDR, back], 3, 0x100);
        assert_eq!(found, Some(("pair", why.to_owned())));
        // cbz x4, +8
        let found = census.of(&[LDXR, 0xb400_0044, BL, STXR, RET], 0, 0x100);
        let why = "on some ways, by `bl #`, of: ";
        assert_eq!(found, Some(("pair", why.to_owned())));
        // The next page.
        let found = census.of(&[LDXR, PLAIN, STXR, RET], 0, 0x3ff8);
        assert_eq!(found, Some(("pair", "no store near it".to_owned())));
        // rbit x9, x9; clz x9, x9
        assert_eq!(census.of(&[0xdac0_0129, 0xdac0_1129, RET], 0, 0x100), None);
        let found = census.of(&[0xdac0_0129, PLAIN, RET], 0, 0x100);
        assert_eq!(found, Some(("long", String::new())));
        // udf #0
        let found = census.of(&[0], 0, 0x100);
        assert_eq!(found, Some(("runtime", "Undefined".to_owned())));
        Ok(())
    }

    #[test]
    fn a_table_between_functions_is_no_code() {
        assert!(Census::is_code(&[PLAIN, STXR, RET], 1));
        assert!(!Census::is_code(&[PLAIN, STXR, RET, 0x0000_1234], 1));
        assert!(
            Census::is_code(&[PLAIN, 0, RET], 1),
            "alone it is one that is to fault"
        );
    }

    #[test]
    fn a_form_has_no_numbers_of_its_own() {
        let form = |word| form(&decode(word));
        assert_eq!(form(STR), "str x, [x, #]");
        assert_eq!(form(0x4e21_1c83), "and v.16b, v.16b, v.16b");
        assert_eq!(form(0x9100_03fd), "add x, sp, #");
    }
}
