//! What a unit takes from the allocator until it is placed and kept: what a host has to have free.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The monitor's gives no block that is larger.
fn block(layout: Layout) -> usize {
    let bytes = layout.size().max(layout.align()).max(16);
    bytes.next_power_of_two()
}

// SAFETY: the system's allocator does it all.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let bytes = BYTES.fetch_add(block(layout), Relaxed) + block(layout);
        MOST.fetch_max(bytes, Relaxed);
        // SAFETY: the caller's word.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        BYTES.fetch_sub(block(layout), Relaxed);
        // SAFETY: the caller's word.
        unsafe { System.dealloc(at, layout) }
    }
}

#[cfg(test)]
mod tests {
    use std::ptr::NonNull;

    use a64::{Inst, decode};
    use a64_tests::random::Random;
    use a64_tests::table::Table;
    use by_hand::Translator;
    use cache::store::{Act, File, Identity, Kept, PageDigest, Room, Sink};
    use cache::{Addresses, Area, Cache, Image, Key, Level};
    use runtime::{Hints, Translate};
    use state::{Features, Plan};
    use unit::{Ctx, Stub, Unit};
    use xlate::MOST_BYTES;

    use super::*;

    const RET: u32 = 0xd65f_03c0;
    /// Of a page.
    const WORDS: usize = 4096;

    struct At(u64);

    impl Addresses for At {
        fn stub(&self, _: Stub, _: Ctx) -> Option<u64> {
            Some(self.0)
        }
        fn known(&self, _: u32, _: Ctx) -> Option<u64> {
            Some(self.0)
        }
    }

    struct Nothing;

    impl File for Nothing {
        fn size(&self) -> usize {
            0
        }
        fn read(&self, _: usize, _: &mut [u8]) -> bool {
            false
        }
    }

    impl Sink for Nothing {
        fn ready(&self) -> bool {
            false
        }
        fn hand(&self, _: Vec<Act>) {}
    }

    /// Memory for a cache's areas, one after the other: whoever has had it before has to be gone.
    struct Memory(NonNull<u8>);

    impl Memory {
        const AREA: usize = 1 << 20;

        fn new() -> Memory {
            #[repr(C, align(4096))]
            #[derive(Clone)]
            struct Page([u8; 4096]);
            let memory = Vec::leak(vec![Page([0; 4096]); 4 * Memory::AREA / 4096]);
            Memory(NonNull::from(memory).cast())
        }

        fn at(&self) -> u64 {
            self.0.as_ptr() as u64
        }

        fn area(&self, number: usize) -> Area {
            assert!(number < 4);
            // SAFETY: there are four.
            let write = unsafe { self.0.add(number * Memory::AREA) };
            // SAFETY: leaked, so it lives for ever, and nobody else has it.
            unsafe { Area::new(write, write.as_ptr() as u64, Memory::AREA) }.unwrap()
        }
    }

    /// The bytes that a page's first unit takes at most at once.
    fn taken(memory: &Memory, plan: &Plan, ctx: Ctx, words: &[u32], table: &[u8]) -> usize {
        let level = |first| Level {
            code: memory.area(first),
            tables: memory.area(first + 1),
        };
        let cache = Cache::new(level(0), level(2), 1, 16);
        let identity = Identity {
            units: 0,
            settings: 0,
            cpu: 0,
            guest: 0,
        };
        let kept = Kept::open(&Nothing, identity, Room::of(1 << 28));
        let tagged: Vec<u16> = (0..words.len() as u16).collect();
        let hints = Hints {
            tagged: &tagged,
            ..Hints::NONE
        };
        let mut translator = Translator::new(plan.clone());
        let mut peek = |at: i64, to: &mut [u8]| {
            let from = usize::try_from(at - 4 * WORDS as i64).ok();
            let from = from.and_then(|from| table.get(from..from + to.len()));
            from.map(|from| to.copy_from_slice(from)).is_some()
        };
        let key = Key {
            frame: 0,
            va_page: 0,
            ctx,
        };
        let before = BYTES.load(Relaxed);
        MOST.store(before, Relaxed);
        let mut unit = Unit::default();
        assert!(translator.translate(words, 0, ctx, &hints, &mut peek, &mut unit));
        let made = Image::new(&unit, words).unwrap();
        cache
            .place(key, cache.now(), None, &made, &At(memory.at()))
            .unwrap();
        kept.add(PageDigest(0), ctx, 0, &made);
        MOST.load(Relaxed) - before
    }

    /// A page of switches, as many as there is room for, and their one table: 256 cases, each at another place.
    fn switches() -> (Vec<u32>, Vec<u8>) {
        let words = (0..WORDS as u32).map(|word| match word % 6 {
            _ if word as usize == WORDS - 1 => RET,
            0 => 0x7103_fc1f,                                  // cmp w0, #255
            1 => 0x5400_0008 | (WORDS as u32 - 1 - word) << 5, // b.hi, to the last word
            2 => 0x1000_0009 | (WORDS as u32 - word) << 5,     // adr x9, to behind the page
            3 => 0xb8a0_7930,                                  // ldrsw x16, [x9, x0, lsl #2]
            4 => 0x8b09_0210,                                  // add x16, x16, x9
            _ => 0xd61f_0200,                                  // br x16
        });
        let cases = (0..256).map(|case| 16 * case - 4 * WORDS as i32);
        (words.collect(), cases.flat_map(i32::to_le_bytes).collect())
    }

    /// Units of 512 instructions, of one kind each, and one of switches.
    #[test]
    fn a_unit_takes_no_more_than_is_said() {
        let every = Features::AVX512.with(Features::GFNI).with(Features::SHA);
        let plans = [
            Plan::new(Features::default()),
            Plan::new(every),
            Plan::for_macos(Features::default()),
            Plan::for_macos(every),
            Plan::for_wide(every),
        ];
        let memory = Memory::new();
        let mut worst = Vec::new();
        let mut all = |name: &str, words: &[u32], table: &[u8]| {
            for plan in &plans {
                for ctx in [Ctx::TBI, Ctx::EL1] {
                    worst.push((taken(&memory, plan, ctx, words, table), name.to_string()));
                }
            }
        };
        let (words, table) = switches();
        all("switches", &words, &table);
        let mut random = Random(0);
        for leaf in Table::new().leaves.iter().filter(|leaf| leaf.decoded()) {
            let kind = || random.word() & !(leaf.mask | leaf.loose) | leaf.value;
            let sound = |word: &u32| !matches!(decode(*word), Inst::Undefined(_));
            let kinds = std::iter::repeat_with(kind).take(2 * WORDS).filter(sound);
            let words: Vec<u32> = kinds.take(WORDS - 1).chain([RET]).collect();
            all(leaf.name, &words, &[]);
        }
        worst.sort_unstable_by(|a, b| b.cmp(a));
        println!("{:?}", &worst[..12]);
        let switches = worst.iter().find(|(_, name)| name == "switches");
        println!("{switches:?}");
        assert!(worst[0].0 <= MOST_BYTES, "{:?}", worst[0]);
    }
}
