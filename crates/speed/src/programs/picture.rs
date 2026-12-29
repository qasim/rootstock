//! What a decoder of pictures or video does without hardware for it: for each square of 8 by 8 pixels the
//! inverse cosine transform, by AV1's steps with 12 bits of each factor, and what comes out is added to the
//! pixels. Every sum and every number made shorter saturates. Each CPU does it with its own instructions.

use crate::Room;
use crate::room::Random;

#[cfg(target_arch = "aarch64")]
mod row {
    #![expect(
        clippy::multiple_unsafe_ops_per_block,
        reason = "each is unsafe only for a CPU without these registers"
    )]

    use core::arch::aarch64::*;

    /// Eight numbers of 16 bits.
    pub(super) type Row = int16x8_t;

    #[inline(always)]
    pub(super) fn sum(a: Row, b: Row) -> Row {
        // SAFETY: every ARM CPU of 64 bits has it.
        unsafe { vqaddq_s16(a, b) }
    }

    #[inline(always)]
    pub(super) fn difference(a: Row, b: Row) -> Row {
        // SAFETY: as above.
        unsafe { vqsubq_s16(a, b) }
    }

    /// `a * c - b * s` and `a * s + b * c`, by 2^12.
    #[inline(always)]
    pub(super) fn turn([a, b]: [Row; 2], c: i16, s: i16) -> [Row; 2] {
        // SAFETY: as above.
        unsafe {
            let factors = vld1_s16([c, s, 0, 0].as_ptr());
            let less = (
                vmlsl_lane_s16::<1>(
                    vmull_lane_s16::<0>(vget_low_s16(a), factors),
                    vget_low_s16(b),
                    factors,
                ),
                vmlsl_high_lane_s16::<1>(vmull_high_lane_s16::<0>(a, factors), b, factors),
            );
            let more = (
                vmlal_lane_s16::<0>(
                    vmull_lane_s16::<1>(vget_low_s16(a), factors),
                    vget_low_s16(b),
                    factors,
                ),
                vmlal_high_lane_s16::<0>(vmull_high_lane_s16::<1>(a, factors), b, factors),
            );
            [less, more].map(|(low, high)| vqrshrn_high_n_s32::<12>(vqrshrn_n_s32::<12>(low), high))
        }
    }

    /// The columns as rows.
    #[inline(always)]
    pub(super) fn turned(rows: [Row; 8]) -> [Row; 8] {
        let [a, b, c, d, e, f, g, h] = rows;
        // SAFETY: as above.
        unsafe {
            let pairs = |a, b| {
                let (a, b) = (vtrn1q_s16(a, b), vtrn2q_s16(a, b));
                (vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b))
            };
            let ((a, b), (c, d), (e, f), (g, h)) =
                (pairs(a, b), pairs(c, d), pairs(e, f), pairs(g, h));
            let fours = |a, b| {
                let (a, b) = (vtrn1q_s32(a, b), vtrn2q_s32(a, b));
                (vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b))
            };
            let ((a, c), (b, d), (e, g), (f, h)) =
                (fours(a, c), fours(b, d), fours(e, g), fours(f, h));
            let [low, high] = [vtrn1q_s64, vtrn2q_s64];
            [
                low(a, e),
                low(b, f),
                low(c, g),
                low(d, h),
                high(a, e),
                high(b, f),
                high(c, g),
                high(d, h),
            ]
            .map(|row| vreinterpretq_s16_s64(row))
        }
    }

    /// The pixels and a sixteenth of the row, rounded.
    #[inline(always)]
    pub(super) fn add(pixels: &mut [u8; 8], row: Row) {
        // SAFETY: as above, and the load and the store are of 8 bytes.
        unsafe {
            let row = vrshrq_n_s16::<4>(row);
            let sum = vaddw_u8(vreinterpretq_u16_s16(row), vld1_u8(pixels.as_ptr()));
            vst1_u8(pixels.as_mut_ptr(), vqmovun_s16(vreinterpretq_s16_u16(sum)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod row {
    #![expect(
        clippy::multiple_unsafe_ops_per_block,
        reason = "each is unsafe only for a CPU without these registers"
    )]

    use core::arch::x86_64::*;

    pub(super) type Row = __m128i;

    #[inline(always)]
    pub(super) fn sum(a: Row, b: Row) -> Row {
        // SAFETY: the program is built for a CPU that has AVX2.
        unsafe { _mm_adds_epi16(a, b) }
    }

    #[inline(always)]
    pub(super) fn difference(a: Row, b: Row) -> Row {
        // SAFETY: as above.
        unsafe { _mm_subs_epi16(a, b) }
    }

    #[inline(always)]
    pub(super) fn turn([a, b]: [Row; 2], c: i16, s: i16) -> [Row; 2] {
        // SAFETY: as above.
        unsafe {
            let (low, high) = (_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b));
            let half = _mm_set1_epi32(1 << 11);
            [[c, -s], [s, c]].map(|[a, b]| {
                let factors = _mm_set1_epi32(i32::from(a as u16) | i32::from(b) << 16);
                let [low, high] = [low, high].map(|part| {
                    let sum = _mm_madd_epi16(part, factors);
                    _mm_srai_epi32::<12>(_mm_add_epi32(sum, half))
                });
                _mm_packs_epi32(low, high)
            })
        }
    }

    #[inline(always)]
    pub(super) fn turned(rows: [Row; 8]) -> [Row; 8] {
        let [a, b, c, d, e, f, g, h] = rows;
        // SAFETY: as above.
        unsafe {
            let pairs = |a, b| (_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b));
            let ((a, b), (c, d), (e, f), (g, h)) =
                (pairs(a, b), pairs(c, d), pairs(e, f), pairs(g, h));
            let fours = |a, b| (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
            let ((a, b), (c, d), (e, f), (g, h)) =
                (fours(a, c), fours(b, d), fours(e, g), fours(f, h));
            let [low, high] = [_mm_unpacklo_epi64, _mm_unpackhi_epi64];
            [
                low(a, e),
                high(a, e),
                low(b, f),
                high(b, f),
                low(c, g),
                high(c, g),
                low(d, h),
                high(d, h),
            ]
        }
    }

    #[inline(always)]
    pub(super) fn add(pixels: &mut [u8; 8], row: Row) {
        // SAFETY: as above, and the load and the store are of 8 bytes.
        unsafe {
            let row = _mm_mulhrs_epi16(row, _mm_set1_epi16(1 << 11));
            let old = _mm_cvtepu8_epi16(_mm_loadl_epi64(pixels.as_ptr().cast()));
            let sum = _mm_add_epi16(row, old);
            _mm_storel_epi64(pixels.as_mut_ptr().cast(), _mm_packus_epi16(sum, sum));
        }
    }
}

use row::{Row, add, difference, sum, turn, turned};

/// Squares of the picture, one beside the other.
const SQUARES: usize = 64;

/// The transform of the eight columns.
#[inline(always)]
fn columns([a, b, c, d, e, f, g, h]: [Row; 8]) -> [Row; 8] {
    let [e1, e0] = turn([a, e], 2896, 2896);
    let [e2, e3] = turn([c, g], 1567, 3784);
    let [o0, o3] = turn([b, h], 799, 4017);
    let [o1, o2] = turn([f, d], 3406, 2276);
    let [e0, e3] = [sum(e0, e3), difference(e0, e3)];
    let [e1, e2] = [sum(e1, e2), difference(e1, e2)];
    let [o3, o2] = [sum(o3, o2), difference(o3, o2)];
    let [o0, o1] = [sum(o0, o1), difference(o0, o1)];
    let [o1, o2] = turn([o2, o1], 2896, 2896);
    [
        sum(e0, o3),
        sum(e1, o2),
        sum(e2, o1),
        sum(e3, o0),
        difference(e3, o0),
        difference(e2, o1),
        difference(e1, o2),
        difference(e0, o3),
    ]
}

/// Adds what the numbers stand for to a square of the picture, whose rows are `SQUARES * 8` pixels long.
#[inline(never)]
fn square(numbers: &[[i16; 8]; 8], picture: &mut [[[u8; 8]; SQUARES]; 8], at: usize) {
    // SAFETY: a row is as large, and any bits are one.
    let rows = numbers.map(|row| unsafe { row.as_ptr().cast::<Row>().read_unaligned() });
    let rows = columns(turned(columns(rows)));
    for (picture, row) in picture.iter_mut().zip(turned(rows)) {
        add(&mut picture[at], row);
    }
}

pub(crate) fn run(_: &mut Room<'_>) -> u64 {
    let mut random = Random(17);
    let mut numbers = [[[0_i16; 8]; 8]; SQUARES];
    for square in &mut numbers {
        for (y, row) in square.iter_mut().enumerate() {
            for (x, number) in row.iter_mut().enumerate() {
                // The higher ones are smaller.
                let most = 1200 >> (x + y);
                *number = (random.next() % (2 * most + 1)) as i16 - most as i16;
            }
        }
    }
    let mut picture = [[[128_u8; 8]; SQUARES]; 8];
    for _ in 0..20_000 {
        for (at, numbers) in numbers.iter_mut().enumerate() {
            square(numbers, &mut picture, at);
            // Another one the next time, or all pixels would be black or white.
            for row in numbers.iter_mut() {
                *row = row.map(|number| -number);
            }
        }
    }
    let rows = picture.as_flattened().as_flattened();
    (rows.iter()).fold(0, |sum, &pixel| sum * 31 % 1_000_003 + u64::from(pixel))
}
