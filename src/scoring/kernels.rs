//! Four-key comparisons on platforms with baseline vector instructions.
//! Loads never cross the key slice, including for unaligned Q16 rows.
use crate::Token;

#[inline]
pub(super) fn small_find(mut keys: &[u8], id: Token) -> Option<usize> {
    let mut skipped = 0;
    while keys.len() >= 16 {
        let block: &[u8; 16] = keys[..16].try_into().unwrap();
        if let Some(index) = four(block, id) {
            return Some(skipped + index);
        }
        skipped += 4;
        keys = &keys[16..];
    }
    keys.as_chunks::<4>()
        .0
        .iter()
        .position(|key| u32::from_le_bytes(*key) == id)
        .map(|pos| pos + skipped)
}

#[inline]
fn four(bytes: &[u8; 16], id: Token) -> Option<usize> {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is enabled and vld1q_u8 reads exactly 16 valid bytes.
        unsafe {
            let keys = vreinterpretq_u32_u8(vld1q_u8(bytes.as_ptr()));
            let hits = vceqq_u32(keys, vdupq_n_u32(id));
            let mask = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(hits)));
            if mask == 0 {
                return None;
            }
            Some(mask.trailing_zeros() as usize / 16)
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: x86-64 includes SSE2. The unaligned load covers this block.
        unsafe {
            let keys = _mm_loadu_si128(bytes.as_ptr().cast());
            let mask = _mm_movemask_epi8(_mm_cmpeq_epi32(keys, _mm_set1_epi32(id as i32)));
            if mask == 0 {
                return None;
            }
            Some(mask.trailing_zeros() as usize / 4)
        }
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )))]
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .position(|key| u32::from_le_bytes(*key) == id)
}

#[inline]
pub(super) fn prefetch(row: &[u8]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the validated state points into a live snapshot. PRFM is a hint.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{ptr}]",ptr=in(reg) row.as_ptr(),options(nostack,readonly,preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE prefetch accepts this in-bounds address.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(row.as_ptr().cast());
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = row;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_rows_match_scalar_on_unaligned_input() {
        let ids = [1, 0x80000000, 127, 42, 0xdeadbeef, 13, 65537, 512];
        for padding in 0..16 {
            let mut storage = vec![0; padding];
            for id in ids {
                storage.extend_from_slice(&u32::to_le_bytes(id));
            }
            for count in 0..=ids.len() {
                let keys = &storage[padding..padding + count * 4];
                for id in ids.into_iter().chain([0, 31, u32::MAX]) {
                    assert_eq!(
                        small_find(keys, id),
                        ids[..count].iter().position(|key| *key == id)
                    );
                }
            }
        }
    }
}
