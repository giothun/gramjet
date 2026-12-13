//! The file stores token end offsets, a linear-probing ID table and UTF-8 bytes.
//! This avoids rebuilding a heap allocation per token when opening the model.
use crate::{SPECIAL, Token, UNK, Vocabulary, format::word, invalid};
use std::io::{self, Write};

const FREE: u32 = u32::MAX;

fn slot_count(count: usize) -> usize {
    count + count / 2 + 1
}

// Fixed across processes and platforms. Always compare bytes on a hit.
fn bucket(text: &str, slots: usize) -> usize {
    let mut hash = 0xcbf29ce484222325_u64;
    for byte in text.bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    // Finalize before range reduction so short words spread over the table.
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51afd7ed558ccd);
    hash ^= hash >> 33;
    ((u128::from(hash) * slots as u128) >> 64) as usize
}

pub(crate) struct Dictionary {
    pub count: usize,
    offsets: usize,
    slots: usize,
    strings: usize,
}

impl Dictionary {
    pub fn write(vocabulary: Vocabulary, mut output: impl Write, start: usize) -> io::Result<Self> {
        let count = vocabulary.len();
        let size = u32::try_from(count).map_err(|_| invalid("too many words"))?;
        let mut table = vec![FREE; slot_count(count)];
        output.write_all(&size.to_le_bytes())?;
        let mut end = 0;
        output.write_all(&0u32.to_le_bytes())?;
        for (index, token) in vocabulary.iter().enumerate() {
            end += token.len();
            let offset =
                u32::try_from(end).map_err(|_| invalid("vocabulary strings exceed 4 GiB"))?;
            output.write_all(&offset.to_le_bytes())?;
            let mut slot = bucket(token, table.len());
            while table[slot] != FREE {
                slot += 1;
                if slot == table.len() {
                    slot = 0;
                }
            }
            table[slot] = index as Token;
        }
        for id in table {
            output.write_all(&id.to_le_bytes())?;
        }
        for token in vocabulary {
            output.write_all(token.as_bytes())?;
        }
        Ok(Self::layout(start, count))
    }

    fn layout(start: usize, count: usize) -> Self {
        let offsets = start + 4;
        let slots = offsets + (count + 1) * 4;
        Self {
            count,
            offsets,
            slots,
            strings: slots + slot_count(count) * 4,
        }
    }

    pub fn parse(data: &[u8], start: usize) -> io::Result<Self> {
        if data.len() - start < 4 {
            return Err(invalid("missing vocabulary"));
        }
        let count = word(data, start) as usize;
        if count < SPECIAL.len() || count > (data.len() - start) / 10 {
            return Err(invalid("invalid vocabulary size"));
        }
        let dictionary = Self::layout(start, count);
        if dictionary.strings > data.len() || word(data, dictionary.offsets) != 0 {
            return Err(invalid("invalid vocabulary offsets"));
        }
        let mut previous = 0;
        for id in 0..count {
            let end = word(data, dictionary.offsets + 4 * (id + 1)) as usize;
            if end <= previous || end > data.len() - dictionary.strings {
                return Err(invalid("invalid token boundary"));
            }
            let bytes = &data[dictionary.strings + previous..dictionary.strings + end];
            let text = std::str::from_utf8(bytes).map_err(|_| invalid("invalid word encoding"))?;
            if SPECIAL.get(id).is_some_and(|&reserved| reserved != text) {
                return Err(invalid("missing special token"));
            }
            previous = end;
        }
        if previous != data.len() - dictionary.strings {
            return Err(invalid("trailing bytes"));
        }
        let mut seen = vec![false; count];
        for slot in 0..slot_count(count) {
            let id = word(data, dictionary.slots + 4 * slot);
            if id != FREE {
                if id as usize >= count || seen[id as usize] {
                    return Err(invalid("invalid vocabulary slot"));
                }
                seen[id as usize] = true;
            }
        }
        if seen.contains(&false) {
            return Err(invalid("incomplete vocabulary index"));
        }
        Ok(dictionary)
    }

    #[inline]
    fn bytes<'a>(&self, data: &'a [u8], id: Token) -> &'a [u8] {
        let offset = self.offsets + 4 * id as usize;
        let start = word(data, offset) as usize;
        let end = word(data, offset + 4) as usize;
        &data[self.strings + start..self.strings + end]
    }

    pub fn token<'a>(&self, data: &'a [u8], id: Token) -> Option<&'a str> {
        if id as usize >= self.count {
            return None;
        }
        std::str::from_utf8(self.bytes(data, id)).ok()
    }

    #[inline]
    pub fn id(&self, data: &[u8], text: &str) -> Token {
        let size = slot_count(self.count);
        let mut slot = bucket(text, size);
        loop {
            let id = word(data, self.slots + 4 * slot);
            if id == FREE {
                return UNK;
            }
            if self.bytes(data, id) == text.as_bytes() {
                return id;
            }
            slot += 1;
            if slot == size {
                slot = 0;
            }
        }
    }
}
