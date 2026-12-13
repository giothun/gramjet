use super::*;
use memmap2::Mmap;
use std::{fs::File, path::Path};

impl ScoringModel {
    /// Inspect only the file signature. Loading still validates the full snapshot.
    pub fn is_snapshot(path: impl AsRef<Path>) -> io::Result<bool> {
        use std::io::Read;
        let mut signature = [0; 8];
        File::open(path)?.read_exact(&mut signature)?;
        Ok(&signature == MAGIC)
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::parse(Storage::Owned(std::fs::read(path)?))
    }

    /// # Safety
    /// The file must remain immutable and untruncated while the mapping is live.
    pub unsafe fn map(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the caller guarantees immutability for the mapping lifetime.
        Self::parse(Storage::Mapped(unsafe { Mmap::map(&file)? }))
    }

    fn parse(data: Storage) -> io::Result<Self> {
        if data.len() < HEADER
            || &data[..8] != MAGIC
            || word(&data, 8) != crc32fast::hash(&data[12..])
        {
            return Err(invalid("invalid scoring snapshot or checksum"));
        }
        let order = data[12] as usize;
        let precision = match data[13] {
            2 => Precision::Q16,
            4 => Precision::F32,
            _ => return Err(invalid("unknown precision")),
        };
        let index = match data[14] {
            0 => Index::Sorted,
            1 => Index::Probing,
            _ => return Err(invalid("unknown index")),
        };
        let states = word(&data, 16) as usize;
        let slots = word(&data, 20) as usize;
        let begin = word(&data, 24);
        let stride = 8 + precision.width();
        if !(1..=crate::MAX_ORDER).contains(&order)
            || begin as usize >= states
            || (states as u64 + 1 + slots as u64) * stride as u64 > (data.len() - HEADER) as u64
        {
            return Err(invalid("invalid scoring dimensions"));
        }
        let entries = HEADER + (states + 1) * stride;
        let vocabulary = Dictionary::parse(&data, entries + slots * stride)?;
        let model = Self {
            data,
            vocabulary,
            order,
            begin,
            states,
            entries,
            stride,
            precision,
            index,
        };
        model.validate(slots)?;
        Ok(model)
    }

    fn validate(&self, slots: usize) -> io::Result<()> {
        if word(&self.data, HEADER) != 0
            || word(&self.data, self.entries - self.stride) as usize != slots
        {
            return Err(invalid("invalid scoring boundaries"));
        }
        for state in 0..self.states {
            let row = HEADER + state * self.stride;
            let start = word(&self.data, row) as usize;
            let end = word(&self.data, row + self.stride) as usize;
            let suffix = word(&self.data, row + 4) as usize;
            if start >= end
                || end > slots
                || (state > 0 && suffix >= state)
                || (state == 0 && end != self.vocabulary.count)
                || !valid_log(self.precision.decode(&self.data, row + 8))
            {
                return Err(invalid("invalid backoff row"));
            }
            let size = end - start;
            let base = self.entries + start * self.stride;
            let probing = state != 0 && self.index == Index::Probing && size > LINEAR;
            let mut free = false;
            let mut previous = None;
            for slot in 0..size {
                let key = word(&self.data, base + slot * 4);
                if key == EMPTY && probing {
                    free = true;
                    continue;
                }
                let next = word(&self.data, base + (size + slot) * 4);
                if key as usize >= self.vocabulary.count
                    || next as usize >= self.states
                    || (!probing && previous.is_some_and(|id| id >= key))
                    || !valid_log(
                        self.precision
                            .decode(&self.data, base + size * 8 + slot * self.precision.width()),
                    )
                {
                    return Err(invalid("invalid scoring transition"));
                }
                previous = Some(key);
            }
            if probing && !free {
                return Err(invalid("unterminated probing table"));
            }
        }
        Ok(())
    }
}

fn valid_log(value: f64) -> bool {
    value <= 0.
}
