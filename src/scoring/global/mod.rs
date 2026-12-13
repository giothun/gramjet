//! A table per N-gram order. Hashes choose a bucket, never identify a word.
//! A suffix slot and one older word uniquely identify each stored N-gram.
use super::{Precision, kernels};
use crate::{
    BOS, Dictionary, EOS, MAX_ORDER, Score, Token, UNK,
    format::{Storage, wide},
    invalid,
};
use std::io::{self, BufRead};

mod snapshot;
const MAGIC: &[u8; 8] = b"TUGP\x01\0\0\0";
const LINE: usize = 128;
const HISTORY: usize = MAX_ORDER - 1;

#[inline]
fn extend(hash: u64, word: Token) -> u64 {
    let key = (word as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
    (hash.rotate_left(23) ^ key).wrapping_mul(0xd6e8feb86659fd93)
}

#[inline]
fn identity(older: Token, suffix: u32) -> u64 {
    ((older as u64) << 32) | suffix as u64
}

#[derive(Default, Copy, Clone)]
struct Table {
    start: usize,
    buckets: usize,
}

impl Table {
    #[inline]
    fn home(self, hash: u64) -> usize {
        ((hash as u128 * self.buckets as u128) >> 64) as usize
    }
    #[inline]
    fn offset(self, bucket: usize) -> usize {
        self.start + LINE * bucket
    }
    #[inline]
    fn following(self, bucket: usize) -> usize {
        if bucket + 1 == self.buckets {
            0
        } else {
            bucket + 1
        }
    }
}

#[derive(Clone, Copy)]
struct Layout {
    tables: [Table; HISTORY],
    dictionary: usize,
    per_bucket: usize,
    width: usize,
}

impl Layout {
    #[inline]
    fn unigram(&self, id: Token) -> usize {
        LINE + id as usize * 2 * self.width
    }

    #[inline]
    fn record_size(&self) -> usize {
        8 + 2 * self.width
    }

    // A non-full bucket ends a probe chain. Validation guarantees at least
    // one free slot in every order, so misses terminate even after wraparound.
    #[inline]
    fn find(&self, data: &[u8], table: Table, mut bucket: usize, key: u64) -> Option<(u32, usize)> {
        loop {
            let start = table.offset(bucket);
            let block = &data[start..start + LINE];
            // Compare a whole cache line before branching. Slots in a bucket
            // are filled contiguously, so only its last key can force overflow.
            let (mask, last) = if self.width == 4 {
                match_keys::<8, 16>(block, key)
            } else {
                match_keys::<10, 12>(block, key)
            };
            if mask != 0 {
                let index = mask.trailing_zeros() as usize;
                return Some((
                    (bucket * self.per_bucket + index) as u32,
                    start + index * self.record_size() + 8,
                ));
            }
            if last == 0 {
                return None;
            }
            bucket = table.following(bucket);
        }
    }
}

#[inline]
fn match_keys<const N: usize, const STRIDE: usize>(block: &[u8], key: u64) -> (u32, u64) {
    let mut mask = 0;
    for index in 0..N {
        mask |= u32::from(wide(block, index * STRIDE) == key) << index;
    }
    (mask, wide(block, (N - 1) * STRIDE))
}

/// Read-only index for sequential inference. A single model can serve many streams.
pub struct GlobalModel {
    data: Storage,
    vocabulary: Dictionary,
    layout: Layout,
    precision: Precision,
    order: usize,
}

/// One stream of global lookups. Cloning the scorer forks its history.
#[derive(Clone)]
pub struct GlobalScorer<'a> {
    model: &'a GlobalModel,
    history: [Token; HISTORY],
    backoffs: [f64; HISTORY],
    len: usize,
}

impl GlobalModel {
    pub fn id(&self, text: &str) -> Token {
        self.vocabulary.id(&self.data, text)
    }
    pub fn order(&self) -> usize {
        self.order
    }
    pub fn precision(&self) -> Precision {
        self.precision
    }
    pub fn size_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn scorer(&self) -> GlobalScorer<'_> {
        let mut scorer = GlobalScorer {
            model: self,
            history: [0; HISTORY],
            backoffs: [0.; HISTORY],
            len: 0,
        };
        scorer.reset();
        scorer
    }

    /// Score one sentence per line, including the final EOS prediction.
    pub fn score(&self, mut reader: impl BufRead) -> io::Result<Score> {
        let mut total = Score::default();
        let mut line = String::new();
        let mut stream = self.scorer();
        while reader.read_line(&mut line)? != 0 {
            for word in line.split_whitespace() {
                let id = self.id(word);
                if id == BOS || id == EOS {
                    return Err(invalid("unexpected sentence boundary in input"));
                }
                total.negative_log_likelihood -= stream.advance(id)?;
                total.tokens += 1;
                total.oov += u64::from(id == UNK);
            }
            total.negative_log_likelihood -= stream.advance(EOS)?;
            total.tokens += 1;
            line.clear();
        }
        Ok(total)
    }

    pub fn score_parallel(&self, reader: impl BufRead, workers: usize) -> io::Result<Score> {
        if workers == 1 {
            return self.score(reader);
        }
        crate::parallel(reader, workers, |bytes| self.score(bytes))
    }
}

impl GlobalScorer<'_> {
    pub fn reset(&mut self) {
        if self.model.order == 1 {
            self.len = 0;
            return;
        }
        self.len = 1;
        self.history[0] = BOS;
        self.backoffs[0] = self.model.precision.decode(
            &self.model.data,
            self.model.layout.unigram(BOS) + self.model.layout.width,
        );
    }

    /// Consume an ID and return its natural log probability. EOS resets the stream.
    #[inline]
    pub fn advance(&mut self, token: Token) -> io::Result<f64> {
        self.predict::<true>(token)
    }

    /// Same scoring rules, without prefetch hints. Useful for profiling a CPU.
    #[inline]
    pub fn advance_without_prefetch(&mut self, token: Token) -> io::Result<f64> {
        self.predict::<false>(token)
    }

    #[inline]
    fn predict<const PREFETCH: bool>(&mut self, token: Token) -> io::Result<f64> {
        let model = self.model;
        if token == BOS || token as usize >= model.vocabulary.count {
            return Err(invalid("invalid prediction token"));
        }
        let data = &model.data[..];
        let layout = &model.layout;
        let mut weights = layout.unigram(token);
        if PREFETCH {
            kernels::prefetch(&data[weights..]);
        }
        let mut suffix = token;
        let mut homes = [0; HISTORY];
        let mut hash = extend(0, token);
        let bound = if token == UNK { 0 } else { self.len };
        // Addresses depend only on word IDs. Issue the speculative reads
        // before any suffix verification introduces a data dependency.
        for (depth, home) in homes[..bound].iter_mut().enumerate() {
            let table = layout.tables[depth];
            hash = extend(hash, self.history[depth]);
            *home = table.home(hash);
            if PREFETCH {
                kernels::prefetch(&data[table.offset(*home)..]);
            }
        }

        let mut matched = 0;
        for (depth, &home) in homes[..bound].iter().enumerate() {
            let key = identity(self.history[depth], suffix);
            let Some((slot, next)) = layout.find(data, layout.tables[depth], home, key) else {
                break;
            };
            // Overwrite only the backoffs which the longer match supersedes.
            self.backoffs[depth] = model.precision.decode(data, weights + layout.width);
            suffix = slot;
            weights = next;
            matched += 1;
        }
        let mut logp = model.precision.decode(data, weights);
        for weight in &self.backoffs[matched..self.len] {
            logp += weight;
        }
        if token == EOS {
            self.reset();
        } else if token == UNK {
            self.len = 0;
        } else {
            if matched < model.order - 1 {
                self.backoffs[matched] = model.precision.decode(data, weights + layout.width);
            }
            self.len = (matched + 1).min(model.order - 1);
            self.history.copy_within(..HISTORY - 1, 1);
            self.history[0] = token;
        }
        Ok(logp)
    }
}
