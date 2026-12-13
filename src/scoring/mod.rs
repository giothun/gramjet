//! Compiled backoff automaton for scoring. Sampling stays in the source trie.
mod compile;
mod global;
pub use global::{GlobalModel, GlobalScorer};
mod kernels;
mod snapshot;

use crate::{
    BOS, Dictionary, EOS, Score, Token, UNK,
    format::{Storage, word},
    invalid,
};
use std::io::{self, BufRead};

const HEADER: usize = 48;
const MAGIC: &[u8; 8] = b"TUSC\x01\0\0\0";
const LINEAR: usize = 8;
const EMPTY: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Index {
    Sorted,
    Probing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    Q16,
}

impl Precision {
    fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Q16 => 2,
        }
    }
    fn encode(self, bytes: &mut [u8], probability: f64) -> io::Result<()> {
        let log = probability.ln();
        match self {
            Self::F32 => bytes[..4].copy_from_slice(&(log as f32).to_le_bytes()),
            Self::Q16 => {
                // Reserve the largest code for zero mass. Never silently clip tails.
                let code = if probability == 0. {
                    u16::MAX
                } else {
                    let scaled = (-log * 1024.).round();
                    if scaled >= u16::MAX as f64 {
                        return Err(invalid("log probability outside Q16 range, use f32"));
                    }
                    scaled as u16
                };
                bytes[..2].copy_from_slice(&code.to_le_bytes());
            }
        }
        Ok(())
    }
    #[inline]
    fn decode(self, bytes: &[u8], start: usize) -> f64 {
        match self {
            Self::F32 => f32::from_bits(word(bytes, start)) as f64,
            Self::Q16 => {
                let code = u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap());
                if code == u16::MAX {
                    return f64::NEG_INFINITY;
                }
                -(code as f64) / 1024.
            }
        }
    }
}

#[inline]
fn bucket(token: Token, capacity: usize) -> usize {
    ((token.wrapping_mul(0x9e3779b9) as u64 * capacity as u64) >> 32) as usize
}

/// Read-only log probabilities, backoff weights and next-state IDs.
/// Each state represents the longest useful suffix of the consumed text.
pub struct ScoringModel {
    data: Storage,
    vocabulary: Dictionary,
    order: usize,
    begin: u32,
    states: usize,
    entries: usize,
    stride: usize,
    precision: Precision,
    index: Index,
}

/// A stream bound to one model. Cloning it forks the current history.
#[derive(Clone)]
pub struct Scorer<'a> {
    model: &'a ScoringModel,
    state: u32,
}

impl Scorer<'_> {
    pub fn reset(&mut self) {
        self.state = self.model.begin;
    }

    /// Return ln P(token | history) and consume token. EOS starts a new sentence.
    pub fn advance(&mut self, token: Token) -> io::Result<f64> {
        if token == BOS || token as usize >= self.model.vocabulary.count {
            return Err(invalid("invalid prediction token"));
        }
        Ok(self.model.step(&mut self.state, token))
    }
}

impl ScoringModel {
    pub fn index(&self) -> Index {
        self.index
    }
    pub fn precision(&self) -> Precision {
        self.precision
    }
    pub fn order(&self) -> usize {
        self.order
    }
    pub fn size_bytes(&self) -> usize {
        self.data.len()
    }
    pub fn id(&self, text: &str) -> Token {
        self.vocabulary.id(&self.data, text)
    }
    pub fn scorer(&self) -> Scorer<'_> {
        Scorer {
            model: self,
            state: self.begin,
        }
    }

    #[inline]
    fn find(&self, base: usize, len: usize, token: Token) -> Option<usize> {
        let keys = &self.data[base..base + len * 4];
        if len <= LINEAR {
            return kernels::small_find(keys, token);
        }
        match self.index {
            Index::Sorted => keys
                .as_chunks::<4>()
                .0
                .binary_search_by_key(&token, |key| u32::from_le_bytes(*key))
                .ok(),
            Index::Probing => {
                let mut slot = bucket(token, len);
                loop {
                    let key = word(keys, slot * 4);
                    if key == EMPTY {
                        return None;
                    }
                    if key == token {
                        return Some(slot);
                    }
                    slot += 1;
                    if slot == len {
                        slot = 0;
                    }
                }
            }
        }
    }

    #[inline]
    fn step(&self, state: &mut u32, token: Token) -> f64 {
        let mut result = 0.;
        loop {
            let row = HEADER + *state as usize * self.stride;
            let start = word(&self.data, row) as usize;
            let count = word(&self.data, row + self.stride) as usize - start;
            let base = self.entries + start * self.stride;
            let slot = if *state == 0 {
                Some(token as usize)
            } else {
                self.find(base, count, token)
            };
            if let Some(slot) = slot {
                *state = word(&self.data, base + (count + slot) * 4);
                let prob = base + count * 8 + slot * self.precision.width();
                return result + self.precision.decode(&self.data, prob);
            }
            result += self.precision.decode(&self.data, row + 8);
            *state = word(&self.data, row + 4);
        }
    }

    /// Score tokenized sentences. EOS is added once per sentence.
    pub fn score_batch(&self, sentences: &[&[Token]]) -> io::Result<Score> {
        let mut total = Score::default();
        for group in sentences.chunks(LANES) {
            self.batch(group, &mut total)?;
        }
        Ok(total)
    }

    fn batch(&self, group: &[&[Token]], total: &mut Score) -> io::Result<()> {
        let mut states = [self.begin; LANES];
        let mut active = group.len();
        let mut column = 0;
        while active > 0 {
            for (lane, sentence) in group.iter().enumerate() {
                if column > sentence.len() {
                    continue;
                }
                let token = if column == sentence.len() {
                    active -= 1;
                    EOS
                } else {
                    let id = sentence[column];
                    if id == BOS || id == EOS || id as usize >= self.vocabulary.count {
                        return Err(invalid(
                            "unexpected boundary or invalid ID in scoring input",
                        ));
                    }
                    id
                };
                total.negative_log_likelihood -= self.step(&mut states[lane], token);
                total.tokens += 1;
                total.oov += u64::from(token == UNK);
                if token != EOS {
                    let row = HEADER + states[lane] as usize * self.stride;
                    kernels::prefetch(&self.data[row..]);
                }
            }
            column += 1;
        }
        Ok(())
    }

    pub fn score(&self, mut reader: impl BufRead) -> io::Result<Score> {
        let mut total = Score::default();
        let mut line = String::new();
        let mut buffers: [Vec<Token>; LANES] = std::array::from_fn(|_| Vec::new());
        loop {
            let mut used = 0;
            for buffer in &mut buffers {
                line.clear();
                if reader.read_line(&mut line)? == 0 {
                    break;
                }
                buffer.clear();
                buffer.extend(line.split_whitespace().map(|text| self.id(text)));
                used += 1;
            }
            let slices = buffers.each_ref().map(Vec::as_slice);
            self.batch(&slices[..used], &mut total)?;
            if used < LANES {
                return Ok(total);
            }
        }
    }

    pub fn score_parallel(&self, reader: impl BufRead, workers: usize) -> io::Result<Score> {
        if workers == 1 {
            return self.score(reader);
        }
        crate::parallel(reader, workers, |bytes| self.score(bytes))
    }
}

const LANES: usize = 8;
