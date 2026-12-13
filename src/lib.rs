//! Streaming modified Kneser-Ney estimation and inference.
//!
//! ```
//! use gramjet::{Builder, State};
//! let mut builder = Builder::new(3)?;
//! builder.read("one two three\none two four\n".as_bytes())?;
//! let model = builder.build()?;
//! let mut state = State::new();
//! state.push(model.id("one"));
//! state.push(model.id("two"));
//! assert!(model.probability(&state,model.id("three")) > model.probability(&state,model.id("one")));
//! # Ok::<(),std::io::Error>(())
//! ```
mod build;
mod dictionary;
use dictionary::Dictionary;
mod format;
mod runs;
mod scoring;
pub use build::Builder;
use format::*;
use indexmap::IndexSet;
use rand::Rng;
pub use scoring::{GlobalModel, GlobalScorer, Index, Precision, Scorer, ScoringModel};
use std::io::{self, BufRead};

pub const MAX_ORDER: usize = 8;
pub type Token = u32;
pub const UNK: Token = 0;
pub const BOS: Token = 1;
pub const EOS: Token = 2;
const SPECIAL: [&str; 3] = ["<unk>", "<s>", "</s>"];
type Vocabulary = IndexSet<Box<str>>;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[derive(Debug, Clone, Copy)]
pub struct State {
    recent: [Token; MAX_ORDER - 1],
}

impl State {
    /// Start a new sentence with a single BOS marker.
    pub fn new() -> Self {
        let mut state = Self::empty();
        state.recent[0] = BOS;
        state
    }

    /// No history. Useful for unconditional unigram probabilities.
    pub fn empty() -> Self {
        Self {
            recent: [UNK; MAX_ORDER - 1],
        }
    }

    /// EOS resets the history. Unknown words break the suffix match.
    pub fn push(&mut self, token: Token) {
        if token == EOS || token == BOS {
            *self = Self::new();
        } else {
            self.recent.copy_within(..MAX_ORDER - 2, 1);
            self.recent[0] = token;
        }
    }
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Default, Debug)]
pub struct Score {
    pub tokens: u64,
    pub oov: u64,
    pub negative_log_likelihood: f64,
}

impl Score {
    pub fn perplexity(&self) -> Option<f64> {
        if self.tokens == 0 {
            return None;
        }
        Some((self.negative_log_likelihood / self.tokens as f64).exp())
    }
}

/// A read-only snapshot. IDs are local to the model that issued them.
pub struct Model {
    data: Storage,
    vocabulary: Dictionary,
    root: usize,
    order: usize,
}

impl Model {
    fn new(data: Storage, vocabulary: Dictionary) -> Self {
        let root = word(&data, 24) as usize * 4;
        let order = word(&data, 12) as usize;
        Self {
            data,
            vocabulary,
            root,
            order,
        }
    }

    pub fn order(&self) -> usize {
        self.order
    }
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary.count
    }
    pub fn contexts(&self) -> u32 {
        word(&self.data, 36)
    }
    pub fn training_predictions(&self) -> u64 {
        wide(&self.data, 28)
    }
    pub fn size_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn id(&self, word: &str) -> Token {
        self.vocabulary.id(&self.data, word)
    }
    pub fn token(&self, id: Token) -> Option<&str> {
        self.vocabulary.token(&self.data, id)
    }

    /// Interpolate from the unigram up to the longest matching history.
    /// No heap allocations or string lookups occur on this path.
    pub fn probability(&self, state: &State, target: Token) -> f64 {
        if target == BOS || target as usize >= self.vocabulary.count {
            return 0.;
        }
        // Every observed word occurs in the unigram table, so token IDs
        // address both root arrays directly (BOS is never a prediction).
        let root = Node::at(&self.data, self.root);
        let mut probability = (1. - root.cdf(root.edges)) / (self.vocabulary.count - 1) as f64;
        if target != UNK {
            let index = (target - EOS) as usize;
            probability += root.cdf(index + 1) - root.cdf(index);
        }
        let mut offset = self.root;
        for &id in &state.recent[..self.order - 1] {
            let Some(child) = self.child(offset, id) else {
                break;
            };
            offset = child;
            let tag = word(&self.data, offset);
            if tag & SINGLE != 0 {
                let mass = self.single_mass(tag);
                probability *= 1. - mass;
                if self.terminal(offset) == target {
                    probability += mass;
                }
            } else {
                let node = Node::at(&self.data, offset);
                probability *= 1. - node.cdf(node.edges);
                if let Some(index) = node.find::<EDGE>(node.edge_start, node.edges, target) {
                    probability += node.cdf(index + 1) - node.cdf(index);
                }
            }
        }
        probability
    }

    #[inline]
    fn child(&self, offset: usize, id: Token) -> Option<usize> {
        if offset == self.root {
            if id == UNK || id == EOS || id as usize >= self.vocabulary.count {
                return None;
            }
            let mut index = 0;
            if id > BOS {
                index = (id - EOS) as usize;
            }
            return Some(word(&self.data, offset + NODE + index * CHILD + 4) as usize * 4);
        }
        let tag = word(&self.data, offset);
        if tag & SINGLE != 0 {
            return (tag & LINK != 0 && tag & ID_MASK == id).then_some(offset - 4);
        }
        Node::at(&self.data, offset).child(id)
    }

    #[inline]
    fn single_mass(&self, tag: u32) -> f64 {
        f64::from_bits(wide(&self.data, MASSES + 8 * level(tag)))
    }

    #[inline]
    fn terminal(&self, mut offset: usize) -> Token {
        while word(&self.data, offset) & LINK != 0 {
            offset -= 4;
        }
        word(&self.data, offset) & ID_MASK
    }

    /// Draw from the same interpolated distribution used for scoring.
    /// The caller can supply a seeded RNG. UNK and EOS are possible results.
    pub fn sample(&self, state: &State, rng: &mut impl Rng) -> Token {
        let mut offsets = [self.root; MAX_ORDER];
        let mut level = 0;
        while level + 1 < self.order {
            let Some(child) = self.child(offsets[level], state.recent[level]) else {
                break;
            };
            level += 1;
            offsets[level] = child;
        }
        for &offset in offsets[..=level].iter().rev() {
            let draw = rng.random::<f64>();
            let tag = word(&self.data, offset);
            if tag & SINGLE != 0 {
                if draw < self.single_mass(tag) {
                    return self.terminal(offset);
                }
                continue;
            }
            let node = Node::at(&self.data, offset);
            if draw >= node.cdf(node.edges) {
                continue;
            }
            let mut left = 0;
            let mut right = node.edges;
            while left < right {
                let middle = (left + right) / 2;
                if node.cdf(middle + 1) <= draw {
                    left = middle + 1;
                } else {
                    right = middle;
                }
            }
            return word(&self.data, node.edge_start + left * EDGE);
        }
        let id = rng.random_range(1..self.vocabulary.count as Token);
        if id == BOS {
            return UNK;
        }
        id
    }

    /// Score independent sentence batches concurrently. Reduction stays in
    /// input order. Floating-point grouping can differ from serial scoring.
    pub fn score_parallel(&self, reader: impl BufRead, workers: usize) -> io::Result<Score> {
        if workers == 1 {
            return self.score(reader);
        }
        parallel(reader, workers, |bytes| self.score(bytes))
    }

    /// Score held-out sentences, including unknown words and one EOS per line.
    pub fn score(&self, mut reader: impl BufRead) -> io::Result<Score> {
        let mut score = Score::default();
        let mut line = String::new();
        while reader.read_line(&mut line)? != 0 {
            let mut state = State::new();
            for text in line.split_whitespace() {
                let token = self.id(text);
                if token == BOS || token == EOS {
                    return Err(invalid("unexpected sentence boundary in input"));
                }
                score.negative_log_likelihood -= self.probability(&state, token).ln();
                score.tokens += 1;
                score.oov += u64::from(token == UNK);
                state.push(token);
            }
            score.negative_log_likelihood -= self.probability(&state, EOS).ln();
            score.tokens += 1;
            line.clear();
        }
        Ok(score)
    }
}

struct Node<'a> {
    data: &'a [u8],
    child_start: usize,
    children: usize,
    edge_start: usize,
    edges: usize,
}

impl<'a> Node<'a> {
    #[inline]
    fn at(data: &'a [u8], offset: usize) -> Self {
        let children = word(data, offset + 4) as usize;
        let edges = word(data, offset + 8) as usize;
        let child_start = offset + NODE;
        Self {
            data,
            child_start,
            children,
            edge_start: child_start + children * CHILD,
            edges,
        }
    }

    #[inline]
    fn cdf(&self, count: usize) -> f64 {
        if count == 0 {
            return 0.;
        }
        f64::from_bits(wide(self.data, self.edge_start + count * EDGE - 8))
    }

    #[inline]
    fn child(&self, id: Token) -> Option<usize> {
        let index = self.find::<CHILD>(self.child_start, self.children, id)?;
        Some(word(self.data, self.child_start + index * CHILD + 4) as usize * 4)
    }

    #[inline]
    fn find<const STRIDE: usize>(&self, start: usize, count: usize, id: Token) -> Option<usize> {
        let records = self.data[start..start + count * STRIDE]
            .as_chunks::<STRIDE>()
            .0;
        records
            .binary_search_by_key(&id, |record| word(record, 0))
            .ok()
    }
}

fn parallel(
    mut reader: impl BufRead,
    workers: usize,
    score: impl Fn(&[u8]) -> io::Result<Score> + Sync,
) -> io::Result<Score> {
    let score = &score;
    if !(2..=64).contains(&workers) {
        return Err(invalid("expected 1..=64 workers"));
    }
    const BATCH_BYTES: usize = 256 * 1024;
    let mut total = Score::default();
    let mut buffers = vec![Vec::<u8>::new(); workers];
    loop {
        let finished = std::thread::scope(|scope| -> io::Result<bool> {
            let mut tasks = Vec::with_capacity(workers);
            let mut finished = false;
            for buffer in &mut buffers {
                buffer.clear();
                // A worker always receives complete lines, even for an
                // unusually long sentence or a UTF-8 code point at a boundary.
                while buffer.len() < BATCH_BYTES {
                    if reader.read_until(b'\n', buffer)? == 0 {
                        finished = true;
                        break;
                    }
                }
                if !buffer.is_empty() {
                    tasks.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || score(buffer.as_slice()))?,
                    );
                }
                if finished {
                    break;
                }
            }
            for task in tasks {
                let part = task
                    .join()
                    .map_err(|_| io::Error::other("scoring worker failed"))??;
                total.tokens += part.tokens;
                total.oov += part.oov;
                total.negative_log_likelihood += part.negative_log_likelihood;
            }
            Ok(finished)
        })?;
        if finished {
            return Ok(total);
        }
    }
}
