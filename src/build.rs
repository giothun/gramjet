use crate::{
    BOS, EOS, MAX_ORDER, Model, SPECIAL, Vocabulary,
    format::*,
    invalid,
    runs::{Event, Sorter},
};
use indexmap::IndexMap;
use memmap2::MmapMut;
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use std::io::{self, BufRead, BufWriter, Write};

/// Train one sentence per line. Order includes the predicted word.
pub struct Builder {
    order: usize,
    vocabulary: Vocabulary,
    sorter: Sorter,
    predictions: u64,
    failed: bool,
    pool: Option<ThreadPool>,
}

impl Builder {
    /// Buffer at most one million raw events before spilling sorted counts.
    pub fn new(order: usize) -> io::Result<Self> {
        Self::with_batch_size(order, 1 << 20)
    }

    /// The batch size controls sorting, not total process RSS.
    pub fn with_batch_size(order: usize, batch: usize) -> io::Result<Self> {
        if !(1..=MAX_ORDER).contains(&order) || batch == 0 {
            return Err(invalid(
                "order must be 1..=8 and batch size must be positive",
            ));
        }
        Ok(Self {
            order,
            vocabulary: SPECIAL.into_iter().map(Box::from).collect(),
            sorter: Sorter::new(batch),
            predictions: 0,
            failed: false,
            pool: None,
        })
    }

    /// Sort each event batch and normalize disjoint node ranges in a local
    /// thread pool. Word IDs and serialization order remain deterministic.
    pub fn with_workers(mut self, workers: usize) -> io::Result<Self> {
        if !(1..=64).contains(&workers) {
            return Err(invalid("expected 1..=64 training workers"));
        }
        self.pool = if workers == 1 {
            None
        } else {
            Some(
                ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .map_err(io::Error::other)?,
            )
        };
        Ok(self)
    }

    /// An empty line is an empty sentence, scored with one EOS prediction.
    pub fn read(&mut self, mut reader: impl BufRead) -> io::Result<()> {
        let mut line = String::new();
        while reader
            .read_line(&mut line)
            .inspect_err(|_| self.failed = true)?
            != 0
        {
            self.sentence(line.split_whitespace())?;
            line.clear();
        }
        Ok(())
    }

    /// Supply pre-tokenized words. Discard the builder after an I/O or input error.
    pub fn sentence<'a>(&mut self, words: impl IntoIterator<Item = &'a str>) -> io::Result<()> {
        if self.failed {
            return Err(invalid("builder has a previous input error"));
        }
        // No rollback is possible after a spill. A partially added sentence
        // could otherwise leave a word missing from the dense root index.
        self.failed = true;
        let mut event = [0; MAX_ORDER];
        let history = self.order - 1;
        if history > 0 {
            event[0] = BOS;
        }
        for word in words {
            if word.is_empty() || SPECIAL.contains(&word) {
                return Err(invalid(
                    "empty and reserved tokens cannot occur in training data",
                ));
            }
            let index = self
                .vocabulary
                .get_index_of(word)
                .unwrap_or_else(|| self.vocabulary.insert_full(Box::from(word)).0);
            let id = narrow(index)?;
            event[MAX_ORDER - 1] = id;
            self.sorter.push(event, self.pool.as_ref())?;
            self.predictions += 1;
            if history > 0 {
                event.copy_within(..history - 1, 1);
                event[0] = id;
            }
        }
        event[MAX_ORDER - 1] = EOS;
        self.sorter.push(event, self.pool.as_ref())?;
        self.predictions += 1;
        self.failed = false;
        Ok(())
    }

    /// Compile post-order trie nodes to an anonymous file. Only the current
    /// suffix path and its continuation tables are live during the merge.
    pub fn build(self) -> io::Result<Model> {
        if self.failed {
            return Err(invalid("cannot build after an input error"));
        }
        if self.predictions == 0 {
            return Err(invalid("empty corpus"));
        }
        let mut compiler = Compiler::new()?;
        self.sorter.finish(self.pool.as_ref(), |event, count| {
            compiler.accept(event, count)
        })?;
        for depth in (1..=compiler.depth).rev() {
            compiler.close(depth)?;
        }
        let root = compiler.close(0)?;
        let vocabulary_start = compiler.offset;
        let vocabulary =
            crate::Dictionary::write(self.vocabulary, &mut compiler.file, vocabulary_start)?;
        drop(compiler.frames);
        let file = compiler.file.into_inner()?;
        // SAFETY: this anonymous file is exclusively owned and never resized
        // or accessed through another handle during the mapping's lifetime.
        let mut data = unsafe { MmapMut::map_mut(&file)? };
        data[..8].copy_from_slice(MAGIC);
        data[12..16].copy_from_slice(&(self.order as u32).to_le_bytes());
        data[16..24].copy_from_slice(&(vocabulary_start as u64).to_le_bytes());
        data[24..28].copy_from_slice(&root.to_le_bytes());
        data[28..36].copy_from_slice(&self.predictions.to_le_bytes());
        data[36..40].copy_from_slice(&compiler.nodes.to_le_bytes());
        normalize(
            &mut data[..vocabulary_start],
            compiler.histograms.map(discounts),
            &compiler.boundaries,
            self.pool.as_ref(),
        );
        let checksum = crc32fast::hash(&data[12..]);
        data[8..12].copy_from_slice(&checksum.to_le_bytes());
        Ok(Model::new(
            Storage::Mapped(data.make_read_only()?),
            vocabulary,
        ))
    }
}

fn narrow(value: usize) -> io::Result<u32> {
    value
        .try_into()
        .map_err(|_| invalid("model exceeds 32-bit index limit"))
}

#[derive(Default)]
struct Frame {
    children: Vec<(u32, u32)>,
    counts: IndexMap<u32, u64>,
}

struct Compiler {
    frames: [Frame; MAX_ORDER],
    history: Event,
    depth: usize,
    histograms: [[u64; 5]; MAX_ORDER],
    offset: usize,
    boundaries: Vec<usize>,
    nodes: u32,
    file: BufWriter<std::fs::File>,
}

impl Compiler {
    fn new() -> io::Result<Self> {
        let mut file = BufWriter::with_capacity(256 * 1024, tempfile::tempfile()?);
        file.write_all(&[0; HEADER])?;
        Ok(Self {
            frames: Default::default(),
            history: [0; MAX_ORDER],
            depth: 0,
            histograms: [[0; 5]; MAX_ORDER],
            offset: HEADER,
            boundaries: vec![HEADER],
            nodes: 0,
            file,
        })
    }

    fn accept(&mut self, event: Event, count: u64) -> io::Result<()> {
        let depth = event[..MAX_ORDER - 1]
            .iter()
            .take_while(|&&id| id != 0)
            .count();
        let shared = self.history[..self.depth]
            .iter()
            .zip(&event[..depth])
            .take_while(|(left, right)| left == right)
            .count();
        for level in (shared + 1..=self.depth).rev() {
            self.close(level)?;
        }
        self.history = event;
        self.depth = depth;
        // Full histories and shorter histories beginning with BOS have raw counts.
        self.frames[depth]
            .counts
            .insert(event[MAX_ORDER - 1], count);
        Ok(())
    }

    fn close(&mut self, depth: usize) -> io::Result<u32> {
        // Record complete-node ranges for parallel normalization. A context
        // and its entire continuation list must stay on the same worker.
        if self.offset - self.boundaries.last().unwrap() >= 256 * 1024 {
            self.boundaries.push(self.offset);
        }
        let offset = narrow(self.offset / 4)?;
        let (parents, active) = self.frames.split_at_mut(depth);
        let frame = &mut active[0];
        if let Some(parent) = parents.last_mut() {
            parent.children.push((self.history[depth - 1], offset));
            // Each distinct left extension contributes exactly once, regardless
            // of its raw frequency. This is the Kneser-Ney continuation count.
            for word in frame.counts.keys() {
                *parent.counts.entry(*word).or_default() += 1;
            }
        }
        self.nodes += 1;
        // A four-byte child is itself compact. The unique prediction is
        // shared along the chain, with one D1 value per history length.
        if depth > 0 && frame.counts.len() == 1 && frame.counts[0] == 1 {
            let terminal = *frame.counts.get_index(0).unwrap().0;
            let payload = match frame.children.as_slice() {
                [] if terminal <= ID_MASK => Some(terminal),
                &[(label, child)] if label <= ID_MASK && child + 1 == offset => Some(LINK | label),
                _ => None,
            };
            if let Some(payload) = payload {
                let tag = SINGLE | ((depth as u32) << 27) | payload;
                self.file.write_all(&tag.to_le_bytes())?;
                self.histograms[depth][1] += 1;
                self.offset += 4;
                frame.children.clear();
                frame.counts.clear();
                return Ok(offset);
            }
        }
        if frame.counts.len() > 1 {
            frame.counts.sort_unstable_keys();
        }
        let children = narrow(frame.children.len())?;
        let edges = narrow(frame.counts.len())?;
        self.offset += NODE + CHILD * children as usize + EDGE * edges as usize;
        narrow(self.offset / 4)?;

        for value in [depth as u32, children, edges] {
            self.file.write_all(&value.to_le_bytes())?;
        }
        for (word, child) in frame.children.drain(..) {
            self.file.write_all(&word.to_le_bytes())?;
            self.file.write_all(&child.to_le_bytes())?;
        }
        for (word, count) in frame.counts.drain(..) {
            if count <= 4 {
                self.histograms[depth][count as usize] += 1;
            }
            self.file.write_all(&word.to_le_bytes())?;
            self.file.write_all(&count.to_le_bytes())?;
        }
        // IndexMap clears its entire bucket array on each drain. A frequent
        // word can otherwise leave a huge table behind for millions of tiny rows.
        if frame.counts.capacity() > 4096 {
            frame.counts = IndexMap::new();
        }
        Ok(offset)
    }
}

// Chen & Goodman, equation 26. Fall back per order on sparse corpora.
fn discounts(histogram: [u64; 5]) -> [f64; 4] {
    const FALLBACK: [f64; 4] = [0., 0.5, 1., 1.5];
    if histogram[1..4].contains(&0) {
        return FALLBACK;
    }
    let counts = histogram.map(|count| count as f64);
    let y = counts[1] / (counts[1] + 2. * counts[2]);
    let mut result = [0.; 4];
    for index in 1..=3 {
        let value = index as f64 - (index + 1) as f64 * y * counts[index + 1] / counts[index];
        if !(0.0..=index as f64).contains(&value) {
            return FALLBACK;
        }
        result[index] = value;
    }
    result
}

fn normalize(
    data: &mut [u8],
    discounts: [[f64; 4]; MAX_ORDER],
    boundaries: &[usize],
    pool: Option<&ThreadPool>,
) {
    for (depth, discount) in discounts.iter().enumerate() {
        let position = MASSES + 8 * depth;
        data[position..position + 8].copy_from_slice(&(1. - discount[1]).to_le_bytes());
    }
    let mut rest = &mut data[HEADER..];
    if let Some(pool) = pool {
        let mut partitions = Vec::with_capacity(boundaries.len());
        for pair in boundaries.windows(2) {
            let (part, tail) = rest.split_at_mut(pair[1] - pair[0]);
            partitions.push(part);
            rest = tail;
        }
        partitions.push(rest);
        pool.install(|| {
            partitions
                .into_par_iter()
                .for_each(|part| normalize_nodes(part, &discounts))
        });
    } else {
        normalize_nodes(rest, &discounts);
    }
}

fn normalize_nodes(data: &mut [u8], discounts: &[[f64; 4]; MAX_ORDER]) {
    let mut position = 0;
    while position < data.len() {
        let tag = word(data, position);
        if tag & SINGLE != 0 {
            position += 4;
            continue;
        }
        let depth = tag as usize;
        let children = word(data, position + 4) as usize;
        let edges = word(data, position + 8) as usize;
        position += NODE + children * CHILD;
        let end = position + edges * EDGE;
        let counts = &mut data[position..end];
        let total = counts
            .as_chunks::<EDGE>()
            .0
            .iter()
            .map(|edge| wide(edge, 4))
            .sum::<u64>() as f64;
        let mut mass = 0.;
        for edge in counts.as_chunks_mut::<EDGE>().0 {
            let count = wide(edge, 4);
            mass += count as f64 - discounts[depth][count.min(3) as usize];
            edge[4..].copy_from_slice(&(mass / total).min(1.).to_le_bytes());
        }
        position = end;
    }
}
