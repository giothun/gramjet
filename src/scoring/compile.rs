use super::{EMPTY, HEADER, Index, LINEAR, MAGIC, Precision, bucket};
use crate::{
    BOS, EOS, Model, Node, Token, UNK,
    format::{CHILD, EDGE, ID_MASK, LINK, SINGLE, level, wide, word},
    invalid,
};
use memmap2::MmapMut;
use std::{io, path::Path};

// One bit per source word, with a rank directory every 32 words. Reverse
// postorder puts suffixes before extensions without a hash map per context.
#[derive(Clone, Copy, Default)]
struct Block {
    before: u32,
    starts: u32,
}

struct Plan {
    blocks: Vec<Block>,
    states: u32,
    slots: usize,
}

impl Plan {
    fn new(model: &Model, index: Index) -> io::Result<Self> {
        let end = wide(&model.data, 16) as usize;
        let mut blocks = vec![Block::default(); end.div_ceil(128)];
        let mut position = crate::format::HEADER;
        let mut states = 0;
        let mut slots = 0;
        while position < end {
            let block = &mut blocks[position / 128];
            if block.starts == 0 {
                block.before = states;
            }
            block.starts |= 1 << ((position / 4) % 32);
            states += 1;
            let tag = word(&model.data, position);
            if tag & SINGLE != 0 {
                slots += 1;
                position += 4;
            } else {
                let node = Node::at(&model.data, position);
                if position == model.root {
                    slots += model.vocabulary_size();
                } else {
                    slots += capacity(index, node.edges);
                }
                position = node.edge_start + node.edges * EDGE;
            }
        }
        if slots > u32::MAX as usize {
            return Err(invalid("too many scoring slots"));
        }
        Ok(Self {
            blocks,
            states,
            slots,
        })
    }

    fn state(&self, offset: usize) -> u32 {
        let block = self.blocks[offset / 128];
        let earlier = (1u32 << ((offset / 4) % 32)) - 1;
        self.states - 1 - block.before - (block.starts & earlier).count_ones()
    }
}

fn capacity(index: Index, count: usize) -> usize {
    if index == Index::Probing && count > LINEAR {
        count + count.div_ceil(3)
    } else {
        count
    }
}

impl Model {
    /// Compile a standalone scoring file. Preserve the source snapshot for sampling.
    pub fn compile_scoring(
        &self,
        path: impl AsRef<Path>,
        index: Index,
        precision: Precision,
    ) -> io::Result<()> {
        let plan = Plan::new(self, index)?;
        let stride = 8 + precision.width();
        let entries = HEADER + (plan.states as usize + 1) * stride;
        let dict = entries + plan.slots * stride;
        write_snapshot(self, path.as_ref(), dict, |data| {
            let begin = if self.order == 1 {
                self.root
            } else {
                self.child(self.root, BOS)
                    .ok_or_else(|| invalid("missing BOS"))?
            };
            data[..8].copy_from_slice(MAGIC);
            data[12] = self.order as u8;
            data[13] = precision.width() as u8;
            data[14] = u8::from(index == Index::Probing);
            put(data, 16, plan.states);
            put(data, 20, plan.slots as u32);
            put(data, 24, plan.state(begin));

            put(data, entries - stride, plan.slots as u32);
            let mut compiler = Compiler {
                plan: &plan,
                data,
                entries,
                stride,
                index,
                precision,
                cursor: 0,
            };
            walk(self, &mut compiler)?;
            if compiler.cursor != plan.slots {
                return Err(invalid("inconsistent scoring table"));
            }
            Ok(())
        })
    }
}

/// Keep both scoring formats atomic and use the exact same token IDs.
pub(super) fn write_snapshot(
    model: &Model,
    path: &Path,
    dict: usize,
    fill: impl FnOnce(&mut [u8]) -> io::Result<()>,
) -> io::Result<()> {
    let directory = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let output = tempfile::NamedTempFile::new_in(directory)?;
    let vocabulary = &model.data[wide(&model.data, 16) as usize..];
    let length = dict
        .checked_add(vocabulary.len())
        .ok_or_else(|| invalid("snapshot too large"))?;
    output.as_file().set_len(length as u64)?;
    // SAFETY: the temporary file is exclusively owned and never resized
    // while mapped. Publication occurs only after the mapping is dropped.
    let mut data = unsafe { MmapMut::map_mut(output.as_file())? };
    fill(&mut data[..dict])?;
    data[dict..].copy_from_slice(vocabulary);
    let crc = crc32fast::hash(&data[12..]);
    put(&mut data, 8, crc);
    data.flush()?;
    drop(data);
    output.as_file().sync_all()?;
    output.persist(path)?;
    Ok(())
}

pub(super) fn put(data: &mut [u8], offset: usize, value: u32) {
    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

struct Transition<K> {
    key: K,
    token: Token,
    probability: f64,
    next: usize,
}

struct Compiler<'a> {
    plan: &'a Plan,
    data: &'a mut [u8],
    entries: usize,
    stride: usize,
    index: Index,
    precision: Precision,
    cursor: usize,
}

pub(super) struct Edge {
    pub token: Token,
    pub probability: f64,
    pub next: usize,
}

pub(super) trait Sink {
    type Key: Copy;
    type Row;
    fn row(
        &mut self,
        offset: usize,
        suffix: usize,
        backoff: f64,
        count: usize,
    ) -> io::Result<Self::Row>;
    fn entry(
        &mut self,
        row: &Self::Row,
        index: usize,
        oldest: Token,
        lower: Option<Self::Key>,
        edge: Edge,
    ) -> io::Result<Self::Key>;
}

impl Sink for Compiler<'_> {
    type Key = ();
    type Row = (usize, usize, bool);

    fn row(
        &mut self,
        offset: usize,
        suffix: usize,
        backoff: f64,
        count: usize,
    ) -> io::Result<Self::Row> {
        let state = self.plan.state(offset);
        let suffix = self.plan.state(suffix);
        let row = HEADER + state as usize * self.stride;
        put(self.data, row, self.cursor as u32);
        put(self.data, row + 4, suffix);

        self.precision.encode(&mut self.data[row + 8..], backoff)?;
        let size = if state == 0 {
            count + 2
        } else {
            capacity(self.index, count)
        };
        let base = self.entries + self.cursor * self.stride;
        self.cursor += size;
        let probing = state != 0 && size > count;
        if probing {
            self.data[base..base + size * 4].fill(0xff);
        }

        Ok((base, size, probing))
    }
    fn entry(
        &mut self,
        &(base, size, probing): &Self::Row,
        index: usize,
        _oldest: Token,
        _lower: Option<()>,
        edge: Edge,
    ) -> io::Result<()> {
        let Edge {
            token,
            next,
            probability,
        } = edge;
        let mut slot = index;
        if probing {
            slot = bucket(token, size);
            while word(self.data, base + slot * 4) != EMPTY {
                slot += 1;
                if slot == size {
                    slot = 0;
                }
            }
        }
        put(self.data, base + slot * 4, token);
        put(self.data, base + (size + slot) * 4, self.plan.state(next));
        self.precision.encode(
            &mut self.data[base + size * 8 + slot * self.precision.width()..],
            probability,
        )?;

        Ok(())
    }
}

pub(super) fn walk(model: &Model, sink: &mut impl Sink) -> io::Result<()> {
    let begin = if model.order == 1 {
        model.root
    } else {
        model
            .child(model.root, BOS)
            .ok_or_else(|| invalid("missing BOS"))?
    };
    visit(model, sink, begin, model.root, model.root, 0, &[])
}

// Children add an older word to the left of the current context. Therefore
// the parent already has the exact lower-order score for each continuation.
fn visit<S: Sink>(
    model: &Model,
    sink: &mut S,
    begin: usize,
    offset: usize,
    suffix: usize,
    oldest: Token,
    parent: &[Transition<S::Key>],
) -> io::Result<()> {
    let tag = word(&model.data, offset);
    let (depth, mass, count) = if tag & SINGLE != 0 {
        (level(tag), model.single_mass(tag), 1)
    } else {
        let node = Node::at(&model.data, offset);
        (tag as usize, node.cdf(node.edges), node.edges)
    };
    let backoff = 1. - mass;
    let row = sink.row(offset, suffix, backoff, count)?;
    let root = depth == 0;
    let mut transitions = Vec::new();
    if depth + 1 < model.order {
        transitions.reserve_exact(count + 2);
    }
    let node = if tag & SINGLE == 0 {
        Some(Node::at(&model.data, offset))
    } else {
        None
    };
    for index in 0..if root { model.vocabulary_size() } else { count } {
        let (token, direct) = if root && index < 2 {
            (index as Token, 0.)
        } else if let Some(node) = &node {
            let edge = if root { index - 2 } else { index };
            (
                word(&model.data, node.edge_start + edge * EDGE),
                node.cdf(edge + 1) - node.cdf(edge),
            )
        } else {
            (model.terminal(offset), mass)
        };
        // Every observed continuation is also observed at the suffix.
        // Keep parents in f64 so quantization errors never feed back.
        let lower = if root {
            None
        } else {
            let found = parent
                .binary_search_by_key(&token, |edge| edge.token)
                .map_err(|_| invalid("missing lower-order continuation"))?;
            Some(&parent[found])
        };
        let lower_prob = lower.map_or_else(
            || 1. / (model.vocabulary_size() - 1) as f64,
            |edge| edge.probability,
        );
        let probability = direct + backoff * lower_prob;
        // Appending w to h extends the suffix's successor with the oldest
        // word of h. At maximum order that word simply drops out.
        let next = if token == EOS || token == BOS {
            begin
        } else if token == UNK || model.order == 1 {
            model.root
        } else if let Some(lower) = lower {
            if depth + 1 == model.order {
                lower.next
            } else {
                model
                    .child(lower.next, oldest)
                    .ok_or_else(|| invalid("missing extended history"))?
            }
        } else {
            model
                .child(model.root, token)
                .ok_or_else(|| invalid("missing unigram history"))?
        };
        let key = sink.entry(
            &row,
            index,
            oldest,
            lower.map(|lower| lower.key),
            Edge {
                token,
                probability,
                next,
            },
        )?;
        if depth + 1 < model.order {
            transitions.push(Transition {
                key,
                token,
                probability,
                next,
            });
        }
    }
    if let Some(node) = node {
        for index in (0..node.children).rev() {
            let position = node.child_start + index * CHILD;
            let label = word(&model.data, position);
            let child = word(&model.data, position + 4) as usize * 4;
            visit(model, sink, begin, child, offset, label, &transitions)?;
        }
    } else if tag & LINK != 0 {
        visit(
            model,
            sink,
            begin,
            offset - 4,
            offset,
            tag & ID_MASK,
            &transitions,
        )?;
    }
    Ok(())
}
