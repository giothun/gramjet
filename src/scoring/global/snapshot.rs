use super::super::compile::{Edge, Sink, put, walk, write_snapshot};
use super::*;
use crate::{
    Model, Node,
    format::{EDGE, HEADER, SINGLE, level, word},
};
use memmap2::{Mmap, MmapMut};
use std::{fs::File, io::Read, path::Path};

impl Layout {
    fn new(
        vocabulary: usize,
        order: usize,
        precision: Precision,
        counts: [usize; HISTORY],
    ) -> io::Result<Self> {
        let width = precision.width();
        let per_bucket = LINE / (8 + 2 * width);
        let mut tables = [Table::default(); HISTORY];
        let mut position = (LINE + vocabulary * 2 * width).next_multiple_of(LINE);
        for (depth, buckets) in counts.into_iter().enumerate() {
            if (depth < order - 1) != (buckets != 0) || buckets > u32::MAX as usize / per_bucket {
                return Err(invalid("invalid global table dimensions"));
            }
            tables[depth] = Table {
                start: position,
                buckets,
            };
            position += buckets * LINE;
        }
        Ok(Self {
            tables,
            dictionary: position,
            per_bucket,
            width,
        })
    }

    fn plan(model: &Model, precision: Precision) -> io::Result<Self> {
        let mut counts = [0usize; HISTORY];
        let mut position = HEADER;
        while position < model.root {
            let tag = word(&model.data, position);
            if tag & SINGLE != 0 {
                counts[level(tag) - 1] += 1;
                position += 4;
            } else {
                let node = Node::at(&model.data, position);
                counts[tag as usize - 1] += node.edges;
                position = node.edge_start + node.edges * EDGE;
            }
        }
        let per_bucket = LINE / (8 + 2 * precision.width());
        // Short sentences can leave the highest orders entirely empty. A
        // single vacant bucket keeps speculative reads in bounds at every depth.
        let mut buckets = counts.map(|count| (count + count.div_ceil(2)).div_ceil(per_bucket));
        for count in &mut buckets[..model.order - 1] {
            *count = (*count).max(1);
        }
        Self::new(model.vocabulary_size(), model.order, precision, buckets)
    }
}

impl Model {
    /// Write a standalone global-probing model for sequential inference.
    pub fn compile_global(&self, path: impl AsRef<Path>, precision: Precision) -> io::Result<()> {
        let layout = Layout::plan(self, precision)?;
        write_snapshot(self, path.as_ref(), layout.dictionary, |data| {
            data[..8].copy_from_slice(MAGIC);
            data[12] = self.order as u8;
            data[13] = layout.width as u8;
            put(data, 16, self.vocabulary_size() as u32);
            for (index, table) in layout.tables.iter().enumerate() {
                put(data, 20 + 4 * index, table.buckets as u32);
            }
            let mut writer = Writer {
                model: self,
                data,
                layout,
                precision,
            };
            walk(self, &mut writer)
        })
    }
}

struct Writer<'a> {
    model: &'a Model,
    data: &'a mut [u8],
    layout: Layout,
    precision: Precision,
}

#[derive(Clone, Copy)]
struct Key {
    hash: u64,
    slot: u32,
}

impl Writer<'_> {
    fn insert(&mut self, table: Table, hash: u64, key: u64) -> io::Result<(u32, usize)> {
        let mut bucket = table.home(hash);
        for _ in 0..table.buckets {
            let start = table.offset(bucket);
            for lane in 0..self.layout.per_bucket {
                let position = start + lane * self.layout.record_size();
                if wide(self.data, position) == 0 {
                    self.data[position..position + 8].copy_from_slice(&key.to_le_bytes());
                    return Ok((
                        (bucket * self.layout.per_bucket + lane) as u32,
                        position + 8,
                    ));
                }
            }
            bucket = table.following(bucket);
        }
        Err(invalid("global table full"))
    }

    fn backoff(&self, offset: usize) -> f64 {
        let tag = word(&self.model.data, offset);
        if tag & SINGLE != 0 {
            return 1. - self.model.single_mass(tag);
        }
        let node = Node::at(&self.model.data, offset);
        1. - node.cdf(node.edges)
    }
}

impl Sink for Writer<'_> {
    type Key = Key;
    type Row = usize;

    fn row(
        &mut self,
        offset: usize,
        _suffix: usize,
        _backoff: f64,
        _count: usize,
    ) -> io::Result<usize> {
        let tag = word(&self.model.data, offset);
        if tag & SINGLE != 0 {
            Ok(level(tag))
        } else {
            Ok(tag as usize)
        }
    }

    fn entry(
        &mut self,
        depth: &usize,
        _index: usize,
        oldest: Token,
        lower: Option<Key>,
        edge: Edge,
    ) -> io::Result<Key> {
        let (key, position) = if let Some(lower) = lower {
            let hash = extend(lower.hash, oldest);
            let table = self.layout.tables[*depth - 1];
            let (slot, position) = self.insert(table, hash, identity(oldest, lower.slot))?;
            (Key { hash, slot }, position)
        } else {
            (
                Key {
                    hash: extend(0, edge.token),
                    slot: edge.token,
                },
                self.layout.unigram(edge.token),
            )
        };
        let backoff = if *depth + 1 < self.model.order && edge.token != UNK && edge.token != EOS {
            self.backoff(edge.next)
        } else {
            1.
        };
        self.precision
            .encode(&mut self.data[position..], edge.probability)?;
        self.precision
            .encode(&mut self.data[position + self.layout.width..], backoff)?;
        Ok(key)
    }
}

impl GlobalModel {
    pub fn is_snapshot(path: impl AsRef<Path>) -> io::Result<bool> {
        let mut signature = [0; 8];
        File::open(path)?.read_exact(&mut signature)?;
        Ok(&signature == MAGIC)
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        // An anonymous mapping preserves page alignment even when the caller
        // wants a private copy independent of future changes to the file.
        let mut file = File::open(path)?;
        let length =
            usize::try_from(file.metadata()?.len()).map_err(|_| invalid("snapshot too large"))?;
        if length < LINE {
            return Err(invalid("truncated global header"));
        }
        let mut data = MmapMut::map_anon(length)?;
        file.read_exact(&mut data)?;
        Self::parse(Storage::Mapped(data.make_read_only()?))
    }

    /// # Safety
    /// The file must remain immutable and untruncated while the mapping is live.
    pub unsafe fn map(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the caller keeps the backing file immutable.
        Self::parse(Storage::Mapped(unsafe { Mmap::map(&file)? }))
    }

    fn parse(data: Storage) -> io::Result<Self> {
        if data.len() < LINE
            || &data[..8] != MAGIC
            || word(&data, 8) != crc32fast::hash(&data[12..])
        {
            return Err(invalid("invalid global model or checksum"));
        }
        let order = data[12] as usize;
        let precision = match data[13] {
            2 => Precision::Q16,
            4 => Precision::F32,
            _ => return Err(invalid("unknown precision")),
        };
        let count = word(&data, 16) as usize;
        if !(1..=MAX_ORDER).contains(&order) || count < 3 {
            return Err(invalid("invalid global model dimensions"));
        }
        let buckets = std::array::from_fn(|i| word(&data, 20 + 4 * i) as usize);
        let layout = Layout::new(count, order, precision, buckets)?;
        if layout.dictionary > data.len() {
            return Err(invalid("truncated scoring tables"));
        }
        let vocabulary = Dictionary::parse(&data, layout.dictionary)?;
        if vocabulary.count != count {
            return Err(invalid("global vocabulary mismatch"));
        }
        let model = Self {
            data,
            order,
            precision,
            layout,
            vocabulary,
        };
        model.validate()?;
        Ok(model)
    }

    fn validate(&self) -> io::Result<()> {
        let layout = &self.layout;
        let check_weights = |pos: usize| {
            let prob = self.precision.decode(&self.data, pos);
            let backoff = self.precision.decode(&self.data, pos + layout.width);
            if prob <= 0. && backoff <= 0. {
                Ok(())
            } else {
                Err(invalid("invalid global log weights"))
            }
        };
        let mut previous = self.vocabulary.count;
        for id in 0..previous {
            check_weights(layout.unigram(id as Token))?;
        }
        for &table in &layout.tables[..self.order - 1] {
            let mut has_space = false;
            for bucket in 0..table.buckets {
                let mut empty = false;
                for lane in 0..layout.per_bucket {
                    let pos = table.offset(bucket) + lane * layout.record_size();
                    let key = wide(&self.data, pos);
                    if key == 0 {
                        empty = true;
                        has_space = true;
                        continue;
                    }
                    let older = (key >> 32) as Token;
                    if empty
                        || older == UNK
                        || older == EOS
                        || older as usize >= self.vocabulary.count
                        || key as u32 as usize >= previous
                    {
                        return Err(invalid("invalid global slot"));
                    }
                    check_weights(pos + 8)?;
                }
            }
            if !has_space {
                return Err(invalid("unterminated global table"));
            }
            previous = table.buckets * layout.per_bucket;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Builder;

    #[test]
    fn exact_keys_survive_collisions_and_wraparound() {
        let mut builder = Builder::new(2).unwrap();
        builder.read(&b"a b\n"[..]).unwrap();
        let model = builder.build().unwrap();
        for precision in [Precision::F32, Precision::Q16] {
            let mut counts = [0; HISTORY];
            counts[0] = 2;
            let layout = Layout::new(5, 2, precision, counts).unwrap();
            let table = layout.tables[0];
            assert_eq!(table.start % LINE, 0);
            let mut data = vec![0; layout.dictionary];
            let mut writer = Writer {
                model: &model,
                data: &mut data,
                layout,
                precision,
            };
            // Every key starts in the last bucket, forcing a probe into bucket zero.
            for index in 0..=layout.per_bucket {
                let key = identity(3, index as u32);
                let (slot, position) = writer.insert(table, u64::MAX, key).unwrap();
                assert_eq!(
                    layout.find(writer.data, table, 1, key),
                    Some((slot, position))
                );
                if index == layout.per_bucket {
                    assert_eq!(slot, 0);
                }
            }
            assert_eq!(layout.find(writer.data, table, 1, identity(4, 0)), None);
        }
    }

    #[test]
    fn empty_sentences_and_aligned_copy() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("empty");
        for order in 1..=MAX_ORDER {
            let mut builder = Builder::new(order).unwrap();
            builder.read(&b"\n"[..]).unwrap();
            let model = builder.build().unwrap();
            model.compile_global(&path, Precision::F32).unwrap();
            let fast = GlobalModel::load(&path).unwrap();
            assert_eq!(fast.data.as_ptr() as usize % LINE, 0);
            assert!(
                fast.score(&b"\n"[..])
                    .unwrap()
                    .perplexity()
                    .unwrap()
                    .is_finite()
            );
        }
    }
}
