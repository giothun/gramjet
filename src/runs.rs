//! External merge sort of (reversed history, prediction). Padding sorts before
//! real word IDs. Equal events need to be adjacent only at the final merge.
use crate::MAX_ORDER;
use rayon::{ThreadPool, prelude::*};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, Write};

pub(crate) type Event = [u32; MAX_ORDER];
type Counted = (Event, u64);
const RECORD_SIZE: usize = MAX_ORDER * 4 + 8;

struct Run {
    reader: BufReader<File>,
    remaining: u64,
}

impl Run {
    fn write(records: impl Iterator<Item = io::Result<Counted>>) -> io::Result<Self> {
        let mut writer = BufWriter::with_capacity(256 * 1024, tempfile::tempfile()?);
        let mut remaining = 0;
        for record in records {
            let (event, count) = record?;
            for id in event {
                writer.write_all(&id.to_le_bytes())?;
            }
            writer.write_all(&count.to_le_bytes())?;
            remaining += 1;
        }
        let mut file = writer.into_inner()?;
        file.rewind()?;
        Ok(Self {
            reader: BufReader::with_capacity(128 * 1024, file),
            remaining,
        })
    }

    fn next_record(&mut self) -> io::Result<Option<Counted>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        let mut bytes = [0; RECORD_SIZE];
        self.reader.read_exact(&mut bytes)?;
        self.remaining -= 1;
        let mut event = [0; MAX_ORDER];
        for (id, chunk) in event.iter_mut().zip(bytes.as_chunks::<4>().0.iter()) {
            *id = u32::from_le_bytes(*chunk);
        }
        let count = u64::from_le_bytes(bytes[MAX_ORDER * 4..].try_into().unwrap());
        Ok(Some((event, count)))
    }
}

struct Merge {
    runs: Vec<Run>,
    heap: BinaryHeap<Reverse<(Event, usize, u64)>>,
}

impl Merge {
    fn new(runs: Vec<Run>) -> io::Result<Self> {
        let mut merge = Self {
            runs,
            heap: BinaryHeap::new(),
        };
        for index in 0..merge.runs.len() {
            merge.advance(index)?;
        }
        Ok(merge)
    }

    fn advance(&mut self, index: usize) -> io::Result<()> {
        if let Some((event, count)) = self.runs[index].next_record()? {
            self.heap.push(Reverse((event, index, count)));
        }
        Ok(())
    }
}

impl Iterator for Merge {
    type Item = io::Result<Counted>;
    fn next(&mut self) -> Option<Self::Item> {
        let Reverse((event, index, mut total)) = self.heap.pop()?;
        if let Err(error) = self.advance(index) {
            return Some(Err(error));
        }
        while let Some(&Reverse((other, index, count))) = self.heap.peek() {
            if other != event {
                break;
            }
            self.heap.pop();
            total += count;
            if let Err(error) = self.advance(index) {
                return Some(Err(error));
            }
        }
        Some(Ok((event, total)))
    }
}

pub(crate) struct Sorter {
    limit: usize,
    pending: Vec<Event>,
    levels: Vec<Vec<Run>>,
}

impl Sorter {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            pending: Vec::new(),
            levels: Vec::new(),
        }
    }

    pub fn push(&mut self, event: Event, pool: Option<&ThreadPool>) -> io::Result<()> {
        if self.pending.len() == self.limit {
            self.spill(pool)?;
        }
        self.pending.push(event);
        Ok(())
    }

    fn sort(&mut self, pool: Option<&ThreadPool>) {
        if let Some(pool) = pool {
            pool.install(|| self.pending.par_sort_unstable());
        } else {
            self.pending.sort_unstable();
        }
    }

    fn spill(&mut self, pool: Option<&ThreadPool>) -> io::Result<()> {
        self.sort(pool);
        let mut run = Run::write(counted(&self.pending))?;
        self.pending.clear();
        // Limit open files and merge memory even for very many batches.
        for level in &mut self.levels {
            level.push(run);
            if level.len() < 8 {
                return Ok(());
            }
            run = Run::write(Merge::new(std::mem::take(level))?)?;
        }
        self.levels.push(vec![run]);
        Ok(())
    }

    pub fn finish(
        mut self,
        pool: Option<&ThreadPool>,
        mut visit: impl FnMut(Event, u64) -> io::Result<()>,
    ) -> io::Result<()> {
        if self.levels.is_empty() {
            self.sort(pool);
            for record in counted(&self.pending) {
                let (event, count) = record?;
                visit(event, count)?;
            }
        } else {
            self.spill(pool)?;
            drop(self.pending);
            let records = Merge::new(self.levels.into_iter().flatten().collect())?;
            if pool.is_some() {
                // Merge and compile concurrently. Bound the outstanding data
                // independently of corpus size and propagate either side's I/O error.
                std::thread::scope(|scope| -> io::Result<()> {
                    let (sender, receiver) = std::sync::mpsc::sync_channel(2);
                    let producer = std::thread::Builder::new().spawn_scoped(
                        scope,
                        move || -> io::Result<()> {
                            const CHUNK: usize = 8192;
                            let mut batch = Vec::with_capacity(CHUNK);
                            for record in records {
                                batch.push(record?);
                                if batch.len() == CHUNK {
                                    if sender.send(batch).is_err() {
                                        return Ok(());
                                    }
                                    batch = Vec::with_capacity(CHUNK);
                                }
                            }
                            if !batch.is_empty() {
                                let _ = sender.send(batch);
                            }
                            Ok(())
                        },
                    )?;
                    for batch in receiver {
                        for (event, count) in batch {
                            visit(event, count)?;
                        }
                    }
                    producer
                        .join()
                        .map_err(|_| io::Error::other("merge worker failed"))?
                })?;
            } else {
                for record in records {
                    let (event, count) = record?;
                    visit(event, count)?;
                }
            }
        }
        Ok(())
    }
}

fn counted(events: &[Event]) -> impl Iterator<Item = io::Result<Counted>> + '_ {
    events
        .chunk_by(|left, right| left == right)
        .map(|group| Ok((group[0], group.len() as u64)))
}
