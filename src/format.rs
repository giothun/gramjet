//! All offsets are little-endian. Trie addresses count 4-byte words.
//! Nodes are emitted after their children. Edges store the cumulative
//! discounted mass, leaving the remainder for the lower-order distribution.
use crate::{BOS, Dictionary, EOS, MAX_ORDER, Model, invalid};
use memmap2::Mmap;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

pub(crate) const MAGIC: &[u8; 8] = b"TUNG\x02\0\0\0";
pub(crate) const MASSES: usize = 40;
pub(crate) const HEADER: usize = MASSES + 8 * MAX_ORDER;
// A count-one chain stores only the oldest history word at each step.
// Its unique prediction lives in the terminal node immediately before it.
pub(crate) const SINGLE: u32 = 1 << 31;
pub(crate) const LINK: u32 = 1 << 30;
pub(crate) const ID_MASK: u32 = (1 << 27) - 1;
pub(crate) fn level(tag: u32) -> usize {
    ((tag >> 27) & 7) as usize
}

pub(crate) const NODE: usize = 12;
pub(crate) const CHILD: usize = 8;
pub(crate) const EDGE: usize = 12;

pub(crate) enum Storage {
    Owned(Vec<u8>),
    Mapped(Mmap),
}

impl std::ops::Deref for Storage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Mapped(map) => map,
        }
    }
}

#[inline]
pub(crate) fn word(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}
#[inline]
pub(crate) fn wide(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}

impl Model {
    /// Atomically replace the destination without truncating existing mappings.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        let directory = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut output = tempfile::NamedTempFile::new_in(directory)?;
        output.write_all(&self.data)?;
        output.as_file().sync_all()?;
        output.persist(path)?;
        Ok(())
    }

    /// Read and validate a snapshot, independent of subsequent file changes.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::parse(Storage::Owned(std::fs::read(path)?))
    }

    /// Map an immutable snapshot. The trie and vocabulary share the mapping.
    ///
    /// # Safety
    /// The caller must prevent modification or truncation of the mapped file
    /// for the entire model lifetime. Atomic replacement via save is fine.
    pub unsafe fn map(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the caller guarantees that the file remains immutable.
        Self::parse(Storage::Mapped(unsafe { Mmap::map(&file)? }))
    }

    fn parse(data: Storage) -> io::Result<Self> {
        if data.len() < HEADER
            || &data[..8] != MAGIC
            || word(&data, 8) != crc32fast::hash(&data[12..])
        {
            return Err(invalid("invalid model header or checksum"));
        }
        let order = word(&data, 12) as usize;
        let end = usize::try_from(wide(&data, 16)).map_err(|_| invalid("model too large"))?;
        if !(1..=MAX_ORDER).contains(&order)
            || !(HEADER..=data.len()).contains(&end)
            || end / 4 > u32::MAX as usize
            || wide(&data, 28) == 0
        {
            return Err(invalid("invalid model dimensions"));
        }
        let vocabulary = Dictionary::parse(&data, end)?;
        validate(&data[..end], order, vocabulary.count)?;
        Ok(Self::new(data, vocabulary))
    }
}

fn validate(data: &[u8], order: usize, vocabulary: usize) -> io::Result<()> {
    // Each child's offset must match an already validated subtree. This also
    // excludes cycles and pointers into the middle of otherwise valid nodes.
    for depth in 0..order {
        let mass = f64::from_bits(wide(data, MASSES + depth * 8));
        if !(0.0..=1.0).contains(&mass) {
            return Err(invalid("invalid singleton mass"));
        }
    }
    let mut stack = Vec::new();
    let mut position = HEADER;
    let mut nodes = 0;
    while position < data.len() {
        if data.len() - position < 4 {
            return Err(invalid("truncated tag"));
        }
        let tag = word(data, position);
        if tag & SINGLE != 0 {
            let depth = level(tag);
            let id = tag & ID_MASK;
            if depth == 0 || depth >= order || id == 0 || id as usize >= vocabulary {
                return Err(invalid("invalid singleton"));
            }
            if tag & LINK != 0 {
                if id == EOS
                    || stack.pop() != Some((position / 4 - 1, depth + 1))
                    || word(data, position - 4) & SINGLE == 0
                {
                    return Err(invalid("invalid singleton chain"));
                }
            } else if id == BOS {
                return Err(invalid("invalid terminal"));
            }
            stack.push((position / 4, depth));
            position += 4;
            nodes += 1;
            continue;
        }
        if data.len() - position < NODE {
            return Err(invalid("truncated node"));
        }
        let offset = position / 4;
        let depth = word(data, position) as usize;
        let children = word(data, position + 4) as usize;
        let edges = word(data, position + 8) as usize;
        position += NODE;
        if depth >= order
            || edges == 0
            || children > stack.len()
            || children > (data.len() - position) / CHILD
        {
            return Err(invalid("invalid node"));
        }
        if depth == 0
            && (edges != vocabulary - 2
                || (order > 1 && children != vocabulary - 2)
                || (order == 1 && children != 0))
        {
            return Err(invalid("incomplete root"));
        }
        let start = stack.len() - children;
        let mut previous = 0;
        for &(child_offset, child_depth) in &stack[start..] {
            let id = word(data, position);
            if id <= previous
                || id == EOS
                || id as usize >= vocabulary
                || (word(data, position + 4) as usize, depth + 1) != (child_offset, child_depth)
            {
                return Err(invalid("invalid child"));
            }
            previous = id;
            position += CHILD;
        }
        stack.truncate(start);
        stack.push((offset, depth));
        if edges > (data.len() - position) / EDGE {
            return Err(invalid("truncated edges"));
        }
        let mut mass = 0.;
        previous = BOS;
        for _ in 0..edges {
            let id = word(data, position);
            let next = f64::from_bits(wide(data, position + 4));
            if id <= previous || id as usize >= vocabulary || !(mass..=1.).contains(&next) {
                return Err(invalid("invalid continuation"));
            }
            mass = next;
            previous = id;
            position += EDGE;
        }
        nodes += 1;
    }
    if stack != [(word(data, 24) as usize, 0)] || nodes != word(data, 36) {
        return Err(invalid("invalid root"));
    }
    Ok(())
}
