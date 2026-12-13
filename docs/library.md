# Gramjet library guide

Train and query interpolated modified Kneser–Ney language models in Rust. This crate has no HTTP, async runtime or graphics dependencies. It supports orders 1 through 8. An order of 5 means four history tokens and one prediction.

## Use from Rust

From the repository root, run `cargo test --locked -p gramjet`. For another local project, use `cargo add --path /path/to/gramjet`.

```rust
use std::{fs::File, io::BufReader};
use gramjet::{Builder, Model, State};

fn main() -> std::io::Result<()> {
    let mut builder = Builder::new(5)?;
    builder.read(BufReader::new(File::open("train.txt")?))?;
    let model = builder.build()?;
    model.save("english.ngm")?;

    let mut state = State::new();
    for token in ["to", "be", "or"] {
        state.push(model.id(token));
    }
    println!("{}", model.probability(&state, model.id("not")));

    let loaded = Model::load("english.ngm")?;
    let score = loaded.score(BufReader::new(File::open("test.txt")?))?;
    println!("{:?}", score.perplexity());
    Ok(())
}
```

For pre-tokenized input use `builder.sentence(["one", "two"])`. For sampling pass a mutable `rand` 0.9 generator to `model.sample(&state, &mut rng)` and push the returned ID into the state. Token IDs belong to one model. Keep a separate state per sentence and share the immutable model between threads.

## Corpus and probability semantics

- Input is UTF-8, one sentence per line. Blank lines count as empty sentences. Whitespace separates tokens. Case, punctuation and Unicode normalization are up to the caller.
- The model inserts a single `<s>` at the start and predicts `</s>` at the end. Training reserves those tokens and `<unk>`. Evaluation maps unseen words to one unknown class. The sampler can draw that class too.
- Maximum-order events and histories starting with BOS use raw counts. Shorter histories use the number of distinct left extensions of each continuation. Each order estimates D1, D2 and D3+ from the count histogram. Missing denominators or invalid estimates select 0.5, 1.0 and 1.5 for that order.
- Discounted mass goes to the shorter suffix. Unigrams interpolate with a uniform distribution over all possible predictions, including UNK and excluding BOS. A missing history backs off completely.
- Perplexity is `exp(-sum(ln P(token | history)) / predictions)`. This includes EOS and unknown words. Empty input yields no perplexity. Compare scores only with matching preprocessing and vocabulary policies.

The estimation method follows [Chen and Goodman](https://dash.harvard.edu/entities/publication/73120378-fb0f-6bd4-e053-0100007fdf3b) and [Heafield et al.](https://aclanthology.org/P13-2121/). The binary format is specific to this library.

## Memory and storage

Training interns words once and sorts fixed-width events by reversed history and prediction. A full batch spills to a temporary file. Eight sorted runs at the same level merge into a single run. During the final merge, closing a context contributes one count per distinct continuation to its parent. The compiler writes nodes in postorder to an anonymous file and transforms counts into cumulative discounted probability masses.

The default sort batch holds 1,048,576 events of 32 bytes each. A smaller batch trades more disk I/O for a smaller sort buffer. Total memory also depends on the vocabulary, longest line, active continuation tables and resident mapped pages. Allow temporary disk space for sorted runs, the compiled trie and the destination file. Even small builds use a temporary file. Set the OS temporary directory to a suitable volume for large jobs.

A snapshot contains a versioned little-endian header, CRC32, trie, token offsets, open-addressed vocabulary index and UTF-8 strings. The most common count-one paths use four bytes per node. The shared prediction sits at the end of the chain. Other nodes store sorted children and cumulative f64 masses. Offsets limit the trie to just under 16 GiB and vocabulary string data to just under 4 GiB. Use a 64-bit target.

`Model::load` reads an owned copy. `unsafe Model::map` shares file-backed trie and dictionary pages. **Never modify or truncate the underlying file while any mapping is live.** The CLI maps snapshots and `Model::save` atomically replaces the destination. Both loaders scan the file to validate checksums, ranges and structure. CRC32 detects accidental corruption and provides no authenticity guarantee. The format is experimental.

Scoring and sampling with IDs allocate no heap memory per prediction. `score_parallel` shares one model and processes batches of complete sentences, typically 256 KiB per worker. Floating-point reduction may differ slightly from serial scoring.

## Compiled scoring

Use the original `Model` as a sampler and reference implementation. A `ScoringModel` is a separate, standalone snapshot with its own dictionary. It supports token-by-token inference and evaluation. It omits the cumulative distributions used by `sample`.

```rust
use gramjet::{Builder, EOS, Index, Precision, ScoringModel};

fn main() -> std::io::Result<()> {
    let mut builder = Builder::new(4)?.with_workers(4)?;
    builder.read("to be or not to be\nto be here\n".as_bytes())?;
    let source = builder.build()?;
    source.compile_scoring("fast.ngs", Index::Probing, Precision::F32)?;
    let model = ScoringModel::load("fast.ngs")?;
    let mut stream = model.scorer();
    let mut log_probability = 0.0;
    for word in ["to", "be", "here"] {
        log_probability += stream.advance(model.id(word))?;
    }
    log_probability += stream.advance(EOS)?;
    let sentence = [model.id("to"), model.id("be"), model.id("here")];
    let batch = model.score_batch(&[&sentence])?;
    assert!((batch.negative_log_likelihood + log_probability).abs() < 1e-8);
    Ok(())
}
```

- The compiler computes interpolated probabilities in f64 before encoding log weights. A state holds the longest useful suffix. Each match returns a log probability and a successor state. On a miss, the scorer adds the state's log backoff and follows its shorter suffix. The root handles unknown words. `Scorer::advance` takes IDs from the same model, returns natural log probabilities and resets on EOS. Clone the scorer to branch from an existing prefix.
- `score_batch` accepts slices of token IDs, inserts EOS automatically and interleaves up to eight sentences. It prefetches state rows on AArch64 and x86-64. Short rows compare four adjacent IDs at once on little-endian NEON and x86-64 SSE2, with a scalar tail and a portable fallback. No padding beyond the row is read.
- Both layouts directly index the root and scan rows of up to eight keys. Larger rows use binary search for `Index::Sorted` or linear probing at up to 75% occupancy for `Index::Probing`. Probing compares full token IDs. Empty slots increase the file size.
- `Precision::F32` stores natural logs in 32 bits. `Precision::Q16` stores the rounded negative natural log in steps of 1/1024, with a dedicated zero-probability code. Finite weights that cannot be represented cause compilation to fail. The maximum absolute rounding error for a finite conditional log probability is order / 2048 since each path uses at most that many weights. Quantized scores can change normalization slightly. Use the sampling model for exact reference probabilities.
- Scoring snapshots have 32-bit state and slot indices. Compiling needs both the source and destination mappings, an offset index and temporary continuation lists. Load with `ScoringModel::load` or use `unsafe ScoringModel::map` under the same file immutability contract as `Model::map`. Loading validates the checksum and table structure. Keep a model open to amortize this cost.

## Parallel training

`Builder::with_workers` accepts 1 through 64 workers. The default is one. A training-local Rayon pool sorts each batch and normalizes complete node ranges in parallel. When training spills to disk, a producer merges runs while the caller compiles the trie, with a bounded queue of two batches. Token interning, suffix counts and output order remain deterministic. The training worker count controls the Rayon pool, while the merge producer runs in a separate phase. RAM use still depends on vocabulary size, sort batch size, temporary tables and mapped pages.

## Global probing

Use one `GlobalScorer` per sequential stream. Create the snapshot once, then reuse it across streams. Keep the existing automaton for batches.

```rust
use gramjet::{EOS, GlobalModel, Model, Precision};

fn main() -> std::io::Result<()> {
    let source = Model::load("corpus.ngm")?;
    source.compile_global("stream.ngg", Precision::F32)?;
    let model = GlobalModel::load("stream.ngg")?;
    let mut stream = model.scorer();
    let mut logp = 0.0;
    for word in ["to", "be", "here"] {
        logp += stream.advance(model.id(word))?;
    }
    logp += stream.advance(EOS)?;
    println!("{logp}");
    Ok(())
}
```

Each prediction returns a natural log probability. EOS scores the end of the sentence and resets to BOS. An unknown word scores with backoff and clears the usable history. Invalid IDs and explicit BOS are errors. Clone a scorer to branch from the same prefix. The model also accepts UTF-8 input through `score` and `score_parallel`.

The global snapshot uses a direct unigram array and separate hash tables for orders 2 through N. Each candidate extends the previous hash with one older token. The lookup key combines the exact suffix slot and that older token. A hash collision alone cannot produce a match. Slots contain both the log probability and log backoff. On a miss, the scorer uses the backoff weights already cached for the previous history.

Table starts and buckets align to 128 bytes, one cache line on the test Mac or two 64-byte lines. A bucket contains eight F32 entries or ten Q16 entries. The compiler targets at most two-thirds occupancy and probes adjacent buckets on overflow. Slot indices are limited to 32 bits per order. The scorer issues speculative prefetch hints for candidate buckets from token IDs before resolving any suffix slots. Use `advance_without_prefetch` for controlled comparisons. Prefetch hints are available on AArch64 and x86-64.

`GlobalModel::load` uses an anonymous, page-aligned copy. `unsafe GlobalModel::map` shares file-backed pages. Keep the mapped file immutable and never truncate it. Compiling, loading and validating a large table take time, so measure the full CLI workflow separately from per-ID latency.
