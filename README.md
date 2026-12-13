<h1 align="center">Gramjet</h1>

<p align="center">
  <strong>Fast, local N-gram language models for Rust.</strong><br>
  Train on your own text. Rank completions, score sentences and generate samples on CPU.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#rust-api">Rust API</a> ·
  <a href="#performance">Performance</a> ·
  <a href="docs/library.md">Library guide</a> ·
  <a href="LICENSE">MIT</a>
</p>

**17.58 million predictions per second on a single CPU thread.** On enwik8, Gramjet’s global F32 index delivered **35% higher throughput than KenLM Probing** on Apple Silicon and **17% higher throughput** on an Intel Xeon Gold 6338. The benchmark scores pre-tokenized IDs on warm models. [See the measurements and trade-offs](#performance).

## Why Gramjet?

- **Score as you type.** Feed one token at a time into a stateful scorer. Clone its history to rank several completions without replaying the prefix.
- **Train on a text stream.** Pipe UTF-8 sentences into the CLI. Gramjet interns words, sorts batches in parallel and merges them on disk.
- **Train once, serve different workloads.** Keep a compact model for sampling, compile an index for sequential queries or score batches of independent sentences. Each file includes its own vocabulary.

Gramjet supports word-level models of orders 1 through 8 with interpolated modified Kneser–Ney smoothing. It runs locally as a Rust library or a standalone CLI.

## Quick start

**Who chased whom?** Train a trigram model on four sentences, then give it two new sentences with exactly the same words in different orders.

Use stable Rust on a 64-bit target.

```sh
git clone https://github.com/giothun/gramjet.git
cd gramjet
cargo build --locked --release -p ngram
ngram=./target/release/ngram

printf '%s\n' \
  'the dog chased the ball' \
  'the dog chased the fox' \
  'the cat watched the dog' \
  'the fox watched the cat' |
  "$ngram" train --order 3 -o pets.ngm

"$ngram" compile pets.ngm --index global -o pets.ngg
printf '%s\n' 'the dog chased the cat' | "$ngram" score pets.ngg
printf '%s\n' 'the cat chased the dog' | "$ngram" score pets.ngg
```

| Sentence | Perplexity ↓ |
|---|---:|
| `the dog chased the cat` | **2.56** |
| `the cat chased the dog` | 5.03 |

Lower perplexity means the model found the sentence more predictable. It saw **the dog chased** twice during training. It never saw either complete test sentence.

Each line is one sentence. Whitespace separates tokens, and you control casing and punctuation. An order of 3 uses the two previous words. Scoring includes unknown words and one end-of-sentence prediction per line.

## Rust API

Add Gramjet to a Rust project with `cargo add --git https://github.com/giothun/gramjet.git gramjet`. With `pets.ngg` from the quick start in your working directory, compare two possible next words.

```rust
use gramjet::GlobalModel;

fn main() -> std::io::Result<()> {
    let model = GlobalModel::load("pets.ngg")?;
    let mut prefix = model.scorer();
    for word in ["the", "dog"] {
        prefix.advance(model.id(word))?;
    }

    for candidate in ["chased", "watched"] {
        let logp = prefix.clone().advance(model.id(candidate))?;
        println!("{candidate}: {:.1}%", logp.exp() * 100.0);
    }
    Ok(())
}
```

After **the dog**, the model gives **chased** a 48.0% probability and **watched** a 3.1% probability. Each clone shares the model and keeps its own history. `advance` returns the natural log probability of the next word. [Train directly in Rust](docs/library.md#use-from-rust) or [explore the global index](docs/library.md#global-probing).

## Choose a model layout

| Workload | File | Rust entry point |
|---|---|---|
| Sampling and occasional scoring | `.ngm` | `Model` |
| One sequential stream | `.ngg` | `GlobalModel::scorer` |
| Independent sentences in batches | `.ngs` | `ScoringModel::score_batch` |

```sh
"$ngram" generate pets.ngm --prompt 'the dog' --seed 42 --length 20
"$ngram" compile pets.ngm --index probing --precision q16 -o batch.ngs
printf '%s\n' 'the dog chased the cat' 'the cat chased the dog' |
  "$ngram" score batch.ngs --workers 4
```

Compiled indexes support F32 and quantized Q16 log weights. Q16 saves space with a small change in perplexity. Keep the original `.ngm` for generation. The CLI recognizes formats by signature.

For larger corpora, start with `train --workers 4 --batch-size 1048576`. Batch size controls the sort buffer. Total memory also depends on the vocabulary, longest sentence and mapped pages. **Keep mapped files immutable while scoring.** The binary formats are experimental. [Memory and storage guide](docs/library.md#memory-and-storage)

## Performance

Single-stream scoring on enwik8, in **millions of predictions per second**. All engines used order 5, one CPU thread and the same held-out sentences.

| CPU | Gramjet automaton F32 | Gramjet global F32 | Gramjet global Q16 | KenLM Probing |
|---|---:|---:|---:|---:|
| [Apple Silicon](benchmarks/results/global-enwik8.json) | 5.09 | **17.58** | 16.76 | 13.05 |
| [Intel Xeon Gold 6338](benchmarks/results/global-xeon-enwik8.json) | 2.71 | 6.54 | **6.71** | 5.59 |

The benchmark uses pre-tokenized IDs and a warm model. Each cell reports the median of three process medians, with seven timed passes per process. Gramjet global F32 and KenLM Probing both scored **1578.636 perplexity** to three decimal places.

**What does that speed cost?** The global F32 index occupied 825 MiB, compared with 778 MiB for KenLM Probing and 663 MiB for Gramjet global Q16. For a one-off CLI run on the Mac, including loading and tokenization, KenLM Probing finished in 0.48 s and Gramjet global F32 in 0.67 s.

[Reproduce the benchmark](benchmarks/README.md#reproduce-the-sequential-benchmark) · [Inspect Linux perf counters](benchmarks/README.md#linux-and-xeon-results) · [Browse all results](benchmarks/results)

## Development

```sh
cargo test --workspace --locked --release
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
```

## License

[MIT](LICENSE)
