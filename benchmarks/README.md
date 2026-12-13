# Gramjet benchmarks

[Sequential ID latency](#sequential-id-latency) · [Linux and Xeon results](#linux-and-xeon-results) · [Parallel training](#compiled-scoring-and-parallel-training)

## End-to-end comparison

The comparison uses order 5, with a single scoring worker, and the same UTF-8 input files for all four configurations. The metrics include process startup, file validation, token lookup and scoring. They measure a complete CLI run. A long-running service that keeps the model open will have different costs.

## Reproduce

Run from the repository root on Linux or macOS with Python 3.10+ and stable Rust. To include [KenLM](https://github.com/kpu/kenlm/tree/4cb443e60b7bf2c0ddf3c745378f76cb59e254e5), build that revision in Release mode with CMake and point `KENLM` at its binary directory. These runs used macOS arm64, rustc 1.100.1, Boost 1.85.0 and the unmodified KenLM executables. Omit `--kenlm "$KENLM"` for a standalone run.

```sh
cargo build --locked --release -p ngram
KENLM=/path/to/kenlm/build/bin
mkdir -p target/bench
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o target/bench/tiny.txt
curl -fL https://mattmahoney.net/dc/enwik8.zip -o target/bench/enwik8.zip
unzip -p target/bench/enwik8.zip enwik8 > target/bench/enwik8
python3 benchmarks/compare.py target/bench/tiny.txt --kenlm "$KENLM"
python3 benchmarks/compare.py target/bench/enwik8 --kenlm "$KENLM" --runs 1 --repeat 2
python3 benchmarks/compare.py target/bench/tiny.txt --workers 4 --runs 3
python3 benchmarks/stream.py
```

[Raw results](results/) include SHA-256 digests of the source corpora. The harness lowercases text, collapses whitespace, drops empty lines and trains on the first 90% of the remaining lines. It repeats only the held-out split to amortize startup. Every line contributes one EOS. Perplexity includes OOVs. The script checks prediction and OOV counts and requires a relative perplexity difference below 0.0001 for non-quantized models.

Training time covers raw text to saved binary. For KenLM that includes `lmplz -S 512M --discount_fallback`, writing ARPA and running `build_binary`. The ARPA intermediate adds material I/O. Peak training RSS is the larger of those two processes. The Rust CLI uses the default 1,048,576-event sort batch and compiles directly to binary. The two memory settings control different things. RSS is collected via wait4 for each child and includes resident file-backed pages. Python preprocessing and its memory are outside the timed interval. Allow several GiB of scratch space for the larger test.

## Original KenLM comparison

The first measurements use the original project label `text-utils` in the tables and JSON. These historical measurements predate parallel training, the change to count-table reuse and the compiled scoring format. For current results see [compiled scoring and parallel training](#compiled-scoring-and-parallel-training). Use the same binary and corpus protocol when comparing engines.


### Tiny Shakespeare

Median of five measurements after one warm-up. The 3,278 held-out lines are repeated 50 times.

| Model | Build (s) | Build peak (MiB) | File (MiB) | Score peak (MiB) | Million tokens/s | Perplexity |
|---|---:|---:|---:|---:|---:|---:|
| text-utils | 0.046 | 19.1 | 5.90 | 8.2 | 12.63 | 534.95448 |
| KenLM Trie | 0.369 | 136.3 | 6.02 | 8.5 | 10.61 | 534.95443 |
| KenLM Probing | 0.214 | 136.3 | 12.24 | 14.7 | 26.50 | 534.95443 |
| KenLM Trie 8-bit | 0.397 | 136.3 | 3.40 | 5.9 | 10.66 | 534.68165 |

### enwik8

One measurement after one warm-up. The 91,782 held-out lines are repeated twice. These timings are indicative and do not estimate run-to-run variance.

| Model | Build (s) | Build peak (MiB) | File (MiB) | Score peak (MiB) | Million tokens/s | Perplexity |
|---|---:|---:|---:|---:|---:|---:|
| text-utils | 17.022 | 560.8 | 391.35 | 414.5 | 1.98 | 1578.63557 |
| KenLM Trie | 28.237 | 1239.6 | 421.52 | 405.8 | 3.88 | 1578.63559 |
| KenLM Probing | 21.957 | 1239.6 | 777.62 | 761.9 | 6.25 | 1578.63559 |
| KenLM Trie 8-bit | 29.737 | 1239.6 | 258.08 | 242.3 | 4.05 | 1576.30700 |

The Rust snapshot was smaller than unquantized KenLM Trie on both datasets. It built faster in this end-to-end comparison. KenLM Probing scored fastest on one worker. KenLM's 8-bit trie used the least space and changes the probabilities. The relative performance of text-utils and unquantized Trie reversed between the two corpora. These measurements do not establish an overall state-of-the-art ranking.

## Separate checks

- Four text-utils scoring workers reached 34.40 million predictions/s on the repeated Tiny Shakespeare test, with the same reported perplexity. This is a separate three-run median and uses more CPU cores.
- The streaming test pipes 2 GiB of repeated 1 KiB sentences through stdin. Training consumed 69,206,016 predictions with 36.5 MiB peak RSS. The deliberately tiny vocabulary has 32 words plus three special tokens. This checks spill and merge behavior on a long stream. Real corpora with large vocabularies and many distinct contexts require more memory.

## Compiled scoring and parallel training

Build both release binaries, then use the same source files as above. The scripts use Python 3.10+ and Unix wait4. Set the temporary directory to a volume with enough space for the sampling model, the compiled snapshot and intermediate training data.

```sh
cargo build --locked --release -p ngram
cargo build --locked --release -p gramjet --example score_bench
python3 -B benchmarks/optimized.py target/bench/tiny.txt --repeat 50
python3 -B benchmarks/optimized.py target/bench/enwik8 --repeat 2
```

These order-5 runs on macOS arm64 use the same 90/10 split as the original test. Training and CLI times are medians of three timed runs after one warm-up. The harness alternates training order and checks that every worker configuration produces the same SHA-256 digest. The CLI column includes process startup, mapping, validation, reading the held-out file and scoring on one thread. File sizes exclude the separate sampling snapshot. Conversion time is a single additional measurement per scoring file.

The last three throughput columns are **millions of predictions per second**. Each uses five timed in-process passes after one warm-up, without reopening the model. Text includes UTF-8 tokenization and vocabulary lookup. The compiled text path batches eight sentences. Sequential IDs use one state at a time. Batch IDs use independent sentence histories and prefetch. Both ID benchmarks exclude tokenization and vocabulary lookup. The benchmark retains the test set in RAM. The production CLI streams it.

### enwik8 on the current implementation

Training took 3.860 s with one worker and 3.147 s with four. [Raw results](results/optimized-enwik8.json) include peak RSS, snapshot hash, input digest and a separate load measurement.

| Layout | MiB | Compile s | CLI s | Text | Sequential IDs | Batch IDs | Perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 391.35 | — | 1.204 | 2.90 | 3.76 | — | 1578.63557 |
| sorted-f32 | 712.27 | 2.900 | 0.803 | 5.94 | 5.25 | 9.16 | 1578.63561 |
| probing-f32 | 740.51 | 2.963 | 0.799 | 6.11 | 5.18 | 9.65 | 1578.63561 |
| probing-q16 | 621.94 | 2.958 | 0.766 | 6.03 | 5.23 | 9.64 | 1578.60794 |

### Tiny Shakespeare on the current implementation

Training took 0.042 s with one worker and 0.037 s with four. [Raw results](results/optimized-tiny.json) include peak RSS, snapshot hash, input digest and a separate load measurement.

| Layout | MiB | Compile s | CLI s | Text | Sequential IDs | Batch IDs | Perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 5.90 | — | 0.085 | 14.41 | 23.65 | — | 534.95448 |
| sorted-f32 | 11.05 | 0.039 | 0.065 | 19.34 | 31.86 | 37.60 | 534.95446 |
| probing-f32 | 11.47 | 0.041 | 0.062 | 20.56 | 43.13 | 46.04 | 534.95446 |
| probing-q16 | 9.62 | 0.039 | 0.062 | 20.21 | 42.63 | 45.11 | 534.91112 |

Compilation trades space and a one-time conversion cost for faster repeated scoring. On enwik8 the probing F32 snapshot took roughly 3 s to create and saved about 0.40 s per complete CLI evaluation in this setup. Q16 reduced the compiled file by about 16% and changed perplexity slightly. Use the sampling trie for one-off runs, or when space is the priority. Probing and SIMD performance depends on branching, CPU and cache locality. These tests measure the combined implementation and do not isolate the effect of individual instructions.

## Sequential ID latency

The global index targets one stream of tokens. Models are already open and IDs are prepared separately for each vocabulary. Every sentence includes one EOS. Each process runs one untimed warm-up and seven timed passes over the same flat ID array. The table reports the median of three process medians, rotating the order of the variants. Measurements used the same Apple Silicon machine, corpora and splits described above. The C++ driver uses the native KenLM Probing API. The results describe these workloads and this CPU.

| Index | enwik8 ns/ID | enwik8 million IDs/s | Tiny Shakespeare million IDs/s | enwik8 MiB |
|---|---:|---:|---:|---:|
| Previous automaton F32 | 196.51 | 5.09 | 36.51 | 740.51 |
| Global F32 | 56.89 | 17.58 | 69.74 | 825.00 |
| Global F32 without prefetch | 60.63 | 16.49 | 68.84 | 825.00 |
| Global Q16 | 59.68 | 16.76 | 68.57 | 662.96 |
| KenLM Probing | 76.61 | 13.05 | 55.69 | 777.62 |

On [enwik8](results/global-enwik8.json), global F32 and the automaton both produced perplexity 1578.635609 for 2,898,760 predictions. Q16 produced 1578.607944, and KenLM Probing produced 1578.635576. The prefetch improvement was 6.6% on enwik8 and only 1.3% on [Tiny Shakespeare](results/global-shakespeare.txt.json), where the individual trials overlap substantially.

A separate full CLI comparison on enwik8 took 0.671 s with global F32, 0.625 s with global Q16, 0.786 s with the automaton and 0.481 s with KenLM Probing. These medians of three timed runs after one warm-up include loading, validation and vocabulary lookup. They have a different ranking from the in-process ID benchmark.

### Reproduce the sequential benchmark

Use Python 3.11+ for the latency driver. Run from the repository root with the downloaded corpora in `target/bench`. To reproduce the smaller run, replace `enwik8` with `tiny.txt` and set repetitions to 50.

```sh
cargo build --locked --release -p ngram
cargo build --locked --release -p gramjet --example latency
python3 - <<'PY'
from pathlib import Path
work = Path("target/bench")
text = (work / "enwik8").read_text(encoding="utf-8")
lines = [" ".join(line.lower().split()) + "\n" for line in text.splitlines() if line.strip()]
split = 9 * len(lines) // 10
repetitions = 2
(work / "train").write_text("".join(lines[:split]), encoding="utf-8")
(work / "test").write_text("".join(lines[split:]) * repetitions, encoding="utf-8")
PY
work=target/bench
target/release/ngram train --workers 4 -o "$work/base.ngm" "$work/train"
target/release/ngram compile "$work/base.ngm" -o "$work/batch.ngs"
target/release/ngram compile "$work/base.ngm" --index global -o "$work/fast.ngg"
target/release/ngram compile "$work/base.ngm" --index global --precision q16 -o "$work/small.ngg"
python3 benchmarks/latency.py "$work/test" "$work/batch.ngs" "$work/fast.ngg" --quantized "$work/small.ngg"
```

To add KenLM, point `KENLM_SRC` at its source tree, `KENLM_BUILD` at the CMake build tree and `BOOST` at a Boost tree with static libraries under `stage/lib`. Match the maximum order and linker options of the local KenLM build.

```sh
c++ -O3 -DNDEBUG -std=c++17 -DKENLM_MAX_ORDER=6 -I"$KENLM_SRC" -I"$BOOST" \
    benchmarks/kenlm_latency.cc -L"$KENLM_BUILD/lib" -lkenlm -lkenlm_util \
    -L"$BOOST/stage/lib" -lboost_thread -lboost_system -lboost_atomic \
    -lz -lbz2 -llzma -o target/kenlm_latency
"$KENLM_BUILD/bin/lmplz" -o 5 -S 512M -T "$work" --discount_fallback < "$work/train" > "$work/lm.arpa"
"$KENLM_BUILD/bin/build_binary" probing "$work/lm.arpa" "$work/probing"
python3 benchmarks/latency.py "$work/test" "$work/batch.ngs" "$work/fast.ngg" \
    --quantized "$work/small.ngg" --kenlm "$work/probing"
```

### Counters

On macOS the latency example reads per-process retired instructions and cycles via `proc_pid_rusage` before and after the seven timed passes. IPC means retired instructions per cycle. The median enwik8 trial used 191.6 instructions and 854.6 cycles per ID for the automaton (IPC 0.224), versus 282.4 instructions and 227.8 cycles for global F32 (IPC 1.240). The counters cover all seven passes of the representative process. The timings alone cannot attribute the improvement to cache misses or branch prediction.

On a Linux host with suitable PMU access, add `--perf` to the Python command to run an extra profiling pass for each Rust layout. The [perf stat control interface](https://man7.org/linux/man-pages/man1/perf-stat.1.html) enables measurement after warm-up and disables it before teardown. The driver preserves raw output for cycles, instructions, cache misses, branch misses and frontend/backend stalled cycles. Event availability depends on the CPU and kernel. The macOS run did not measure these extra events.

## Linux and Xeon results

The same order-5 models were evaluated on Linux x86-64 on an Intel Xeon Gold 6338. Each single-stream test used one pinned logical CPU. The test corpus digests and training snapshot digests matched the macOS runs. The benchmark used a shared machine with no frequency lock, so the recorded trial ranges matter.

| Layout | enwik8 million IDs/s | Tiny Shakespeare million IDs/s | enwik8 ns/ID | enwik8 MiB |
|---|---:|---:|---:|---:|
| Automaton F32 | 2.71 | 13.52 | 369.00 | 740.51 |
| Global F32 | 6.54 | 21.27 | 152.80 | 825.00 |
| Global F32 without prefetch | 5.86 | 20.88 | 170.59 | 825.00 |
| Global Q16 | 6.71 | 21.29 | 149.13 | 662.96 |
| KenLM Probing | 5.59 | 17.36 | 178.96 | 777.62 |

[enwik8 measurements](results/global-xeon-enwik8.json) and [Tiny Shakespeare measurements](results/global-xeon-tiny.json) include Linux perf counts. The Xeon run used two extra user-space counter groups per model. The first collected cycles, instructions, cache references, cache misses, branches and branch misses. The second collected cycles, instructions, `cycle_activity.stalls_total`, `cycle_activity.stalls_mem_any` and `idq_uops_not_delivered.core`. The latter events depend on the processor. The KenLM driver used an extra control handshake around the same seven passes for this profiling step. The timing runs used the standard driver.

On enwik8, global F32 retired 0.82 instructions per cycle versus 0.23 for the automaton. The fraction of cycles stalled with an outstanding load declined from 82.1% to 52.2%. A stall with an outstanding load does not establish that the load caused the stall.
