//! CLI for the streaming model. See README for the corpus contract.
use clap::{Parser, ValueEnum};
use gramjet::{Builder, EOS, GlobalModel, Index, Model, Precision, ScoringModel, State};
use rand::{SeedableRng, rngs::StdRng};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Layout {
    Sorted,
    Probing,
    /// Per-order hash tables for sequential scoring.
    Global,
}
#[derive(Clone, Copy, ValueEnum)]
enum Weights {
    F32,
    Q16,
}

#[derive(Parser)]
#[command(
    version,
    about = "Train and query interpolated modified Kneser-Ney models"
)]
enum Command {
    /// Train on whitespace-separated tokens, one sentence per line.
    Train {
        #[arg(short = 'n', long, default_value_t = 5)]
        order: usize,
        /// Events per in-memory sort batch. Larger inputs use temporary files.
        #[arg(long, default_value_t = 1 << 20)]
        batch_size: usize,
        /// Sorting and normalization threads (1..=64).
        #[arg(long, default_value_t = 1)]
        workers: usize,
        #[arg(short, long)]
        output: PathBuf,
        /// Read from stdin when omitted.
        input: Option<PathBuf>,
    },
    /// Compile a standalone scoring index from a sampling model.
    Compile {
        model: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value = "probing")]
        index: Layout,
        #[arg(long, value_enum, default_value = "f32")]
        precision: Weights,
    },
    /// Print held-out perplexity, including unknown words and end-of-sentence.
    Score {
        model: PathBuf,
        /// Number of parallel sentence scorers sharing one model (1..=64).
        #[arg(long, default_value_t = 1)]
        workers: usize,
        /// Read from stdin when omitted.
        input: Option<PathBuf>,
    },
    /// Sample continuations, starting a new line on EOS.
    Generate {
        model: PathBuf,
        #[arg(long, default_value = "")]
        prompt: String,
        #[arg(long, default_value_t = 50)]
        length: usize,
        /// Seed for repeatable sampling with the same build.
        #[arg(long)]
        seed: Option<u64>,
    },
}
fn reader(path: Option<PathBuf>) -> io::Result<Box<dyn BufRead>> {
    if let Some(path) = path {
        Ok(Box::new(BufReader::new(File::open(path)?)))
    } else {
        Ok(Box::new(io::stdin().lock()))
    }
}

fn open(path: PathBuf) -> io::Result<Model> {
    if ScoringModel::is_snapshot(&path)? || GlobalModel::is_snapshot(&path)? {
        return Err(io::Error::other(
            "this operation requires the original sampling model (.ngm)",
        ));
    }
    // SAFETY: CLI inputs must remain immutable while in use. The train
    // command always replaces snapshots by atomic rename.
    unsafe { Model::map(path) }
}

fn main() -> io::Result<()> {
    match Command::parse() {
        Command::Train {
            order,
            batch_size,
            workers,
            output,
            input,
        } => {
            if output.exists()
                && input
                    .as_ref()
                    .is_some_and(|path| path.canonicalize().ok() == output.canonicalize().ok())
            {
                return Err(io::Error::other("input and output must be different files"));
            }
            let mut builder = Builder::with_batch_size(order, batch_size)?.with_workers(workers)?;
            builder.read(reader(input)?)?;
            let model = builder.build()?;
            model.save(output)?;
            println!(
                "predictions={} vocabulary={} contexts={} bytes={}",
                model.training_predictions(),
                model.vocabulary_size(),
                model.contexts(),
                model.size_bytes()
            );
        }
        Command::Compile {
            model,
            output,
            index,
            precision,
        } => {
            if output.exists() && model.canonicalize()? == output.canonicalize()? {
                return Err(io::Error::other("preserve the input sampling model"));
            }
            let precision = match precision {
                Weights::F32 => Precision::F32,
                Weights::Q16 => Precision::Q16,
            };
            let source = open(model)?;
            match index {
                Layout::Global => source.compile_global(&output, precision)?,
                Layout::Probing => source.compile_scoring(&output, Index::Probing, precision)?,
                Layout::Sorted => source.compile_scoring(&output, Index::Sorted, precision)?,
            }
            println!(
                "index={index:?} precision={precision:?} bytes={}",
                output.metadata()?.len()
            );
        }
        Command::Score {
            model,
            input,
            workers,
        } => {
            let score = if GlobalModel::is_snapshot(&model)? {
                // SAFETY: CLI snapshots must stay immutable during use.
                let scorer = unsafe { GlobalModel::map(&model)? };
                scorer.score_parallel(reader(input)?, workers)?
            } else if ScoringModel::is_snapshot(&model)? {
                // SAFETY: CLI snapshots must stay immutable during use.
                let scorer = unsafe { ScoringModel::map(&model)? };
                scorer.score_parallel(reader(input)?, workers)?
            } else {
                // SAFETY: the sampling snapshot must also remain immutable.
                unsafe { Model::map(model)? }.score_parallel(reader(input)?, workers)?
            };
            let perplexity = score
                .perplexity()
                .ok_or_else(|| io::Error::other("empty evaluation corpus"))?;
            println!(
                "tokens={} oov={} perplexity={:.8}",
                score.tokens, score.oov, perplexity
            );
        }
        Command::Generate {
            model,
            prompt,
            length,
            seed,
        } => {
            let model = open(model)?;
            let mut rng = if let Some(seed) = seed {
                StdRng::seed_from_u64(seed)
            } else {
                StdRng::from_os_rng()
            };
            let mut state = State::new();
            for token in prompt.split_whitespace() {
                state.push(model.id(token));
            }
            let mut output = io::stdout().lock();
            write!(output, "{prompt}")?;
            let mut space = !prompt.is_empty();
            for _ in 0..length {
                let id = model.sample(&state, &mut rng);
                state.push(id);
                if id == EOS {
                    writeln!(output)?;
                    space = false;
                } else {
                    if space {
                        write!(output, " ")?;
                    }
                    write!(output, "{}", model.token(id).unwrap())?;
                    space = true;
                }
            }
            if space {
                writeln!(output)?;
            }
        }
    }
    Ok(())
}
