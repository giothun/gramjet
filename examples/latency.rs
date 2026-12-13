//! Single-stream benchmark. All timed iterations reuse one mapping and the
//! same contiguous ID buffer. On macOS sample the current process only.
use gramjet::{EOS, GlobalModel, ScoringModel, Token};
use std::{
    env, fs,
    hint::black_box,
    io::{self, Write},
    time::Instant,
};

#[cfg(target_os = "macos")]
fn counters() -> Option<(u64, u64)> {
    use std::mem::MaybeUninit;
    let mut usage = MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: proc_pid_rusage writes the V4 record to this aligned buffer.
    // Its C signature uses an opaque output pointer for every ABI version.
    let result = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            usage.as_mut_ptr().cast(),
        )
    };
    if result != 0 {
        return None;
    }
    // SAFETY: the successful call initialized all fields in the V4 record.
    let usage = unsafe { usage.assume_init() };
    Some((usage.ri_instructions, usage.ri_cycles))
}

#[cfg(not(target_os = "macos"))]
fn counters() -> Option<(u64, u64)> {
    None
}

fn tokenize(text: &str, lookup: impl Fn(&str) -> Token) -> Vec<Token> {
    text.lines()
        .flat_map(|line| line.split_whitespace().map(&lookup).chain([EOS]))
        .collect()
}

fn run(ids: &[Token], mut advance: impl FnMut(Token) -> io::Result<f64>) -> io::Result<()> {
    if ids.is_empty() {
        return Err(io::Error::other("empty corpus"));
    }
    let mut evaluate = || -> io::Result<f64> {
        let mut sum = 0.;
        for &id in black_box(ids) {
            sum += advance(id)?;
        }
        Ok(black_box(sum))
    };
    let expected = evaluate()?;
    // A perf-stat controller can attach after loading and warmup, and stop
    // counting before the CLI prints results or drops the input buffers.
    let gated = env::var_os("NGRAM_PERF_GATE").is_some();
    let gate = |message: &str| -> io::Result<()> {
        if gated {
            println!("{message}");
            io::stdout().flush()?;
            if io::stdin().read_line(&mut String::new())? == 0 {
                return Err(io::Error::other("controller disconnected"));
            }
        }
        Ok(())
    };
    let mut times = [0.; 7];
    gate("ready")?;
    let before = counters();
    for seconds in &mut times {
        let start = Instant::now();
        let sum = evaluate()?;
        *seconds = start.elapsed().as_secs_f64();
        assert_eq!(sum, expected);
    }
    let after = counters();
    gate("done")?;
    times.sort_by(f64::total_cmp);
    let elapsed = times[times.len() / 2];
    let tokens = ids.len() as f64;
    let mut stats = "null".to_owned();
    if let (Some((i0, c0)), Some((i1, c1))) = (before, after)
        && c1 > c0
        && i1 > i0
    {
        let instructions = (i1 - i0) as f64;
        let cycles = (c1 - c0) as f64;
        let n = tokens * times.len() as f64;
        stats = format!(
            r#"{{"instructions_per_token":{:.3},"cycles_per_token":{:.3},"ipc":{:.3}}}"#,
            instructions / n,
            cycles / n,
            instructions / cycles
        );
    }
    println!(
        r#"{{"tokens":{},"perplexity":{},"ns_per_token":{:.3},"tokens_s":{:.0},"counters":{}}}"#,
        ids.len(),
        (-expected / tokens).exp(),
        elapsed * 1e9 / tokens,
        tokens / elapsed,
        stats
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let path = args.next().expect("expected compiled snapshot");
    let text = fs::read_to_string(args.next().expect("expected corpus"))?;
    let no_prefetch = match args.next() {
        None => false,
        Some(arg) if arg == "--no-prefetch" => true,
        _ => return Err(io::Error::other("expected --no-prefetch")),
    };
    if GlobalModel::is_snapshot(&path)? {
        // SAFETY: the benchmark requires immutable input files.
        let model = unsafe { GlobalModel::map(path) }?;
        let ids = tokenize(&text, |text| model.id(text));
        let mut stream = model.scorer();
        if no_prefetch {
            run(&ids, |token| stream.advance_without_prefetch(token))
        } else {
            run(&ids, |token| stream.advance(token))
        }
    } else {
        if no_prefetch {
            return Err(io::Error::other("expected a global model"));
        }
        // SAFETY: the benchmark requires immutable input files.
        let model = unsafe { ScoringModel::map(path) }?;
        let ids = tokenize(&text, |text| model.id(text));
        let mut stream = model.scorer();
        run(&ids, |token| stream.advance(token))
    }
}
