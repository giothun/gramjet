//! Single-threaded timings, including separate snapshot load and hot scoring.
//! The entire evaluation set is intentionally held in memory for repeated passes.
use gramjet::{EOS, GlobalModel, Model, Score, ScoringModel, State, Token};
use std::{env, fs, hint::black_box, io, time::Instant};

fn median(mut score: impl FnMut() -> io::Result<Score>) -> io::Result<(f64, Score)> {
    let reference = score()?;
    let mut elapsed = [0.; 5];
    for seconds in &mut elapsed {
        let start = Instant::now();
        let actual = black_box(score()?);
        *seconds = start.elapsed().as_secs_f64();
        assert_eq!(actual.tokens, reference.tokens);
        assert_eq!(
            actual.negative_log_likelihood,
            reference.negative_log_likelihood
        );
    }
    elapsed.sort_by(f64::total_cmp);
    Ok((elapsed[2], reference))
}

fn tokenize(text: &str, lookup: impl Fn(&str) -> Token) -> Vec<Vec<Token>> {
    text.lines()
        .map(|line| line.split_whitespace().map(&lookup).collect())
        .collect()
}

fn serial_ids(
    sentences: &[Vec<Token>],
    mut advance: impl FnMut(Token) -> io::Result<f64>,
) -> io::Result<Score> {
    let mut score = Score::default();
    for sentence in sentences {
        for token in sentence.iter().copied().chain([EOS]) {
            score.negative_log_likelihood -= advance(token)?;
            score.tokens += 1;
        }
    }
    Ok(score)
}

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let path = args.next().expect("expected snapshot path");
    let text = fs::read_to_string(args.next().expect("expected corpus path"))?;
    let compiled = ScoringModel::is_snapshot(&path)?;
    let global = GlobalModel::is_snapshot(&path)?;
    let start = Instant::now();
    let load;
    let (stream, result);
    let ids;
    let mut batch = None;
    if global {
        // SAFETY: bench inputs must remain immutable for the duration of a run.
        let model = unsafe { GlobalModel::map(path) }?;
        load = start.elapsed();
        (stream, result) = median(|| model.score(text.as_bytes()))?;
        let sentences = tokenize(&text, |text| model.id(text));
        ids = median(|| {
            let mut scorer = model.scorer();
            serial_ids(&sentences, |token| scorer.advance(token))
        })?
        .0;
    } else if compiled {
        // SAFETY: bench inputs must remain immutable for the duration of a run.
        let model = unsafe { ScoringModel::map(path) }?;
        load = start.elapsed();
        (stream, result) = median(|| model.score(text.as_bytes()))?;
        let sentences = tokenize(&text, |text| model.id(text));
        let slices: Vec<_> = sentences.iter().map(Vec::as_slice).collect();
        ids = median(|| {
            let mut scorer = model.scorer();
            serial_ids(&sentences, |token| scorer.advance(token))
        })?
        .0;
        batch = Some(median(|| model.score_batch(&slices))?.0);
    } else {
        // SAFETY: same input immutability requirement as above.
        let model = unsafe { Model::map(path) }?;
        load = start.elapsed();
        (stream, result) = median(|| model.score(text.as_bytes()))?;
        let sentences = tokenize(&text, |text| model.id(text));
        ids = median(|| {
            let mut score = Score::default();
            for sentence in &sentences {
                let mut state = State::new();
                for token in sentence.iter().copied().chain([EOS]) {
                    score.negative_log_likelihood -= model.probability(&state, token).ln();
                    state.push(token);
                    score.tokens += 1;
                }
            }
            Ok(score)
        })?
        .0;
    }
    let speed = |seconds: f64| (result.tokens as f64 / seconds).round() as u64;
    let batch_rate = batch
        .map(speed)
        .map(|value| value.to_string())
        .unwrap_or_else(|| "null".to_owned());
    println!(
        r#"{{"load_s":{},"text_tokens_s":{},"id_tokens_s":{},"batch_id_tokens_s":{},"tokens":{},"oov":{},"perplexity":{}}}"#,
        load.as_secs_f64(),
        speed(stream),
        speed(ids),
        batch_rate,
        result.tokens,
        result.oov,
        result.perplexity().expect("empty test corpus")
    );
    Ok(())
}
