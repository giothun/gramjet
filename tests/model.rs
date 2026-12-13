use gramjet::{BOS, Builder, EOS, MAX_ORDER, Model, State, UNK};
use rand::{SeedableRng, rngs::StdRng};
use std::io::BufReader;

fn train(order: usize, corpus: &str) -> Model {
    let mut builder = Builder::new(order).unwrap();
    builder.read(corpus.as_bytes()).unwrap();
    builder.build().unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

#[test]
fn hand_computed_continuation_counts_and_final_context() {
    let model = train(2, "a x\na x\nb x\nb y\n");
    // Seven distinct bigrams. x has two different predecessors, even
    // though its raw count is three. Sparse fallback leaves half the mass.
    let x = model.id("x");
    let unigram = 1. / 7. + 1. / 12.;
    close(model.probability(&State::empty(), x), unigram);
    // Bigram frequency bins are N1=3, N2=3, N3=1, N4=0.
    // Thus Y=1/3, D1=1/3 and D2=5/3.
    close(
        model.probability(&State::new(), model.id("a")),
        1. / 12. + 5. / 6. * (1. / 14. + 1. / 12.),
    );
    let mut state = State::new();
    state.push(model.id("a"));
    close(model.probability(&state, x), 1. / 6. + 5. / 6. * unigram);
    state.push(model.id("y"));
    close(model.probability(&state, EOS), 2. / 3. + unigram / 3.);
    state.push(UNK);
    close(model.probability(&state, x), unigram);
    assert_eq!(model.training_predictions(), 12);
}

#[test]
fn normalization_and_suffix_backoff_for_every_order() {
    let text = "a b c d e f g h\na b c d e f g i\na z\n\nx b k\nz b k\n";
    for order in 1..=MAX_ORDER {
        let model = train(order, text);
        let mut state = State::new();
        for word in "a b c d e f g h </s> x b k unknown b".split_whitespace() {
            let mass = (0..model.vocabulary_size() as u32)
                .map(|id| {
                    let probability = model.probability(&state, id);
                    assert!((0.0..=1.0).contains(&probability));
                    probability
                })
                .sum();
            close(mass, 1.);
            close(model.probability(&state, BOS), 0.);
            state.push(model.id(word));
        }
        let mut short = State::empty();
        short.push(model.id("b"));
        close(
            model.probability(&state, model.id("k")),
            model.probability(&short, model.id("k")),
        );
    }
}

#[test]
fn held_out_includes_oov_and_end_of_sentence() {
    let model = train(1, "a b\n");
    let score = model.score("a отсутствует\n".as_bytes()).unwrap();
    assert_eq!((score.tokens, score.oov), (3, 1));
    let known: f64 = 1. / 6. + 1. / 8.;
    close(
        score.perplexity().unwrap(),
        (known * known / 8.).powf(-1. / 3.),
    );
    assert!(model.score(&b""[..]).unwrap().perplexity().is_none());
}

#[test]
fn spill_round_trip_and_tiny_utf8_reads() {
    let text = "ёлка 🌲 雨\r\nёлка 🍏\n\nкак дела\n".repeat(12);
    let temporary = tempfile::tempdir().unwrap();
    let original = temporary.path().join("original");
    let spilled = temporary.path().join("spilled");
    let model = train(8, &text);
    model.save(&original).unwrap();
    let mut builder = Builder::with_batch_size(8, 1).unwrap();
    builder
        .read(BufReader::with_capacity(1, text.as_bytes()))
        .unwrap();
    builder.build().unwrap().save(&spilled).unwrap();
    assert_eq!(
        std::fs::read(&original).unwrap(),
        std::fs::read(&spilled).unwrap()
    );
    // SAFETY: this test exclusively owns the file and keeps it immutable.
    let mapped = unsafe { Model::map(&original) }.unwrap();
    let loaded = Model::load(&spilled).unwrap();
    for snapshot in [&model, &mapped, &loaded] {
        assert_eq!(snapshot.order(), 8);
        assert_eq!(snapshot.token(snapshot.id("🌲")), Some("🌲"));
        assert_eq!(snapshot.score(text.as_bytes()).unwrap().oov, 0);
        close(
            snapshot
                .score(text.as_bytes())
                .unwrap()
                .negative_log_likelihood,
            model
                .score(text.as_bytes())
                .unwrap()
                .negative_log_likelihood,
        );
    }
}

#[test]
fn sampler_matches_interpolation_including_singleton_paths() {
    let model = train(5, "a b c d e\na z\nb x\n");
    let mut rng = StdRng::seed_from_u64(42);
    let mut state = State::new();
    for word in ["a", "b", "c", "d"] {
        state.push(model.id(word));
        let mut counts = vec![0; model.vocabulary_size()];
        for _ in 0..50_000 {
            counts[model.sample(&state, &mut rng) as usize] += 1;
        }
        for (index, count) in counts.iter().enumerate() {
            let expected = model.probability(&state, index as u32);
            assert!((*count as f64 / 50_000. - expected).abs() < 0.01);
        }
    }
}

#[test]
fn rejects_bad_inputs_and_corrupt_files() {
    assert!(Builder::new(0).is_err());
    assert!(Builder::new(MAX_ORDER + 1).is_err());
    assert!(Builder::with_batch_size(2, 0).is_err());
    assert!(Builder::new(2).unwrap().build().is_err());
    assert!(Builder::new(2).unwrap().read(&b"<s> invalid"[..]).is_err());
    assert!(Builder::new(2).unwrap().read(&[0xff][..]).is_err());
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("snapshot");
    train(5, "one two three\n").save(&path).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    for length in [0, 8, 39, bytes.len() - 1] {
        std::fs::write(&path, &bytes[..length]).unwrap();
        assert!(Model::load(&path).is_err());
    }
    bytes[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    assert!(Model::load(&path).is_err());
    // A valid checksum must not allow an out-of-range root to reach inference.
    let checksum = crc32fast::hash(&bytes[12..]);
    bytes[8..12].copy_from_slice(&checksum.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    assert!(Model::load(&path).is_err());
}

#[test]
fn rejects_partial_sentences_after_an_error() {
    let mut builder = Builder::with_batch_size(3, 1).unwrap();
    assert!(builder.read("a b\nc </s>\n".as_bytes()).is_err());
    assert!(builder.sentence(["more"]).is_err());
    assert!(builder.build().is_err());
    let model = train(2, "a b\n");
    assert!(model.score("a </s>\n".as_bytes()).is_err());
}

#[test]
fn parallel_matches_serial_across_batches() {
    let model = train(4, "я люблю чай\nкофе и чай\n");
    let corpus = "кофе и чай\n\nя люблю воду\n".repeat(45_000) + "кофе";
    let serial = model.score(corpus.as_bytes()).unwrap();
    let parallel = model.score_parallel(corpus.as_bytes(), 3).unwrap();
    assert_eq!((serial.tokens, serial.oov), (parallel.tokens, parallel.oov));
    assert!((serial.perplexity().unwrap() - parallel.perplexity().unwrap()).abs() < 1e-8);
    assert!(model.score_parallel(corpus.as_bytes(), 0).is_err());
    assert!(model.score_parallel(&[0xff][..], 3).is_err());
}

#[test]
fn persisted_vocabulary_round_trips_every_id() {
    let words: Vec<String> = (0..10_000).map(|id| format!("слово-{id}")).collect();
    let mut builder = Builder::new(3).unwrap();
    builder.sentence(words.iter().map(String::as_str)).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("dictionary");
    builder.build().unwrap().save(&path).unwrap();
    let model = Model::load(&path).unwrap();
    for (index, word) in words.iter().enumerate() {
        let id = (index + 3) as u32;
        assert_eq!(model.id(word), id);
        assert_eq!(model.token(id), Some(word.as_str()));
    }
    assert_eq!(model.id("нет-в-словаре"), UNK);
    assert_eq!(model.token(u32::MAX), None);
}

#[test]
fn scoring_works_for_empty_sentences() {
    for order in 1..=MAX_ORDER {
        let model = train(order, "\n");
        let score = model.score("\n".as_bytes()).unwrap();
        assert_eq!(score.tokens, 1);
        assert!(score.perplexity().unwrap().is_finite());
        assert_eq!(model.vocabulary_size(), 3);
    }
}
