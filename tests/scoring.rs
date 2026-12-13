use gramjet::{BOS, Builder, EOS, Index, MAX_ORDER, Model, Precision, ScoringModel, State, UNK};
use std::fs;

fn train(order: usize) -> Model {
    let mut builder = Builder::new(order).unwrap();
    // Exercise every linear/SIMD width, both sides of the probing threshold,
    // a chain of singletons, repeated predictions and empty sentences.
    for width in 1..=25 {
        for word in 0..width {
            let sentence = format!("row{width} продолжение{word} end\n");
            builder.read(sentence.as_bytes()).unwrap();
        }
    }
    builder
        .read("a b c d e f g h i\na b c d e f g x\n\nx\nx\n".as_bytes())
        .unwrap();
    builder.build().unwrap()
}

fn compare_log(actual: f64, reference: f64, precision: Precision, order: usize) {
    let tolerance = match precision {
        Precision::F32 => 0.00001,
        Precision::Q16 => order as f64 / 2048. + 1e-10,
    };
    assert!(
        actual == reference || (actual - reference).abs() <= tolerance,
        "{actual} vs {reference} with {precision:?} at order {order}"
    );
}

#[test]
fn every_order_and_layout_matches_the_sampler() {
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("scores");
    for order in 1..=MAX_ORDER {
        let model = train(order);
        for index in [Index::Sorted, Index::Probing] {
            let mut size = 0;
            for precision in [Precision::F32, Precision::Q16] {
                model.compile_scoring(&path, index, precision).unwrap();
                assert!(ScoringModel::is_snapshot(&path).unwrap());
                let scoring = ScoringModel::load(&path).unwrap();
                assert_eq!(
                    (scoring.index(), scoring.precision(), scoring.order()),
                    (index, precision, order)
                );
                if precision == Precision::F32 {
                    size = scoring.size_bytes();
                } else {
                    assert!(scoring.size_bytes() < size);
                }
                let mut scorer = scoring.scorer();
                let mut state = State::new();
                let mut tokens = vec![EOS, UNK, EOS];
                for width in 1..=25 {
                    tokens.extend([
                        model.id(&format!("row{width}")),
                        model.id(&format!("продолжение{}", width - 1)),
                        model.id("end"),
                        EOS,
                    ]);
                }
                tokens.extend(
                    "a b c d e f g h i </s> unknown a b c x </s> x"
                        .split_whitespace()
                        .map(|text| model.id(text)),
                );
                for id in tokens {
                    for target in 0..model.vocabulary_size() as u32 {
                        if target == BOS {
                            continue;
                        }
                        let expected = model.probability(&state, target).ln();
                        let actual = scorer.clone().advance(target).unwrap();
                        compare_log(actual, expected, precision, order);
                    }
                    scorer.advance(id).unwrap();
                    state.push(id);
                }
                assert!(scorer.advance(BOS).is_err());
                assert!(scorer.advance(u32::MAX).is_err());
                scorer.reset();
                assert_eq!(
                    scorer.advance(UNK).unwrap(),
                    scoring.scorer().advance(UNK).unwrap()
                );
            }
        }
    }
}

#[test]
fn batch_and_parallel_score_match_streaming() {
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("fast");
    let model = train(5);
    model
        .compile_scoring(&path, Index::Probing, Precision::Q16)
        .unwrap();
    // SAFETY: this test owns the snapshot and never writes to it again.
    let scoring = unsafe { ScoringModel::map(&path) }.unwrap();
    let text = "a b c d e f g h i\n\nx\nnew word\nrow4 продолжение3\n".repeat(18000) + "a b";
    let serial = scoring.score(text.as_bytes()).unwrap();
    let parallel = scoring.score_parallel(text.as_bytes(), 3).unwrap();
    let tokens: Vec<Vec<u32>> = text
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|word| scoring.id(word))
                .collect()
        })
        .collect();
    let slices: Vec<_> = tokens.iter().map(Vec::as_slice).collect();
    let batch = scoring.score_batch(&slices).unwrap();
    for result in [batch, parallel] {
        assert_eq!((result.tokens, result.oov), (serial.tokens, serial.oov));
        assert_eq!(
            result.negative_log_likelihood,
            serial.negative_log_likelihood
        );
    }
    assert!(scoring.score_batch(&[&[BOS]]).is_err());
    assert!(scoring.score_batch(&[&[EOS]]).is_err());
    assert!(scoring.score_batch(&[&[u32::MAX]]).is_err());
    assert!(scoring.score_batch(&[]).unwrap().perplexity().is_none());
    assert!(scoring.score_parallel(text.as_bytes(), 0).is_err());
}

#[test]
fn parallel_training_is_byte_identical_even_with_spills() {
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("train");
    let mut corpus = String::new();
    for i in 0..25000 {
        corpus.push_str(&format!("слово{} вариант{} 🌊 {}\n", i % 1234, i % 150, i));
    }
    let mut reference = None;
    for (batch, workers) in [(200000, 1), (200000, 4), (4096, 2), (4096, 4)] {
        let mut builder = Builder::with_batch_size(5, batch)
            .unwrap()
            .with_workers(workers)
            .unwrap();
        builder.read(corpus.as_bytes()).unwrap();
        builder.build().unwrap().save(&path).unwrap();
        let data = fs::read(&path).unwrap();
        if let Some(expected) = &reference {
            assert!(&data == expected);
        } else {
            reference = Some(data);
        }
    }
    for workers in [0, 65] {
        assert!(Builder::new(3).unwrap().with_workers(workers).is_err());
    }
}

#[test]
fn malformed_scoring_tables_cannot_create_cycles() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("broken");
    train(3)
        .compile_scoring(&file, Index::Probing, Precision::F32)
        .unwrap();
    let mut bytes = fs::read(&file).unwrap();
    fs::write(&file, &bytes[..bytes.len() - 1]).unwrap();
    assert!(ScoringModel::load(&file).is_err());
    // State 1 must have a strictly smaller suffix, even with a valid CRC.
    bytes[64..68].copy_from_slice(&1u32.to_le_bytes());
    let crc = crc32fast::hash(&bytes[12..]);
    bytes[8..12].copy_from_slice(&crc.to_le_bytes());
    fs::write(&file, bytes).unwrap();
    assert!(ScoringModel::load(&file).is_err());
}

#[test]
fn global_matches_automaton_for_all_orders_and_both_precisions() {
    use gramjet::GlobalModel;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("global");
    let other = temp.path().join("automaton");
    let mut random = StdRng::seed_from_u64(2026);
    for order in 1..=MAX_ORDER {
        let source = train(order);
        for precision in [Precision::F32, Precision::Q16] {
            source.compile_global(&path, precision).unwrap();
            source
                .compile_scoring(&other, Index::Probing, precision)
                .unwrap();
            let fast = GlobalModel::load(&path).unwrap();
            assert_eq!(fast.order(), order);
            assert_eq!(fast.precision(), precision);
            let automaton = ScoringModel::load(&other).unwrap();
            let mut reference = automaton.scorer();
            let mut global = fast.scorer();
            let mut plain = fast.scorer();
            let mut history = State::new();
            let mut ids: Vec<_> =
                "a b c d e f g h i </s> a b c d e f g x </s> unknown x </s> </s> x"
                    .split_whitespace()
                    .map(|text| fast.id(text))
                    .collect();
            for width in 1..=25 {
                for word in 0..width {
                    ids.extend([
                        source.id(&format!("row{width}")),
                        source.id(&format!("продолжение{word}")),
                        source.id("end"),
                        EOS,
                    ]);
                }
            }
            ids.extend(
                (0..4000)
                    .map(|_| random.random_range(0..source.vocabulary_size() as u32))
                    .filter(|&id| id != BOS),
            );
            for id in ids {
                let score = global.advance(id).unwrap();
                assert_eq!(score, plain.advance_without_prefetch(id).unwrap());
                compare_log(score, reference.advance(id).unwrap(), Precision::F32, order);
                compare_log(
                    score,
                    source.probability(&history, id).ln(),
                    precision,
                    order,
                );
                history.push(id);
            }
            assert!(global.advance(BOS).is_err());
            assert!(global.advance(u32::MAX).is_err());
            global.reset();
            assert_eq!(
                global.advance(UNK).unwrap(),
                fast.scorer().advance(UNK).unwrap()
            );
        }
    }
}

#[test]
fn global_parallel_and_corruption_checks() {
    use gramjet::GlobalModel;
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("global");
    let model = train(5);
    model.compile_global(&path, Precision::Q16).unwrap();
    assert!(GlobalModel::is_snapshot(&path).unwrap());
    {
        // SAFETY: this test is the sole owner and keeps the file immutable for this scope.
        let scorer = unsafe { GlobalModel::map(&path) }.unwrap();
        let text = "a b c d e f g h i\n\nx\nnew word\nrow4 продолжение3\n".repeat(18000) + "a b";
        let serial = scorer.score(text.as_bytes()).unwrap();
        let parallel = scorer.score_parallel(text.as_bytes(), 3).unwrap();
        assert_eq!((serial.tokens, serial.oov), (parallel.tokens, parallel.oov));
        assert_eq!(
            serial.negative_log_likelihood,
            parallel.negative_log_likelihood
        );
        assert!(scorer.score("x </s>".as_bytes()).is_err());
        assert!(scorer.score_parallel(&b""[..], 65).is_err());
    }
    let bytes = fs::read(&path).unwrap();
    for length in [0, 127, bytes.len() - 1] {
        fs::write(&path, &bytes[..length]).unwrap();
        assert!(GlobalModel::load(&path).is_err());
    }
    for (offset, invalid) in [(12, 0), (13, 8), (20, 0), (20, u32::MAX), (16, u32::MAX)] {
        let mut corrupt = bytes.clone();
        corrupt[offset..offset + 4].copy_from_slice(&u32::to_le_bytes(invalid));
        let crc = crc32fast::hash(&corrupt[12..]);
        corrupt[8..12].copy_from_slice(&crc.to_le_bytes());
        fs::write(&path, corrupt).unwrap();
        assert!(GlobalModel::load(&path).is_err());
    }
}
