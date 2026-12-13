use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ngram"))
}

#[test]
fn pipeline_and_repeatable_generation() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("model.ngm");
    let mut train = cli()
        .args(["train", "-n", "3", "--batch-size", "2", "-o"])
        .arg(&path)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    train
        .stdin
        .take()
        .unwrap()
        .write_all("море и небо\nморе и ветер\n".as_bytes())
        .unwrap();
    assert!(train.wait().unwrap().success());
    let test = directory.path().join("test");
    fs::write(&test, "море и солнце\n").unwrap();
    let score = cli().arg("score").arg(&path).arg(&test).output().unwrap();
    assert!(score.status.success());
    assert!(
        String::from_utf8(score.stdout)
            .unwrap()
            .starts_with("tokens=4 oov=1 perplexity=")
    );
    let mut generate = cli();
    generate
        .arg("generate")
        .arg(&path)
        .args(["--prompt", "море", "--seed", "123", "--length", "30"]);
    let first = generate.output().unwrap();
    assert!(first.status.success());
    assert!(first.stdout.starts_with("море".as_bytes()));
    assert_eq!(first.stdout, generate.output().unwrap().stdout);
}

#[test]
fn invalid_training_preserves_files() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("source");
    fs::write(&input, "a b c\n").unwrap();
    let result = cli()
        .args(["train", "-o"])
        .arg(&input)
        .arg(&input)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert_eq!(fs::read_to_string(&input).unwrap(), "a b c\n");
    let result = cli()
        .args(["train", "-n", "0", "-o"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert_eq!(fs::read_to_string(&input).unwrap(), "a b c\n");
}

#[test]
fn compiled_snapshots_are_standalone_and_keep_sampling_intact() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("input");
    let base = directory.path().join("sampling");
    let compiled = directory.path().join("no-extension");
    fs::write(&input, "a b c\na b d\n").unwrap();
    assert!(
        cli()
            .args(["train", "--workers", "2", "-o"])
            .arg(&base)
            .arg(&input)
            .status()
            .unwrap()
            .success()
    );
    let bytes = fs::read(&base).unwrap();
    assert!(
        !cli()
            .arg("compile")
            .arg(&base)
            .arg("-o")
            .arg(&base)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert_eq!(fs::read(&base).unwrap(), bytes);
    assert!(
        cli()
            .arg("compile")
            .arg(&base)
            .args(["--precision", "q16", "--index", "sorted", "-o"])
            .arg(&compiled)
            .status()
            .unwrap()
            .success()
    );
    let other = directory.path().join("moved");
    fs::rename(&base, &other).unwrap();
    let result = cli()
        .arg("score")
        .arg(&compiled)
        .arg(&input)
        .args(["--workers", "2"])
        .output()
        .unwrap();
    assert!(result.status.success());
    assert!(
        String::from_utf8(result.stdout)
            .unwrap()
            .contains("tokens=8 oov=0")
    );
    assert!(
        !cli()
            .arg("generate")
            .arg(&compiled)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        cli()
            .arg("generate")
            .arg(&other)
            .output()
            .unwrap()
            .status
            .success()
    );
}

#[test]
fn global_layout_uses_signature_and_rejects_sampling() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("text");
    let sampling = temp.path().join("base");
    let global = temp.path().join("no-extension");
    fs::write(&input, "a b c\na b d\n").unwrap();
    assert!(
        cli()
            .args(["train", "-o"])
            .arg(&sampling)
            .arg(&input)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        cli()
            .arg("compile")
            .arg(&sampling)
            .args(["--index", "global", "--precision", "q16", "-o"])
            .arg(&global)
            .output()
            .unwrap()
            .status
            .success()
    );
    let score = cli()
        .arg("score")
        .arg(&global)
        .arg(&input)
        .args(["--workers", "2"])
        .output()
        .unwrap();
    assert!(score.status.success());
    assert!(
        String::from_utf8(score.stdout)
            .unwrap()
            .contains("tokens=8 oov=0")
    );
    assert!(
        !cli()
            .arg("generate")
            .arg(&global)
            .output()
            .unwrap()
            .status
            .success()
    );
}
