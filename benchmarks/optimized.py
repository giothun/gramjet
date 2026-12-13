"""Measure training, compilation and in-process scoring independently on Unix."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import median
import tempfile

from compare import measure, parse_score


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def benchmark(args, directory):
    executable = Path("target/release/ngram")
    probe = Path("target/release/examples/score_bench")
    train, test = directory / "train", directory / "test"
    source = args.corpus.read_text(encoding="utf-8")
    lines = [" ".join(line.lower().split()) + "\n" for line in source.splitlines() if line.strip()]
    split = 9 * len(lines) // 10
    train.write_text("".join(lines[:split]), encoding="utf-8")
    test.write_text("".join(lines[split:]) * args.repeat, encoding="utf-8")
    del source, lines

    result = dict(
        platform=platform.platform(),
        corpus_sha256=digest(args.corpus),
        repeat=args.repeat,
        order=5,
        training={},
        scoring={},
    )
    model = directory / "base.ngm"
    training = {1: [], args.workers: []}
    expected = None
    for run in range(args.runs + 1):
        for workers in sorted(training, reverse=bool(run % 2)):
            command = [executable, "train", "--workers", str(workers), "-o", model, train]
            elapsed, rss, _ = measure(command)
            checksum = digest(model)
            if expected is not None and expected != checksum:
                raise ValueError("the training snapshots differ")
            expected = checksum
            if run:
                training[workers].append((elapsed, rss))
    result["snapshot_sha256"] = expected
    for workers, trials in training.items():
        seconds, peak = map(median, zip(*trials))
        result["training"][workers] = dict(seconds=seconds, peak_bytes=peak, runs=len(trials))

    for name in ("base", "sorted-f32", "probing-f32", "probing-q16"):
        path = model
        entry = {}
        if name != "base":
            index, precision = name.split("-")
            path = directory / "compiled.ngs"
            command = [
                executable, "compile", model, "-o", path, "--index", index,
                "--precision", precision,
            ]
            elapsed, peak, _ = measure(command)
            entry.update(compile_s=elapsed, compile_peak_bytes=peak)
        entry["bytes"] = path.stat().st_size
        trials = [measure([executable, "score", path, test]) for _ in range(args.runs + 1)]
        entry["cli_s"] = median(trial[0] for trial in trials[1:])
        entry["cli_peak_bytes"] = median(trial[1] for trial in trials[1:])
        count, oov, perplexity = parse_score(trials[-1][2])
        _, _, report = measure([probe, path, test])
        entry.update(json.loads(report))
        if (count, oov) != (entry["tokens"], entry["oov"]) or not math.isclose(
            perplexity, entry["perplexity"], rel_tol=1e-7
        ):
            raise ValueError("CLI and in-process scores disagree")
        if name != "base":
            reference = result["scoring"]["base"]
            if (count, oov) != (reference["tokens"], reference["oov"]):
                raise ValueError("token count or OOV mismatch")
            bound = 5 / 2048 if precision == "q16" else 1e-5
            if abs(math.log(perplexity / reference["perplexity"])) > bound:
                raise ValueError("log probability mismatch")
        result["scoring"][name] = entry
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=2)
    options = parser.parse_args()
    if min(options.repeat, options.runs) < 1 or not 2 <= options.workers <= 64:
        parser.error("expected positive runs and repeats and 2..64 workers")
    with tempfile.TemporaryDirectory() as work:
        print(json.dumps(benchmark(options, Path(work)), indent=2))
