"""Reproducible Unix CLI benchmark. Requires Python 3.10+ and local executables."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time


def measure(command, source=None, output=None):
    """Use per-child peak RSS, not the high-water mark of all prior children."""
    with open(source or os.devnull, "rb") as stdin, tempfile.TemporaryFile() as logs:
        with (open(output, "wb") if output else tempfile.TemporaryFile()) as stdout:
            start = time.perf_counter()
            with subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=logs) as child:
                _, status, usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(status)
            elapsed = time.perf_counter() - start
            logs.seek(0)
            if child.returncode:
                raise RuntimeError(f"{command}: {logs.read().decode()}")
            text = ""
            if not output:
                stdout.seek(0)
                text = stdout.read().decode() + logs.read().decode()
    rss = usage.ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    return elapsed, rss, text


def parse_score(text):
    def extract(pattern):
        match = re.search(pattern, text)
        if not match:
            raise ValueError(text)
        return match.group(1)

    return (
        int(extract(r"(?:tokens=|Tokens:\s+)(\d+)")),
        int(extract(r"(?:oov=|\nOOVs:\s+)(\d+)")),
        float(extract(r"(?:perplexity=|Perplexity including OOVs:\s+)([0-9.eE+-]+)")),
    )


def compare(args, directory):
    raw = args.corpus.read_bytes()
    lines = [
        " ".join(line.lower().split()) + "\n"
        for line in raw.decode().splitlines()
        if line.strip()
    ]
    split = 9 * len(lines) // 10
    train, test = directory / "train", directory / "test"
    train.write_text("".join(lines[:split]))
    test.write_text("".join(lines[split:]) * args.repeat)
    result = dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        platform=platform.platform(),
        order=args.order,
        runs=args.runs,
        repeat=args.repeat,
        workers=args.workers,
        train_lines=split,
        held_out_lines=len(lines) - split,
        models={},
    )
    del raw, lines
    binary = args.ngram
    ours = directory / "model.ngm"
    build = [binary, "train", "-n", str(args.order), "-o", ours, train]
    configs = {"gramjet": (ours, [binary, "score", "--workers", str(args.workers), ours, test])}
    arpa = directory / "model.arpa"
    if args.kenlm:
        ken = args.kenlm
        estimate = [
            ken / "lmplz", "-o", str(args.order),
            "-S", "512M", "-T", directory, "--discount_fallback",
        ]
        variants = {
            "trie": ["trie"],
            "probing": ["probing"],
            "trie-q8": ["-q", "8", "-b", "8", "trie"],
        }
        for name in variants:
            path = directory / name
            configs[name] = (path, [ken / "query", "-v", "summary", path])
    timings = {name: [] for name in configs}
    scores = {}
    for run in range(args.runs + 1):
        training = {"gramjet": measure(build)[:2]}
        if args.kenlm:
            seconds, rss, _ = measure(estimate, train, arpa)
            for name, flags in variants.items():
                target = configs[name][0]
                target.unlink(missing_ok=True)
                extra, peak, _ = measure([ken / "build_binary", *flags, arpa, target])
                training[name] = seconds + extra, max(rss, peak)
        names = list(configs)
        if run % 2:
            names.reverse()
        for name in names:
            path, command = configs[name]
            elapsed, peak, text = measure(command, test if name != "gramjet" else None)
            scores[name] = parse_score(text)
            if run:
                timings[name].append((*training[name], elapsed, peak))
    tokens, oov, perplexity = scores["gramjet"]
    for name, (path, _) in configs.items():
        count, unknown, ppl = scores[name]
        if (count, unknown) != (tokens, oov):
            raise ValueError(f"{name} scored different tokens: {scores}")
        if name != "trie-q8" and not math.isclose(ppl, perplexity, rel_tol=0.0001):
            raise ValueError(f"perplexity mismatch: {scores}")
        seconds, train_rss, query_seconds, query_rss = map(statistics.median, zip(*timings[name]))
        result["models"][name] = dict(
            bytes=path.stat().st_size,
            train_s=seconds,
            train_peak_bytes=train_rss,
            score_s=query_seconds,
            score_peak_bytes=query_rss,
            tokens_per_s=round(count / query_seconds),
            tokens=count,
            oov=unknown,
            perplexity=ppl,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--ngram", type=Path, default=Path("target/release/ngram"))
    parser.add_argument("--kenlm", type=Path, help="directory with lmplz, query and build_binary")
    parser.add_argument("--workers", type=int, default=1, help="gramjet scoring workers")
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=50, help="repeat only the test split")
    parser.add_argument("--runs", type=int, default=5)
    options = parser.parse_args()
    if min(options.repeat, options.runs) < 1:
        parser.error("repeat and runs must be positive")
    with tempfile.TemporaryDirectory() as work:
        print(json.dumps(compare(options, Path(work)), indent=2))
