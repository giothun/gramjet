"""Compare pre-tokenized, single-stream scoring. All input models must be immutable."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import select
import shutil
import subprocess
import sys
import tempfile


def perf_stat(command):
    """Count only the seven hot passes. Requires Linux perf with --control support."""
    if sys.platform != "linux" or not shutil.which("perf"):
        raise RuntimeError("Linux perf is required for --perf")
    events = "instructions,cycles,cache-misses,branch-misses,stalled-cycles-frontend,stalled-cycles-backend"
    with tempfile.TemporaryDirectory() as work:
        result = Path(work) / "perf.csv"
        read_control, write_control = os.pipe()
        read_ack, write_ack = os.pipe()
        perf = [
            "perf", "stat", "--no-big-num", "-x", ";", "-o", result, "-e", events,
            "--delay=-1", "--control", f"fd:{read_control},{write_ack}", "--", *command,
        ]
        with os.fdopen(write_control, "w") as control, os.fdopen(read_ack) as ack:
            with subprocess.Popen(
                perf, pass_fds=(read_control, write_ack), text=True, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, env=dict(os.environ, NGRAM_PERF_GATE="1", LC_ALL="C"),
            ) as child:
                os.close(read_control)
                os.close(write_ack)
                try:
                    for stage, action in [("ready", "enable"), ("done", "disable")]:
                        if child.stdout.readline().strip() != stage:
                            raise RuntimeError("benchmark failed to reach " + stage)
                        print(action, file=control, flush=True)
                        if not select.select([ack], [], [], 10)[0]:
                            raise RuntimeError("perf control timed out")
                        if ack.readline().strip("\0\r\n") != "ack":
                            raise RuntimeError("perf did not acknowledge " + action)
                        print("continue", file=child.stdin, flush=True)
                    child.communicate(timeout=30)
                    if child.returncode:
                        raise RuntimeError("perf failed")
                finally:
                    if child.poll() is None:
                        child.kill()
        return result.read_text().splitlines()


def run(args):
    with args.test.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    commands = {
        "automaton": [args.binary, args.automaton, args.test],
        "global": [args.binary, args.model, args.test],
        "global_no_prefetch": [args.binary, args.model, args.test, "--no-prefetch"],
    }
    if args.quantized:
        commands["global_q16"] = [args.binary, args.quantized, args.test]
    if args.kenlm:
        commands["kenlm_probing"] = [args.kenlm_binary, args.kenlm, args.test]
    samples = {key: [] for key in commands}
    for iteration in range(args.runs):
        keys = list(commands)
        for key in keys[iteration % len(keys):] + keys[:iteration % len(keys)]:
            samples[key].append(json.loads(subprocess.check_output(commands[key])))
    reference = samples["automaton"][0]
    results = {}
    for key, rows in samples.items():
        tolerance = 0.005 if key == "global_q16" else 0.00001
        for row in rows:
            if row["tokens"] != reference["tokens"] or not math.isclose(
                row["perplexity"], reference["perplexity"], rel_tol=tolerance
            ):
                raise ValueError(f"{key} scored a different input or distribution")
        representative = sorted(rows, key=lambda row: row["ns_per_token"])[len(rows) // 2]
        results[key] = dict(
            representative,
            bytes=commands[key][1].stat().st_size,
            trials_ns=[row["ns_per_token"] for row in rows],
        )
        if args.perf and key != "kenlm_probing":
            results[key]["perf_stat"] = perf_stat(commands[key])
    return dict(platform=platform.platform(), test_sha256=digest, passes=7, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("automaton", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--quantized", type=Path)
    parser.add_argument("--kenlm", type=Path, help="KenLM Probing snapshot")
    parser.add_argument("--kenlm-binary", type=Path, default=Path("target/kenlm_latency"))
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/latency"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--perf", action="store_true", help="extra gated Linux perf stat run")
    options = parser.parse_args()
    if options.runs < 1 or options.runs % 2 == 0:
        parser.error("runs must be positive and odd")
    print(json.dumps(run(options), indent=2))
