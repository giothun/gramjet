"""Feed 2 GiB of repetitive, line-delimited data without storing the corpus."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def main():
    line = b"".join((str(i).zfill(31) + " ").encode() for i in range(31)) + b"z" * 31 + b"\n"
    block = line * 1024
    repetitions = 2048
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / "stream.ngm"
        start = time.perf_counter()
        command = ["target/release/ngram", "train", "-o", target]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            for _ in range(repetitions):
                child.stdin.write(block)
            child.stdin.close()
            summary = child.stdout.read().decode().strip()
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.perf_counter() - start
        if child.returncode or "predictions=69206016 " not in summary:
            raise RuntimeError(f"training failed or data was lost: {summary}")
        rss = usage.ru_maxrss
        if sys.platform != "darwin":
            rss *= 1024
        print(json.dumps({
            "input_bytes": len(block) * repetitions,
            "train_s": elapsed,
            "train_peak_bytes": rss,
            "summary": summary,
        }, indent=2))


if __name__ == "__main__":
    main()
