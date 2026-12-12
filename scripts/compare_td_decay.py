"""Compare constant TD(0) with episode-block exponential decay."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile


def run(engine, *args):
    result = subprocess.run([engine, *args], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{result.args}: {result.returncode}\n{result.stdout}{result.stderr}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=lambda path: str(Path(path).resolve()))
    args = parser.parse_args()
    episodes_per_block, blocks = 10000, 10
    network = "4x5patt=5000"
    print("train_seed,method,mean,max,reach_8192_pct", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "model.w"
        for trial in range(5):
            for method, final_ratio in (("constant", 1), ("exponential", 0.1)):
                for block in range(blocks):
                    alpha = 0.1 * final_ratio ** (block / (blocks - 1))
                    load = ["-i", str(checkpoint)] if block else []
                    output = run(args.engine, "-n", network if not block else "4x5patt",
                                 "-t", f"1x{episodes_per_block}", "-p", "1", "-a", str(alpha),
                                 "-s", f"train{trial}-block{block}", *load, "-o", str(checkpoint))
                    if not checkpoint.is_file() or checkpoint.stat().st_size < 16 * 1024**2:
                        raise RuntimeError(output)
                output = run(args.engine, "-n", "4x5patt", "-i", str(checkpoint),
                             "-e", "1x1000", "-d", "1p", "-p", "1", "-s", "held-out-20261212",
                             "--info", "full")
                print(f"{trial},{method},{parse(output)}", flush=True)
                checkpoint.unlink()


def parse(output):
    match = re.search(r"^total:\s+avg=(\d+) max=(\d+)", output, re.MULTILINE)
    tiles = re.findall(r"^\s*(\d+)\s+(\d+)\s+\d+\s+\d+\s+[\d.]+%\s+[\d.]+%$", output, re.MULTILINE)
    if not match or sum(int(count) for _, count in tiles) != 1000:
        raise RuntimeError(output)
    reached = sum(int(count) for tile, count in tiles if int(tile) >= 8192)
    return f"{match[1]},{match[2]},{reached / 10:.1f}"


if __name__ == "__main__":
    main()
