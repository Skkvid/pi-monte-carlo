import csv
import math
import time
from pathlib import Path

import numpy as np

DEFAULT_NS = (
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
)


def estimate_pi(n: int, chunk_size: int = 50_000_000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    inside = 0
    remaining = n
    start = time.perf_counter()
    while remaining > 0:
        size = min(chunk_size, remaining)
        x = rng.random(size)
        y = rng.random(size)
        inside += int(np.count_nonzero(x * x + y * y <= 1.0))
        remaining -= size
    elapsed = time.perf_counter() - start
    return 4.0 * inside / n, elapsed


def run(ns=DEFAULT_NS, out_path: Path | None = None) -> Path:
    if out_path is None:
        out_path = Path(__file__).parent / "results" / "pi_monte_carlo_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "pi_estimate", "accuracy", "execution_time", "time_per_point"])
        f.flush()
        for n in ns:
            pi_est, elapsed = estimate_pi(n)
            accuracy = abs(pi_est - math.pi)
            time_per_point = elapsed / n
            writer.writerow(
                [
                    n,
                    f"{pi_est:.10f}",
                    f"{accuracy:.6e}",
                    f"{elapsed:.9f}",
                    f"{time_per_point:.6e}",
                ]
            )
            f.flush()
            print(
                f"N={n:>15,}  pi={pi_est:.8f}  err={accuracy:.3e}  "
                f"t={elapsed:.3f}s  tpp={time_per_point:.3e}s",
                flush=True,
            )
    return out_path


if __name__ == "__main__":
    run()
