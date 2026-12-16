"""Time of one risk figure: C++ engine against the same calculation in vectorised numpy."""

import json
import os
import platform
import time

import numpy as np
from scipy.special import ndtr

from . import engine
from .backtest import REPORTS, make_book


def numpy_price(call, s, k, t, vol):
    sd = vol * np.sqrt(t)
    d1 = np.log(s / k) / sd + sd / 2
    sign = 1 if call else -1
    return sign * (s * ndtr(sign * d1) - k * ndtr(sign * (d1 - sd)))


def numpy_simulate(book, cov, n, seed=0, df=0.0, dt=engine.DAY):
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((n, len(cov))) @ np.linalg.cholesky(cov).T
    if df:
        r *= np.sqrt((df - 2) / rng.chisquare(df, n))[:, None]
    pnl = np.expm1(r) @ np.array(book.linear)
    for o in book.options:
        pnl += o.notional * (numpy_price(o.call, np.exp(r[:, o.asset]), o.moneyness, o.t - dt, o.vol)
                             - numpy_price(o.call, 1.0, o.moneyness, o.t, o.vol))
    return pnl


def best_time(f, repeat=7):
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times)


def main(n: int = 1_000_000) -> None:
    vol = np.full(6, 0.006)
    cov = np.outer(vol, vol) * (0.4 + 0.6 * np.eye(6))
    book = make_book(vol * np.sqrt(252))
    cores = os.cpu_count() or 1
    ms = {"numpy": best_time(lambda: numpy_simulate(book, cov, n, df=5)),
          "cpp_1_thread": best_time(lambda: engine.simulate(book, cov, n, df=5, threads=1)),
          f"cpp_{cores}_threads": best_time(lambda: engine.simulate(book, cov, n, df=5, threads=cores))}
    out = {"scenarios": n, "processor": platform.processor(), "logical_cores": cores,
           "milliseconds": {k: round(1000 * v, 1) for k, v in ms.items()}}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
