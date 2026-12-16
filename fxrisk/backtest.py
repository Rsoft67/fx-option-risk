"""Every day since 2003: estimate the risk of tomorrow, then compare with what happened."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, engine, models, stats
from .engine import Book, Option

REPORTS = Path(__file__).resolve().parent.parent / "reports"
START = "2003-01-01"
PATHS = 20_000
MODELS = {"historical": "Historical simulation, 500 days",
          "normal": "Monte Carlo, normal, EWMA covariance",
          "student": "Monte Carlo, Student-t, EWMA covariance",
          "filtered": "Filtered historical simulation, 500 days"}


def make_book(vol: np.ndarray) -> Book:
    """An exporter-like book in EUR, set up again every day with the same proportions.

    It holds foreign currencies, is protected on USD by a bought put, and sells options on CHF and GBP.
    Sold options lose faster and faster when the rate moves: a book that a simple formula misjudges.
    """
    usd, chf, gbp = 0, 1, 2
    return Book(
        linear=[4e6, -1e6, 2e6, 1e6, 1e6, 1e6],
        options=[Option(usd, False, 4e6, 0.98, 0.25, vol[usd]),
                 Option(chf, True, -3e6, 1.02, 0.25, vol[chf]),
                 Option(gbp, False, -2e6, 0.98, 0.25, vol[gbp])],
    )


def run(r: pd.DataFrame, start: str = START, paths: int = PATHS) -> tuple[pd.DataFrame, dict]:
    x = r.to_numpy()
    covs = models.ewma_covariances(x)
    first = max(int(r.index.searchsorted(start)), models.WINDOW + 60)
    rows, dfs, year = [], {}, None
    for t in range(first, len(x)):
        if r.index[t].year != year:  # once a year, on all earlier days
            year = r.index[t].year
            dfs[year] = models.fit_df(x[60:t], covs[60:t])
        cov = covs[t]
        book = make_book(np.sqrt(np.diag(cov) * 252))
        scenarios = {
            "historical": engine.revalue(book, x[t - models.WINDOW:t]),
            "normal": engine.simulate(book, cov, paths, seed=t),
            "student": engine.simulate(book, cov, paths, seed=t, df=dfs[year]),
            "filtered": engine.revalue(book, models.rescaled_history(x, covs, t)),
        }
        row = {"date": r.index[t], "pnl": engine.revalue(book, x[t])[0]}
        for name, pnl in scenarios.items():
            row[f"var_{name}"], row[f"es_{name}"] = engine.tail_risk(pnl)
            row[f"var975_{name}"], _ = engine.tail_risk(pnl, 0.975)
        rows.append(row)
    return pd.DataFrame(rows).set_index("date"), dfs


def summary(b: pd.DataFrame) -> dict:
    out = {}
    for name in MODELS:
        hits = -b["pnl"] > b[f"var_{name}"]
        deep = -b["pnl"] > b[f"var975_{name}"]
        years = hits.groupby(b.index.year).agg(["sum", "size"])
        years = years[years["size"] >= 250]
        zones = [stats.traffic_light(int(s), int(n)) for s, n in years.itertuples(index=False)]
        out[name] = {
            "exceptions": int(hits.sum()), "expected": round(0.01 * len(b), 1),
            "rate_pct": round(100 * float(hits.mean()), 2),
            "kupiec_p": round(stats.kupiec(hits, 0.01), 4),
            "independence_p": round(stats.christoffersen(hits), 4),
            "average_var": round(float(b[f"var_{name}"].mean())),
            # 1 = losses beyond the 97.5% VaR are as large as the expected shortfall announced
            "es_ratio": round(float(-b["pnl"][deep].sum() / b[f"es_{name}"][deep].sum()), 3),
            "full_years_by_zone": {z: zones.count(z) for z in ("green", "yellow", "red")},
        }
    return out


def main() -> None:
    r = data.returns(data.rates())
    t0 = time.perf_counter()
    b, dfs = run(r)
    result = {
        "first_day": str(b.index[0].date()), "last_day": str(b.index[-1].date()), "days": len(b),
        "paths_per_model_and_day": PATHS, "seconds": round(time.perf_counter() - t0, 1),
        "models": summary(b),
        "degrees_of_freedom": {str(k): round(v, 1) for k, v in dfs.items()},
        "average_es_by_year": {str(y): {m: round(float(v)) for m, v in zip(MODELS, row, strict=True)} for y, row in
                               zip(sorted(set(b.index.year)),
                                   b[[f"es_{m}" for m in MODELS]].groupby(b.index.year).mean().to_numpy(),
                                   strict=True)},
        "worst_days": [{"date": str(d.date()), "loss": round(-row["pnl"]),
                        **{f"var_{m}": round(row[f"var_{m}"]) for m in MODELS}}
                       for d, row in b.nsmallest(5, "pnl").iterrows()],
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "backtest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    b.round(2).to_csv(data.FILE.parent / "backtest_days.csv")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
