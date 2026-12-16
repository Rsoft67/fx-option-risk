import numpy as np
import pandas as pd
import pytest

from fxrisk import backtest, data, models, stats


def fake_returns(n=640, seed=0):
    r = np.random.default_rng(seed).normal(0, 0.005, (n, 6))
    return pd.DataFrame(r, index=pd.bdate_range("2020-01-01", periods=n), columns=data.CURRENCIES)


def test_rates_are_read_with_the_right_sign():
    rows = [f"x,{c},2026-01-0{d},{v}" for c in data.CURRENCIES for d, v in ((5, 1.0), (6, 1.1))]
    r = data.returns(data.parse("\n".join(["KEY,CURRENCY,TIME_PERIOD,OBS_VALUE", *rows])))
    assert (r.to_numpy() < 0).all()  # one euro buys more units: the foreign currency lost value


def test_risk_never_uses_the_day_it_is_compared_with():
    r = fake_returns()
    day = r.index[600]
    before, _ = backtest.run(r, start=str(r.index[590].date()), paths=2000)
    shocked = r.copy()
    shocked.loc[day:] = 0.1
    after, _ = backtest.run(shocked, start=str(r.index[590].date()), paths=2000)
    risk = [c for c in before if c != "pnl"]
    pd.testing.assert_frame_equal(before.loc[:day, risk], after.loc[:day, risk])
    assert before.loc[day, "pnl"] != after.loc[day, "pnl"]


def test_degrees_of_freedom_are_recovered():
    rng = np.random.default_rng(0)
    n, nu = 20_000, 5
    r = rng.standard_normal((n, 3)) * np.sqrt((nu - 2) / rng.chisquare(nu, n))[:, None]
    assert models.fit_df(r, np.broadcast_to(np.eye(3), (n, 3, 3))) == pytest.approx(nu, rel=0.08)


def test_kupiec():
    hits = np.zeros(1000, dtype=bool)
    hits[:10] = True
    assert stats.kupiec(hits, 0.01) == pytest.approx(1.0)
    hits[:25] = True
    assert stats.kupiec(hits, 0.01) < 0.001
    assert stats.kupiec(np.zeros(1000, dtype=bool), 0.01) < 0.001  # too careful is also wrong


def test_christoffersen_sees_grouped_losses():
    spread, grouped = np.zeros(2000, dtype=bool), np.zeros(2000, dtype=bool)
    spread[::100] = True
    grouped[500:520] = True
    assert stats.christoffersen(spread) > 0.3
    assert stats.christoffersen(grouped) < 1e-6


def test_basel_zones():
    assert [stats.traffic_light(k) for k in (4, 5, 9, 10)] == ["green", "yellow", "yellow", "red"]
