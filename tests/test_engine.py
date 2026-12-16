import numpy as np
import pytest
from scipy.stats import norm

from fxrisk import engine
from fxrisk.benchmark import numpy_simulate
from fxrisk.engine import Book, Option

COV = np.outer([0.006, 0.004], [0.006, 0.004]) * np.array([[1, 0.5], [0.5, 1]])
BOOK = Book([1e6, -5e5], [Option(0, False, 1e6, 0.98, 0.25, 0.1), Option(1, True, -2e6, 1.02, 0.1, 0.07)])


def test_textbook_option_price():
    # S=42, K=40, r=10%, vol=20%, 6 months: 4.76 and 0.81 in Hull's textbook.
    assert engine.option_price(True, 42, 40, 0.5, 0.2, rd=0.1) == pytest.approx(4.76, abs=0.005)
    assert engine.option_price(False, 42, 40, 0.5, 0.2, rd=0.1) == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("strike", [0.8, 1.0, 1.3])
def test_put_call_parity_with_two_rates(strike):
    s, t, vol, rd, rf = 1.1, 0.75, 0.12, 0.03, 0.01
    gap = engine.option_price(True, s, strike, t, vol, rd, rf) - engine.option_price(False, s, strike, t, vol, rd, rf)
    assert gap == pytest.approx(s * np.exp(-rf * t) - strike * np.exp(-rd * t), abs=1e-12)


def test_expired_option_is_worth_its_payoff():
    assert engine.option_price(True, 1.2, 1.0, 0.0, 0.1) == pytest.approx(0.2)
    assert engine.option_price(False, 1.2, 1.0, 0.0, 0.1) == 0.0


def test_result_does_not_depend_on_threads():
    runs = [engine.simulate(BOOK, COV, 10_001, seed=3, df=5, threads=k) for k in (1, 2, 7)]
    assert np.array_equal(runs[0], runs[1]) and np.array_equal(runs[0], runs[2])
    assert not np.array_equal(runs[0], engine.simulate(BOOK, COV, 10_001, seed=4, df=5))


@pytest.mark.parametrize("df", [0, 5])
def test_simulated_returns_have_the_requested_covariance(df):
    # Very small positions behave like returns: expm1(r) is close to r.
    n = 2_000_000
    a, b, both = (engine.simulate(Book(w), COV, n, seed=1, df=df) for w in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0]))
    assert a.var() == pytest.approx(COV[0, 0], rel=0.01)
    assert b.var() == pytest.approx(COV[1, 1], rel=0.01)
    assert (both.var() - a.var() - b.var()) / 2 == pytest.approx(COV[0, 1], rel=0.02)


def test_normal_var_matches_the_formula():
    pnl = engine.simulate(Book([1e6, 0.0]), COV, 2_000_000, seed=2)
    var, es = engine.tail_risk(pnl, 0.99, 0.975)
    sd = 0.006
    assert var == pytest.approx(-1e6 * np.expm1(sd * norm.ppf(0.01)), rel=0.01)
    assert es == pytest.approx(-1e6 * (np.exp(sd**2 / 2) * norm.cdf(norm.ppf(0.025) - sd) / 0.025 - 1), rel=0.01)


@pytest.mark.parametrize("df", [0.0, 5.0])
def test_agrees_with_an_independent_numpy_version(df):
    ours = engine.tail_risk(engine.simulate(BOOK, COV, 1_000_000, df=df))
    other = engine.tail_risk(numpy_simulate(BOOK, COV, 1_000_000, df=df))
    assert ours == pytest.approx(other, rel=0.015)


def test_revalue_matches_prices_one_by_one():
    r = np.array([0.01, -0.02])
    expected = 1e6 * np.expm1(0.01) - 5e5 * np.expm1(-0.02)
    for o in BOOK.options:
        now = engine.option_price(o.call, 1, o.moneyness, o.t, o.vol)
        later = engine.option_price(o.call, np.exp(r[o.asset]), o.moneyness, o.t - engine.DAY, o.vol)
        expected += o.notional * (later - now)
    assert engine.revalue(BOOK, r)[0] == pytest.approx(expected, abs=1e-6)


def test_tail_risk_on_known_numbers():
    pnl = -np.arange(1.0, 101.0)  # losses of 1 to 100
    np.random.default_rng(0).shuffle(pnl)
    copy = pnl.copy()
    assert engine.tail_risk(pnl, 0.95, 0.90) == (96.0, 95.5)
    assert np.array_equal(pnl, copy)


def test_bad_inputs_are_refused_before_reaching_cpp():
    with pytest.raises(ValueError):
        engine.simulate(Book([1.0, 1.0]), np.eye(3), 10)
    with pytest.raises(ValueError):
        engine.revalue(Book([1.0], [Option(4, True, 1, 1, 1)]), [[0.0]])
    with pytest.raises(ValueError):
        engine.simulate(Book([1.0]), np.eye(1), 10, df=1.5)
