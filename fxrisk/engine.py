"""Python access to the C++ engine (ctypes, no extra dependency)."""

import ctypes as ct
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_FILE = Path(__file__).parent / {"win32": "fxcore.dll", "darwin": "libfxcore.dylib"}.get(sys.platform, "libfxcore.so")
if not _FILE.exists():
    raise ImportError("The C++ engine is not compiled. Run: python build.py")
_lib = ct.CDLL(str(_FILE))

_D = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_I = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_BOOK = [ct.c_int, _D, ct.c_int, _I, _I, _D, _D, _D, _D]
_lib.fx_option_price.argtypes = [ct.c_int] + [ct.c_double] * 6
_lib.fx_option_price.restype = ct.c_double
_lib.fx_revalue.argtypes = [*_BOOK, _D, ct.c_longlong, ct.c_double, _D]
_lib.fx_revalue.restype = None
_lib.fx_simulate.argtypes = [*_BOOK, _D, ct.c_double, ct.c_longlong, ct.c_ulonglong, ct.c_double, ct.c_int, _D]
_lib.fx_simulate.restype = None
_lib.fx_tail_risk.argtypes = [_D, ct.c_longlong, ct.c_double, ct.c_double, ct.POINTER(ct.c_double),
                              ct.POINTER(ct.c_double)]
_lib.fx_tail_risk.restype = None

DAY = 1 / 252


@dataclass
class Option:
    asset: int
    call: bool
    notional: float  # EUR, negative when the option is sold
    moneyness: float  # strike / spot
    t: float  # years
    vol: float = 0.1


@dataclass
class Book:
    linear: list[float]
    options: list[Option] = field(default_factory=list)

    def args(self):
        o = self.options
        if any(not 0 <= x.asset < len(self.linear) for x in o):
            raise ValueError("an option refers to an unknown currency")
        if any(x.moneyness <= 0 or x.t <= 0 or x.vol < 0 for x in o):
            raise ValueError("moneyness and maturity must be positive, volatility cannot be negative")
        f = lambda v: np.array(v, dtype=np.float64)  # noqa: E731
        i = lambda v: np.array(v, dtype=np.int32)  # noqa: E731
        return (len(self.linear), f(self.linear), len(o), i([x.asset for x in o]), i([x.call for x in o]),
                f([x.notional for x in o]), f([x.moneyness for x in o]), f([x.t for x in o]), f([x.vol for x in o]))


def option_price(call, spot, strike, t, vol, rd=0.0, rf=0.0) -> float:
    return _lib.fx_option_price(int(call), spot, strike, t, vol, rd, rf)


def revalue(book: Book, returns, dt: float = DAY) -> np.ndarray:
    r = np.ascontiguousarray(np.atleast_2d(returns), dtype=np.float64)
    if r.shape[1] != len(book.linear):
        raise ValueError("one column of returns per currency is expected")
    out = np.empty(len(r))
    _lib.fx_revalue(*book.args(), r, len(r), dt, out)
    return out


def simulate(book: Book, cov, n: int, seed: int = 0, df: float = 0.0, dt: float = DAY,
             threads: int | None = None) -> np.ndarray:
    """P&L of n random days. df = 0: normal returns, df > 2: Student-t with the same covariance."""
    cov = np.asarray(cov, dtype=np.float64)
    if cov.shape != (len(book.linear),) * 2:
        raise ValueError("the covariance must have one row and one column per currency")
    if df and df <= 2:
        raise ValueError("df must be above 2, otherwise the variance is infinite")
    out = np.empty(n)
    chol = np.ascontiguousarray(np.linalg.cholesky(cov))
    _lib.fx_simulate(*book.args(), chol, df, n, seed, dt, threads or os.cpu_count() or 1, out)
    return out


def tail_risk(pnl, var_level: float = 0.99, es_level: float = 0.975) -> tuple[float, float]:
    """Value at risk and expected shortfall, as positive losses."""
    p = np.array(pnl, dtype=np.float64)  # copy: the engine reorders it
    if not len(p):
        raise ValueError("no scenario")
    var, es = ct.c_double(), ct.c_double()
    _lib.fx_tail_risk(p, len(p), var_level, es_level, ct.byref(var), ct.byref(es))
    return var.value, es.value
