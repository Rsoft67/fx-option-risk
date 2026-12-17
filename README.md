# FX option risk

[![tests](https://github.com/Rsoft67/fx-option-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/Rsoft67/fx-option-risk/actions/workflows/ci.yml)

How much can a currency book with options lose in one day? A C++17 engine simulates and reprices the book, Python
calls it, and four risk models are compared with what really happened on 6,136 days, from 2 January 2003 to
16 December 2026 (official rates of the European Central Bank).

![The 2008 crisis seen by two models](docs/crisis_2008.png)

**In short**

- **Problem**: a bank must announce how much it can lose in a day. Which method tells the truth?
- **Result**: none of the four is safe. The method with almost the right number of bad days (64 against 61 expected)
  failed again and again in autumn 2008.
- **Skills shown**: market risk (value at risk, expected shortfall, backtesting), option pricing, Monte Carlo, C++17
  called from Python, 20 tests on Linux and Windows.
- **Weak point**: the book is invented, and the best model has a serious defect, explained below.

## Results

Each model announces a limit (99% value at risk) that losses should exceed on 1% of days, so about 61 times.

| Model | Days beyond the limit | Right frequency? (Kupiec p-value) | Losses not grouped? (Christoffersen p-value) | Full years in the Basel green / yellow / red zone |
|---|---|---|---|---|
| Historical simulation, 500 days | 64 (1.04%) | yes (0.74) | **no** (0.03) | 18 / 4 / 1 |
| Monte Carlo, normal, recent volatility | 111 (1.81%) | **no** (<0.0001) | yes (1.00) | 11 / 12 / 0 |
| Monte Carlo, Student-t, recent volatility | 83 (1.35%) | **no** (0.008) | yes (0.45) | 18 / 5 / 0 |
| Filtered historical simulation, 500 days | 51 (0.83%) | yes (0.17) | yes, barely (0.08) | 22 / 1 / 0 |

What I take from it:

- **The right number of bad days is not enough.** Historical simulation has almost exactly the expected count, but its
  bad days come in groups: in autumn 2008 it was exceeded again and again before it moved.
- **The normal distribution misses large moves**: 81% more bad days than announced. Student-t improves this but stays
  below the target.
- **The filtered model passes both tests and still has a serious defect.** Until 15 January 2015 the Swiss central bank
  held the franc against the euro. On the day before, the franc's estimated volatility was 0.07% a day. It then gained
  15.6% (log-return), 232 times that volatility. Once this day is in its history, the model multiplies it by the new,
  higher volatility and announces an average expected shortfall of 44 million EUR for 2015, on a book holding about
  10 million. Passing the usual tests does not make a model usable.
- **No model saw that day coming.** The loss was 544,000 EUR, against limits between 62,000 and 69,000 EUR. This needs
  stress scenarios, not a better formula.

Full figures: [`reports/backtest.json`](reports/backtest.json).

## The book

Rebuilt every day with the same proportions: long USD, GBP, JPY, SEK, CAD and short CHF, a bought USD put, a sold CHF
call and a sold GBP put, all with three months to run. Sold options lose faster and faster as the rate moves, so the
book has to be repriced in each scenario: a linear formula would be wrong.

## How it works

```
ECB rates ─► log-returns ─► covariance (EWMA 0.94) ─► C++: correlated draws, normal or Student-t
                    │                                              │
                    └─► 500 past days, raw or rescaled ───────────►├─► C++: book repriced in each scenario
                                                                   ▼
                                           value at risk 99%, expected shortfall 97.5%
                                                                   ▼
                                           compared with the next day, then statistical tests
```

| Part | Content |
|---|---|
| `cpp/engine.cpp` | random numbers, Garman-Kohlhagen prices, correlated simulation on several threads, tail risk |
| `cpp/capi.cpp` | plain C interface |
| `fxrisk/engine.py` | ctypes bridge, checks the inputs before they reach C++ |
| `fxrisk/models.py` | covariance, Student-t fit by maximum likelihood, rescaled history |
| `fxrisk/backtest.py`, `stats.py` | daily loop, Kupiec, Christoffersen, Basel zones |

**Same result with any number of threads.** Each block of 1,024 scenarios has its own random stream, so the split
between threads changes nothing. A test compares 1, 2 and 7 threads bit by bit.

**No look-ahead.** The risk of a day uses returns up to the day before; the Student-t is fitted again each January on
earlier days only. A test changes the future and verifies that the announced risk does not move. The 0.94 and the
500 days are the usual values and were not adjusted.

**Checked against independent results.** Textbook option prices, put-call parity, closed formulas for the normal case,
and a separate numpy version. 20 tests on Linux and Windows; the C++ also runs under the address, undefined-behaviour
and thread sanitizers.

## Speed

One million scenarios of this book, on a 2-core GitHub machine: numpy 271 ms, C++ 297 ms on one thread and 222 ms on
two. **On one thread, C++ is not faster than well vectorised numpy here**: numpy processes several numbers at once,
while this loop handles scenarios one by one. The gain comes from threads and from memory, since the engine keeps only
the final profit and loss. The whole backtest, about 250 million simulated scenarios plus the historical ones, takes
64 seconds on that machine.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python build.py                  # needs g++ or clang++; without one: pip install -e ".[compiler]"
pytest
python -m fxrisk.backtest        # downloads 2.5 MB from the ECB the first time
python -m fxrisk.benchmark
```

On Windows, Smart App Control can refuse to load a library compiled on the same computer, because it is not signed.
In that case, use Linux or the `results` workflow of this repository.

## Limits

- No market prices of options are used. Their volatility is the recent volatility of the rate, kept constant over the
  day, and interest rates are taken as zero in the book. Real option books also lose money when volatility itself moves.
- One fixed book. Another mix of positions could rank the models differently.
- The ECB publishes one rate per day: moves within the day are not seen.

Data: [European Central Bank](https://data.ecb.europa.eu), euro foreign exchange reference rates, downloaded by the code.

Personal project, written with the help of an AI coding assistant.
