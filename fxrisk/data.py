"""Daily reference exchange rates of the European Central Bank, since 1999."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CURRENCIES = ["USD", "CHF", "GBP", "JPY", "SEK", "CAD"]
FILE = Path(__file__).resolve().parent.parent / "data" / "ecb.csv"
URL = f"https://data-api.ecb.europa.eu/service/data/EXR/D.{'+'.join(CURRENCIES)}.EUR.SP00.A"


def rates(refresh: bool = False) -> pd.DataFrame:
    if refresh or not FILE.exists():
        r = requests.get(URL, params={"format": "csvdata", "detail": "dataonly"}, timeout=120)
        r.raise_for_status()
        FILE.parent.mkdir(exist_ok=True)
        FILE.write_text(r.text, encoding="utf-8")
    return parse(FILE.read_text(encoding="utf-8"))


def parse(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    t = df.pivot(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE")[CURRENCIES]
    t.index = pd.to_datetime(t.index)
    t = t.dropna()  # days without a fixing
    if (t <= 0).any().any():
        raise ValueError("an exchange rate is zero or negative")
    return t


def returns(table: pd.DataFrame) -> pd.DataFrame:
    """Log-return of one foreign unit in EUR. The ECB quotes foreign units per EUR, hence the sign."""
    return -np.log(table).diff().dropna()
