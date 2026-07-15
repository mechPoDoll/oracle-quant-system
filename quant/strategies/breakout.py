"""돌파 매매: 직전 N봉 최고가 돌파 시 진입, M봉 최저가 이탈 시 청산(터틀 스타일)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import rolling_high
from .base import Strategy


class Breakout(Strategy):
    name = "breakout"

    def __init__(self, entry: int = 20, exit: int = 10):
        super().__init__(entry=entry, exit=exit)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        hh = rolling_high(df["high"], self.entry)
        ll = df["low"].shift(1).rolling(self.exit, min_periods=self.exit).min()

        out = np.zeros(len(df), dtype=int)
        pos = 0
        close = df["close"].values
        hh_v, ll_v = hh.values, ll.values
        for i in range(len(df)):
            if pos == 0 and hh_v[i] == hh_v[i] and close[i] > hh_v[i]:
                pos = 1
            elif pos == 1 and ll_v[i] == ll_v[i] and close[i] < ll_v[i]:
                pos = 0
            out[i] = pos
        return pd.Series(out, index=df.index)
