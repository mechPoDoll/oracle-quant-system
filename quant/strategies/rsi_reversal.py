"""과매도 반등: RSI가 하단 밑에서 위로 올라오면 진입, 상단 도달 시 청산."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import rsi
from .base import Strategy


class RsiReversal(Strategy):
    name = "rsi_reversal"

    def __init__(self, period: int = 14, lower: float = 30.0, upper: float = 55.0):
        super().__init__(period=period, lower=lower, upper=upper)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        r = rsi(df["close"], self.period)
        cross_up = (r > self.lower) & (r.shift(1) <= self.lower)  # 과매도 탈출
        exit_up = r >= self.upper

        out = np.zeros(len(df), dtype=int)
        pos = 0
        cu, ex = cross_up.fillna(False).values, exit_up.fillna(False).values
        for i in range(len(df)):
            if pos == 0 and cu[i]:
                pos = 1
            elif pos == 1 and ex[i]:
                pos = 0
            out[i] = pos
        return pd.Series(out, index=df.index)
