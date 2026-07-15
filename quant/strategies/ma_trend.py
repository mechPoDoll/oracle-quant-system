"""이동평균 추세추종: 단기선이 장기선 위 + 종가가 장기선 위일 때 보유."""
from __future__ import annotations

import pandas as pd

from ..indicators import ema
from .base import Strategy


class MaTrend(Strategy):
    name = "ma_trend"

    def __init__(self, fast: int = 10, slow: int = 40):
        super().__init__(fast=fast, slow=slow)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        fast = ema(df["close"], self.fast)
        slow = ema(df["close"], self.slow)
        long = (fast > slow) & (df["close"] > slow)
        return long.astype(int).fillna(0)
