"""거래량 모멘텀: 거래량 급증 + 단기 모멘텀(+) 동시 발생 시 진입, 모멘텀 꺾이면 청산."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import ema, volume_ratio
from .base import Strategy


class VolumeMomentum(Strategy):
    name = "volume_momentum"

    def __init__(self, vol_period: int = 20, vol_mult: float = 2.0,
                 mom_period: int = 5, trend_period: int = 20):
        super().__init__(vol_period=vol_period, vol_mult=vol_mult,
                         mom_period=mom_period, trend_period=trend_period)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        vr = volume_ratio(df["volume"], self.vol_period)
        mom = df["close"].pct_change(self.mom_period)
        trend = ema(df["close"], self.trend_period)

        entry = (vr >= self.vol_mult) & (mom > 0) & (df["close"] > trend)
        exit_ = mom < 0

        out = np.zeros(len(df), dtype=int)
        pos = 0
        en, ex = entry.fillna(False).values, exit_.fillna(False).values
        for i in range(len(df)):
            if pos == 0 and en[i]:
                pos = 1
            elif pos == 1 and ex[i]:
                pos = 0
            out[i] = pos
        return pd.Series(out, index=df.index)
