"""전략 베이스 클래스.

전략은 OHLCV DataFrame을 받아 목표 포지션 신호 Series를 반환한다.
신호 규약(롱 온리):
    1  = 매수/보유
    0  = 청산/현금
신호는 '해당 봉 종가 확정 시점의 판단'이며, 백테스트 엔진이
룩어헤드 방지를 위해 '다음 봉 시가'에 체결한다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    name: str = "base"

    def __init__(self, **params):
        self.params = params
        for k, v in params.items():
            setattr(self, k, v)

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """1/0 목표 포지션 Series 반환 (index는 df와 동일)."""

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.__class__.__name__}({p})"
