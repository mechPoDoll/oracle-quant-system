"""백테스트 성과 지표."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class Metrics:
    total_return: float
    cagr: float
    sharpe: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    num_trades: int
    avg_trade_return: float

    def as_dict(self) -> dict:
        return {
            "총수익률": f"{self.total_return:.1%}",
            "CAGR": f"{self.cagr:.1%}",
            "샤프": f"{self.sharpe:.2f}",
            "MDD": f"{self.max_drawdown:.1%}",
            "승률": f"{self.win_rate:.1%}",
            "손익비(PF)": f"{self.profit_factor:.2f}",
            "매매횟수": self.num_trades,
            "평균매매수익": f"{self.avg_trade_return:.2%}",
        }


def compute(equity: pd.Series, trades: pd.DataFrame) -> Metrics:
    equity = equity.dropna()
    if len(equity) < 2:
        return Metrics(0, 0, 0, 0, 0, 0, 0, 0)

    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    days = (equity.index[-1] - equity.index[0]).days or 1
    years = days / 365.25
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 else 0.0

    daily_ret = equity.pct_change().dropna()
    sharpe = (
        np.sqrt(TRADING_DAYS) * daily_ret.mean() / daily_ret.std()
        if daily_ret.std() > 0 else 0.0
    )

    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    max_dd = drawdown.min()

    if len(trades):
        pnl = trades["return_pct"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        win_rate = len(wins) / len(pnl)
        gross_win = wins.sum()
        gross_loss = -losses.sum()
        profit_factor = gross_win / gross_loss if gross_loss > 0 else float("inf")
        avg_trade = pnl.mean()
    else:
        win_rate = profit_factor = avg_trade = 0.0

    return Metrics(
        total_return=total_return, cagr=cagr, sharpe=sharpe,
        max_drawdown=max_dd, win_rate=win_rate, profit_factor=profit_factor,
        num_trades=len(trades), avg_trade_return=avg_trade,
    )
