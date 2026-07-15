"""1달(거래일 21일) 단위 성과 평가.

한 달치를 한 번만 돌리면 표본 1개라 운에 좌우된다. 그래서:
  - 전체 기간에 대해 포트폴리오를 굴린 뒤
  - 가능한 모든 '연속 21거래일(=1달)' 구간의 수익률 분포를 집계한다.
'무작위로 아무 한 달을 골랐을 때 실제로 얼마가 나오는가'에 답하는 방식.

사용법:
    python -m examples.run_month
    python -m examples.run_month 005930 000660 035420 ...
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from quant import Combo, PortfolioBacktester, PortfolioConfig, screener
from quant.data import loader

MONTH = 21  # 1달 ≈ 거래일 21일
DEFAULT_UNIVERSE = [
    "005930", "000660", "035420", "035720", "051910",
    "006400", "247540", "042660", "042700", "086520",
]


def rolling_month_returns(equity: pd.Series, window: int = MONTH) -> pd.Series:
    """겹치는 모든 window일 구간의 수익률."""
    e = equity.values
    if len(e) <= window:
        return pd.Series(dtype=float)
    r = e[window:] / e[:-window] - 1.0
    return pd.Series(r, index=equity.index[window:])


def main(argv: list[str]) -> None:
    universe = argv if argv else DEFAULT_UNIVERSE
    data = {}
    for s in universe:
        try:
            data[s] = loader.load(s, start="2021-01-01")
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {s}: {e}")

    scores, _ = screener.score_universe(data, min_turnover=1e8)

    cfg = PortfolioConfig(
        initial_cash=100_000, max_positions=5, invest_frac=1.0,
        stop_loss=0.08, take_profit=0.20,
    )
    combo = Combo(entry_threshold=0.45, exit_threshold=0.25)
    res = PortfolioBacktester(cfg).run(data, combo, scores)

    r = rolling_month_returns(res.equity)
    if r.empty:
        print("데이터가 1달보다 짧습니다.")
        return

    print(f"\n1달(21거래일) 구간 {len(r)}개 분석 | 유니버스 {len(data)}종목")
    print("=" * 56)
    print(f"  평균 월수익      : {r.mean():+.1%}")
    print(f"  중앙값           : {r.median():+.1%}")
    print(f"  최고의 달        : {r.max():+.1%}")
    print(f"  최악의 달        : {r.min():+.1%}")
    print(f"  월수익 표준편차  : {r.std():.1%}")
    print()
    print(f"  플러스 난 달 비율: {(r > 0).mean():.1%}")
    print(f"  월 +30% 이상     : {(r >= 0.30).mean():.1%}  ({(r >= 0.30).sum()}개)")
    print(f"  월 +100% 이상    : {(r >= 1.00).mean():.1%}  ({(r >= 1.00).sum()}개)")
    print(f"  월 +1000% 이상   : {(r >= 10.0).mean():.1%}  ({(r >= 10.0).sum()}개)  ← 목표")
    print(f"  월 -30% 이하(반토막 직전): {(r <= -0.30).mean():.1%}  ({(r <= -0.30).sum()}개)")

    # 가장 최근 1달을 콕 집어서
    last = res.equity.iloc[-1] / res.equity.iloc[-1 - MONTH] - 1 if len(res.equity) > MONTH else float("nan")
    print(f"\n  [가장 최근 1달] {last:+.1%}")

    print("\n[결론] 목표는 월 +1000%인데, 위 '월 +1000% 이상' 칸이 실제 확률입니다.")
    print("  같은 시스템에서 '월 -30% 이하' 칸이 훨씬 크다는 게 고위험의 실체입니다.")


if __name__ == "__main__":
    main(sys.argv[1:])
