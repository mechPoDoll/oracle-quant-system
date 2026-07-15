"""Parabolic 전략: '1달 안 최고 수익' 극대화 세팅 백테스트.

- 스크리너 대신 Parabolic 가속 점수로 종목 랭킹.
- 익절 상한 없음(take_profit=None) → 트레일링 스탑만으로 상승을 끝까지 태움.
- 집중(1종목 몰빵) vs 분산(3종목) 대조.

사용법:
    python -m examples.run_parabolic
"""
from __future__ import annotations

import sys

import pandas as pd

from quant import Parabolic, PortfolioBacktester, PortfolioConfig
from quant.data import loader

MONTH = 21
DEFAULT_UNIVERSE = [
    "005930", "000660", "035420", "035720", "051910",
    "006400", "247540", "042660", "042700", "086520",
]


def rolling_month_returns(equity, window=MONTH):
    e = equity.values
    if len(e) <= window:
        return pd.Series(dtype=float)
    return pd.Series(e[window:] / e[:-window] - 1.0, index=equity.index[window:])


def run(data, strat, scores, max_positions, label):
    cfg = PortfolioConfig(
        initial_cash=100_000, max_positions=max_positions, invest_frac=1.0,
        stop_loss=None, take_profit=None,  # 트레일링(전략 내장)만으로 청산
    )
    res = PortfolioBacktester(cfg).run(data, strat, scores)
    r = rolling_month_returns(res.equity)
    print(f"\n[{label}] (동시보유 {max_positions}종목)")
    print(res.summary())
    print(f"  최종자산    : {res.equity.iloc[-1]:,.0f}원")
    if not r.empty:
        p95 = r.quantile(0.95)
        print(f"  1달 최고    : {r.max():+.1%}   (상위5% 달: {p95:+.1%})")
        print(f"  1달 평균    : {r.mean():+.1%}   최악: {r.min():+.1%}")
        print(f"  월 +30%↑ {int((r>=0.3).sum())}개 | +50%↑ {int((r>=0.5).sum())}개 | "
              f"+100%↑ {int((r>=1.0).sum())}개")
    return res, r


def main(argv):
    universe = argv if argv else DEFAULT_UNIVERSE
    data = {s: loader.load(s, start="2021-01-01") for s in universe}
    strat = Parabolic(mom=5, ema_fast=10, vol_mult=1.5, atr_k=3.0)

    # 가속 점수로 종목 랭킹
    scores = pd.DataFrame({s: strat.score(data[s]) for s in universe})

    print(f"유니버스 {len(data)}종목 | Parabolic (익절 상한 없음, 트레일링 스탑)")
    print("=" * 58)

    run(data, strat, scores, max_positions=1, label="집중: 최강 가속 1종목 몰빵")
    run(data, strat, scores, max_positions=3, label="분산: 상위 3종목")

    print("\n[해석] 익절 상한을 없애고 1종목에 집중할수록 '최고의 달'은 커지지만,")
    print("  최악의 달과 MDD도 같이 커진다. 이게 최고 수익을 노리는 것의 대가다.")


if __name__ == "__main__":
    main(sys.argv[1:])
