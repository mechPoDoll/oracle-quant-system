"""콤보 전략 + 스크리너 기반 멀티종목 포트폴리오 백테스트.

사용법:
    python -m examples.run_portfolio
    python -m examples.run_portfolio 005930 000660 042660 035720 247540

핵심: 여러 종목 중 매일 스크리너 상위 N개를 골라, 콤보 신호가 켜진 것만 분산 보유.
'월 1000%' 목표가 통계적으로 얼마나 비현실적인지 함께 출력한다.
"""
from __future__ import annotations

import sys

import numpy as np

from quant import Combo, PortfolioBacktester, PortfolioConfig, screener
from quant.data import loader

DEFAULT_UNIVERSE = [
    "005930", "000660", "035420", "035720", "051910",
    "006400", "247540", "042660", "042700", "086520",
]


def monthly_return(equity) -> float:
    m = equity.resample("ME").last().pct_change().dropna()
    return m


def main(argv: list[str]) -> None:
    universe = argv if argv else DEFAULT_UNIVERSE
    data = {}
    for s in universe:
        try:
            data[s] = loader.load(s, start="2021-01-01")
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {s}: {e}")
    print(f"\n유니버스 {len(data)}종목 | 기간 {min(d.index[0] for d in data.values()).date()} ~ "
          f"{max(d.index[-1] for d in data.values()).date()}")
    print("=" * 56)

    scores, eligible = screener.score_universe(data, min_turnover=1e8)

    # 공격형 세팅: 5종목 풀투자, 손절 -8% / 익절 +20%
    cfg = PortfolioConfig(
        initial_cash=100_000,
        max_positions=5,
        invest_frac=1.0,
        stop_loss=0.08,
        take_profit=0.20,
    )
    combo = Combo(entry_threshold=0.45, exit_threshold=0.25)

    res = PortfolioBacktester(cfg).run(data, combo, scores)

    print("\n[콤보+스크리너 포트폴리오]")
    print(res.summary())
    print(f"  최종자산    : {res.equity.iloc[-1]:,.0f}원 (시작 {cfg.initial_cash:,.0f}원)")

    mret = monthly_return(res.equity)
    if len(mret):
        best = mret.max()
        print("\n[월간 수익률 통계]")
        print(f"  평균 월수익 : {mret.mean():.1%}")
        print(f"  최고의 달   : {best:.1%}")
        print(f"  월 +100% 이상 달 수: {(mret >= 1.0).sum()} / {len(mret)}")
        print(f"  월 +1000% 이상 달 수: {(mret >= 10.0).sum()} / {len(mret)}")

    print("\n[현실 점검] 월 +1000%(10배)는 거래일 20일 기준 하루 +12.2% 복리와 동일.")
    print("  국내 상한가(+30%)의 1/3 이상을 단 하루도 안 빠지고 한 달 내내 내야 하는 값이라,")
    print("  위 백테스트의 MDD를 보면 그 전에 계좌가 반토막 나는 구간이 먼저 옵니다.")


if __name__ == "__main__":
    main(sys.argv[1:])
