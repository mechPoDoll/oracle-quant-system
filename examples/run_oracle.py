"""'과거를 알면 제일 오른 종목만 사면 되잖아?'에 대한 증명.

1) 오라클: 미래를 아는(=내일 수익률을 미리 보는) 완벽 예지 매매. 이게 '천장'.
2) 현실: 그 정보는 '오늘' 시점엔 없다. 그래서 '승자 지속성'을 측정 —
   이번 달 많이 오른 종목이 다음 달에도 오르는가? (과거로 미래 승자를 맞힐 수 있나)

결론: 수익률이 낮은 건 '묶는 전략'이 없어서가 아니라, 미래 승자가 과거 데이터에
안 적혀 있어서다(지속성 ≈ 0).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from quant import universe
from quant.data import loader

MONTH = 21
FALLBACK = ["005930", "000660", "035420", "035720", "051910",
            "006400", "247540", "042660", "042700", "086520"]


def main(argv):
    n = int(argv[0]) if argv else 25
    codes, _ = universe.get_universe_or_fallback(market="KOSDAQ", n=n, fallback=FALLBACK)
    data = {}
    for s in codes:
        try:
            d = loader.load(s, start="2021-01-01")
            if len(d) > 200:
                data[s] = d
        except Exception:  # noqa: BLE001
            pass
    close = pd.DataFrame({s: d["close"] for s, d in data.items()}).dropna(how="all")
    daily_ret = close.pct_change()
    print(f"유니버스 {len(data)}종목 | 기간 {close.index[0].date()}~{close.index[-1].date()}")
    print("=" * 58)

    # ── 1) 오라클: 매일 '내일 최고 수익' 종목에 몰빵 (미래를 앎) ──
    next_ret = daily_ret.shift(-1)          # 오늘 행 = 내일 수익률
    best_next = next_ret.max(axis=1)         # 내일 최고 종목의 수익률
    cost = 0.002                             # 왕복 비용 대충
    oracle = (1 + best_next - cost).cumprod()
    oracle = oracle.dropna()
    orc_month = oracle.iloc[-1] ** (MONTH / len(oracle)) - 1 if len(oracle) else 0
    print("\n[1] 오라클(미래를 아는 완벽 예지 매매)")
    print(f"    5년 최종 배수 : {oracle.iloc[-1]:,.3g} 배")
    print(f"    환산 월수익   : {orc_month:+.0%}  ← 미래를 알면 월 1000%는 우습게 넘음")

    # ── 2) 승자 지속성: 이번 달 순위 vs 다음 달 순위 상관 ──
    monthly = close.resample("ME").last().pct_change()
    corrs = []
    for i in range(len(monthly) - 1):
        a, b = monthly.iloc[i], monthly.iloc[i + 1]
        pair = pd.concat([a, b], axis=1).dropna()
        if len(pair) >= 5:
            # 랭크 후 피어슨 = 스피어만 (scipy 불필요)
            corrs.append(pair.iloc[:, 0].rank().corr(pair.iloc[:, 1].rank()))
    corrs = pd.Series(corrs).dropna()

    # 이번 달 1등이 다음 달에도 상위권일 확률
    stay_top = []
    for i in range(len(monthly) - 1):
        a, b = monthly.iloc[i].dropna(), monthly.iloc[i + 1]
        if len(a) >= 5:
            winner = a.idxmax()
            rank_next = b.rank(ascending=False).get(winner, np.nan)
            if rank_next == rank_next:
                stay_top.append(rank_next <= max(1, len(b) // 5))  # 상위 20% 안?
    stay_top = pd.Series(stay_top)

    print("\n[2] 승자 지속성 (과거로 미래 승자를 맞힐 수 있나)")
    print(f"    월별 순위 상관(스피어만) 평균 : {corrs.mean():+.3f}  (0이면 완전 랜덤)")
    print(f"    '이번 달 1등'이 다음 달 상위20% : {stay_top.mean():.0%}  "
          f"(랜덤이면 ~20%)")

    print("\n[결론]")
    print("  · 미래를 알면(오라클) 월수익 수백~수천 % — '천장'은 존재한다.")
    print("  · 하지만 순위 상관이 0 근처 = 이번 달 승자가 다음 달 승자란 보장이 없다.")
    print("  · 즉 수익률이 낮은 건 '묶는 전략'이 없어서가 아니라,")
    print("    미래 승자가 과거 데이터에 안 적혀 있어서다. 전략은 그 약한 신호를 짜낼 뿐.")


if __name__ == "__main__":
    main(sys.argv[1:])
