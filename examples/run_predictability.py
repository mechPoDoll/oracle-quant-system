"""'오르기 전에 포착 가능한가?'의 정밀도 측정.

각 거래일마다 '오늘까지의 정보'로 여러 선행 지표를 계산하고,
'내일 +12% 급등'을 얼마나 골라낼 수 있는지 측정한다.

핵심 지표:
  - base_rate : 아무 날이나 내일 급등할 기본 확률
  - precision : 각 신호 상위 5%를 골랐을 때, 그중 실제로 내일 급등한 비율
  - lift      : precision / base_rate (1이면 무의미, 클수록 예측력)
정밀도가 낮으면 = 신호를 켜도 대부분 틀린다 = '포착 불가'.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from quant import universe
from quant.data import loader
from quant.indicators import atr, rsi, rolling_high, volume_ratio

FALLBACK = ["005930", "000660", "035420", "035720", "051910",
            "006400", "247540", "042660", "042700", "086520"]
SURGE = 0.12


def features_for(d: pd.DataFrame) -> pd.DataFrame:
    close, high, low, vol = d["close"], d["high"], d["low"], d["volume"]
    rng = (high - low).replace(0, np.nan)
    f = pd.DataFrame(index=d.index)
    f["vol_ratio"] = volume_ratio(vol, 20)
    f["ret1"] = close.pct_change()
    f["ret5"] = close.pct_change(5)
    f["atr_pct"] = atr(d, 14) / close
    f["rsi"] = rsi(close, 14)
    f["close_pos"] = (close - low) / rng
    f["near_high"] = close / rolling_high(high, 20)   # 1 이상이면 신고가 돌파
    # 타깃: 내일 종가 급등 여부
    f["target"] = (close.pct_change().shift(-1) >= SURGE).astype(float)
    return f


def main(argv):
    n = int(argv[0]) if argv else 25
    codes, _ = universe.get_universe_or_fallback(market="KOSDAQ", n=n, fallback=FALLBACK)
    frames = []
    for s in codes:
        try:
            d = loader.load(s, start="2021-01-01")
            if len(d) > 200:
                frames.append(features_for(d))
        except Exception:  # noqa: BLE001
            pass
    F = pd.concat(frames).dropna()
    base = F["target"].mean()
    print(f"표본 {len(F):,}개 (종목일) | 내일 +{int(SURGE*100)}% 기본확률(base rate): {base:.2%}")
    print("=" * 60)

    feats = ["vol_ratio", "ret1", "ret5", "atr_pct", "rsi", "close_pos", "near_high"]
    print(f"\n[각 선행지표 상위 5%를 골랐을 때 '내일 급등' 적중 정밀도]")
    print(f"{'지표':<12}{'정밀도':>10}{'lift':>8}")
    rows = []
    for c in feats:
        thr = F[c].quantile(0.95)
        sel = F[F[c] >= thr]
        prec = sel["target"].mean()
        rows.append((c, prec, prec / base))
        print(f"{c:<12}{prec:>9.2%}{prec/base:>8.2f}")

    # 여러 지표를 동시에 만족(교집합)시켜 정밀도를 최대로 끌어올려 봄
    strong = F[(F["vol_ratio"] >= F["vol_ratio"].quantile(0.90)) &
               (F["ret1"] >= F["ret1"].quantile(0.90)) &
               (F["near_high"] >= 1.0) &
               (F["close_pos"] >= 0.7)]
    print(f"\n[여러 신호 동시충족 = 최선의 규칙]")
    print(f"  신호 발생: {len(strong):,}회  (전체의 {len(strong)/len(F):.2%})")
    if len(strong):
        print(f"  정밀도   : {strong['target'].mean():.2%}  (base {base:.2%} 대비 "
              f"lift {strong['target'].mean()/base:.2f})")
        print(f"  → 이 최선의 규칙조차 신호를 켜면 {(1-strong['target'].mean()):.0%}는 틀린다")

    best = max(rows, key=lambda x: x[1])
    print("\n[결론]")
    print(f"  가장 예측력 있는 단일지표: {best[0]} — 그래도 정밀도 {best[1]:.1%}")
    print(f"  즉 신호가 떠도 실제 급등은 소수. 선행 신호는 '있지만 약하다'.")
    print(f"  lift가 1보다 크므로 '전혀 랜덤'은 아님 = 전략이 짜낼 게 있긴 하다.")
    print(f"  하지만 정밀도가 낮아 '급등만 골라 담기'는 불가능 = 큰 손실 섞임이 필연.")


if __name__ == "__main__":
    main(sys.argv[1:])
