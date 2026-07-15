"""최대 정보 투입 + 머신러닝으로 급등 예측 정밀도 천장 측정.

- 피처: 거래량/수익률/변동성/추세/캔들/RSI·MACD·스토캐스틱 + 교차단면 순위(그날 유니버스 내 상대강도).
- 모델: GradientBoosting.
- 평가: 시간순 분할(과거 학습 → 안 본 미래 테스트) = out-of-sample. 과최적화 방지.
- 비교: 단일지표 최선(정밀도 ~6%)을 얼마나 넘는가.

사용법: python -m examples.run_ml            # KOSDAQ 40종목
        python -m examples.run_ml 60
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from quant import universe
from quant.data import loader
from quant.indicators import atr, ema, rsi, rolling_high, sma, volume_ratio, bollinger

FALLBACK = ["005930", "000660", "035420", "035720", "051910",
            "006400", "247540", "042660", "042700", "086520"]
SURGE = 0.12


def make_features(d: pd.DataFrame) -> pd.DataFrame:
    close, high, low, vol = d["close"], d["high"], d["low"], d["volume"]
    rng = (high - low).replace(0, np.nan)
    f = pd.DataFrame(index=d.index)

    # 거래량
    f["volr5"] = volume_ratio(vol, 5)
    f["volr20"] = volume_ratio(vol, 20)
    f["vol_trend"] = sma(vol, 5) / sma(vol, 20)
    # 수익률/모멘텀
    for k in (1, 2, 3, 5, 10, 20):
        f[f"ret{k}"] = close.pct_change(k)
    f["gap"] = d["open"] / close.shift(1) - 1
    up = (close.diff() > 0).astype(int)
    f["up_streak"] = up.groupby((up != up.shift()).cumsum()).cumcount() + 1
    f["up_streak"] = f["up_streak"] * up
    # 변동성
    f["atr_pct"] = atr(d, 14) / close
    f["rvol20"] = close.pct_change().rolling(20).std()
    lo_b, mid_b, up_b = bollinger(close, 20, 2)
    f["bb_width"] = (up_b - lo_b) / mid_b
    f["bb_pos"] = (close - lo_b) / (up_b - lo_b)
    # 추세/위치
    f["ema5_gap"] = close / ema(close, 5) - 1
    f["ema20_gap"] = close / ema(close, 20) - 1
    f["ema60_gap"] = close / ema(close, 60) - 1
    f["near_h20"] = close / rolling_high(high, 20)
    f["near_h60"] = close / rolling_high(high, 60)
    # 오실레이터
    f["rsi"] = rsi(close, 14)
    ll = low.rolling(14).min(); hh = high.rolling(14).max()
    f["stoch"] = (close - ll) / (hh - ll)
    macd = ema(close, 12) - ema(close, 26)
    f["macd_hist"] = macd - ema(macd, 9)
    # 캔들
    f["close_pos"] = (close - low) / rng
    f["body"] = (close - d["open"]) / close
    f["upper_wick"] = (high - np.maximum(close, d["open"])) / close

    # 타깃: 내일 종가 +SURGE 이상
    f["target"] = (close.pct_change().shift(-1) >= SURGE).astype(float)
    return f


def main(argv):
    n = int(argv[0]) if argv else 40
    codes, _ = universe.get_universe_or_fallback(market="KOSDAQ", n=n, fallback=FALLBACK)
    frames = []
    for s in codes:
        try:
            d = loader.load(s, start="2020-06-01")
            if len(d) > 300:
                fr = make_features(d)
                fr["symbol"] = s
                frames.append(fr)
        except Exception:  # noqa: BLE001
            pass
    F = pd.concat(frames)

    # 교차단면 순위(그날 유니버스 내 상대 위치) 추가 = 진짜 새 정보
    for col in ["ret5", "volr20", "atr_pct", "macd_hist", "ema20_gap"]:
        F[f"xs_{col}"] = F.groupby(level=0)[col].rank(pct=True)

    F = F.replace([np.inf, -np.inf], np.nan).dropna()
    feat_cols = [c for c in F.columns if c not in ("target", "symbol")]

    # 시간순 분할: 앞 70% 학습, 뒤 30% 테스트 (out-of-sample)
    F = F.sort_index()
    split_date = F.index[int(len(F) * 0.70)]
    train = F[F.index < split_date]
    test = F[F.index >= split_date]

    from sklearn.ensemble import GradientBoostingClassifier
    Xtr, ytr = train[feat_cols].values, train["target"].values
    Xte, yte = test[feat_cols].values, test["target"].values

    print(f"피처 {len(feat_cols)}개 | 학습 {len(train):,} / 테스트 {len(test):,} (out-of-sample)")
    print(f"테스트 기간 {split_date.date()} ~ {F.index[-1].date()} | "
          f"급등 기본확률 {yte.mean():.2%}")
    print("=" * 60)

    clf = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=0)
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)[:, 1]

    base = yte.mean()
    print("\n[모델 예측확률 상위 X%를 골랐을 때 실제 급등 정밀도 — 안 본 미래]")
    print(f"{'상위':>6}{'건수':>8}{'정밀도':>10}{'lift':>8}")
    order = np.argsort(-proba)
    for pct in (0.01, 0.02, 0.05, 0.10):
        k = max(1, int(len(proba) * pct))
        sel = order[:k]
        prec = yte[sel].mean()
        print(f"{pct:>5.0%}{k:>8,}{prec:>9.2%}{prec/base:>8.2f}")

    # 가장 중요한 정보(피처)
    imp = pd.Series(clf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print("\n[예측에 가장 기여한 정보 TOP 8]")
    for k, v in imp.head(8).items():
        print(f"    {k:<12}{v:.3f}")

    top5 = yte[order[:max(1, int(len(proba) * 0.05))]].mean()
    print("\n[결론]")
    print(f"  단일지표 최선(이전): 정밀도 ~6.4%")
    print(f"  ML+최대정보(현재, 안본 미래) 상위5%: 정밀도 {top5:.1%}")
    if top5 > 0.08:
        print("  → 정보 추가로 정밀도가 유의미하게 올랐다(그래도 대부분은 여전히 오답).")
    else:
        print("  → 정보를 최대로 넣어도 정밀도 천장은 크게 안 오른다 = 일봉 데이터의 한계.")


if __name__ == "__main__":
    main(sys.argv[1:])
