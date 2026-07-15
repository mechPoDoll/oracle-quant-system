"""KIS 연결 점검. config/kis.env에 키를 넣은 뒤 실행.

    python -m examples.kis_check

토큰 발급 → 삼성전자 현재가 → 당일 분봉 몇 개를 찍어본다.
성공하면 실시간/자동매매 파이프를 붙일 준비 완료.
"""
from __future__ import annotations

from quant.broker.kis import KISClient, KISConfig


def main():
    try:
        cfg = KISConfig.from_env()
    except RuntimeError as e:
        print(f"[설정 없음] {e}")
        print("→ config/kis.env.example 를 config/kis.env 로 복사하고 키를 채우세요.")
        return

    print(f"모드: {'모의투자' if cfg.paper else '실계좌'} | base={cfg.base}")
    cli = KISClient(cfg)

    print("1) 토큰 발급 …", end=" ")
    tok = cli.token()
    print("성공" if tok else "실패")

    print("2) 삼성전자(005930) 현재가 …")
    px = cli.current_price("005930")
    print(f"   현재가 {px.get('stck_prpr')}원 | 등락률 {px.get('prdy_ctrt')}% | "
          f"거래량 {px.get('acml_vol')}")

    print("3) 당일 분봉 (최근 몇 개) …")
    mdf = cli.minute_ohlcv("005930")
    print(mdf.tail(5).to_string())

    print("\n연결 정상. 이제 실시간 수신/자동매매를 붙일 수 있습니다.")


if __name__ == "__main__":
    main()
