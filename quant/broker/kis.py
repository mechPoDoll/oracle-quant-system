"""한국투자증권(KIS) OpenAPI 클라이언트.

키가 없으면 동작하지 않는다. 환경변수 또는 config/kis.env로 키를 넣으면 바로 쓸 수 있게
미리 만들어 둔 스캐폴드다. 엔드포인트/tr_id는 KIS 공식 문서 기준이며, 스펙 변경 시
공식 문서(https://apiportal.koreainvestment.com)와 대조 필요.

제공 기능:
  - 접근토큰 발급/캐시(24h)
  - 현재가 조회
  - 일봉/분봉 조회 (→ pandas DataFrame, 기존 백테스터와 동일 규격)
  - 실시간 체결/호가 WebSocket 구독 (websocket-client 필요)
주문(매수/매도)은 다음 단계에서 붙인다.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

REAL_BASE = "https://openapi.koreainvestment.com:9443"
PAPER_BASE = "https://openapivts.koreainvestment.com:29443"
REAL_WS = "ws://ops.koreainvestment.com:21000"
PAPER_WS = "ws://ops.koreainvestment.com:31000"

_TOKEN_CACHE = Path(__file__).resolve().parents[2] / "data" / ".kis_token.json"


@dataclass
class KISConfig:
    app_key: str
    app_secret: str
    account: str          # 계좌번호 앞 8자리 (예: "50123456")
    account_prod: str = "01"
    paper: bool = True    # 모의투자 여부

    @property
    def base(self) -> str:
        return PAPER_BASE if self.paper else REAL_BASE

    @property
    def ws(self) -> str:
        return PAPER_WS if self.paper else REAL_WS

    @classmethod
    def from_env(cls) -> "KISConfig":
        """환경변수에서 로드. KIS_APP_KEY / KIS_APP_SECRET / KIS_ACCOUNT / KIS_MODE(paper|real)."""
        _load_env_file()
        key = os.environ.get("KIS_APP_KEY")
        sec = os.environ.get("KIS_APP_SECRET")
        acc = os.environ.get("KIS_ACCOUNT", "")
        if not key or not sec:
            raise RuntimeError(
                "KIS 키가 없습니다. config/kis.env에 KIS_APP_KEY/KIS_APP_SECRET/KIS_ACCOUNT를 넣으세요."
            )
        return cls(app_key=key, app_secret=sec, account=acc,
                   paper=os.environ.get("KIS_MODE", "paper") != "real")


def _load_env_file() -> None:
    env = Path(__file__).resolve().parents[2] / "config" / "kis.env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


class KISClient:
    def __init__(self, config: KISConfig | None = None):
        self.cfg = config or KISConfig.from_env()
        self._token: str | None = None
        self._token_exp: float = 0.0

    # ── 인증 ───────────────────────────────────────────────
    def token(self) -> str:
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        cached = self._read_token_cache()
        if cached:
            return cached
        resp = requests.post(
            f"{self.cfg.base}/oauth2/tokenP",
            json={"grant_type": "client_credentials",
                  "appkey": self.cfg.app_key, "appsecret": self.cfg.app_secret},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        self._token = data["access_token"]
        self._token_exp = time.time() + int(data.get("expires_in", 86400))
        self._write_token_cache()
        return self._token

    def approval_key(self) -> str:
        """WebSocket 접속용 approval_key."""
        resp = requests.post(
            f"{self.cfg.base}/oauth2/Approval",
            json={"grant_type": "client_credentials",
                  "appkey": self.cfg.app_key, "secretkey": self.cfg.app_secret},
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()["approval_key"]

    def _headers(self, tr_id: str) -> dict:
        return {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {self.token()}",
            "appkey": self.cfg.app_key,
            "appsecret": self.cfg.app_secret,
            "tr_id": tr_id,
            "custtype": "P",
        }

    # ── 시세 ───────────────────────────────────────────────
    def current_price(self, code: str) -> dict:
        url = f"{self.cfg.base}/uapi/domestic-stock/v1/quotations/inquire-price"
        params = {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}
        r = requests.get(url, headers=self._headers("FHKST01010100"), params=params, timeout=10)
        r.raise_for_status()
        return r.json().get("output", {})

    def daily_ohlcv(self, code: str, start: str, end: str) -> pd.DataFrame:
        """일봉. start/end = 'YYYYMMDD'. 반환 규격은 loader와 동일."""
        url = f"{self.cfg.base}/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice"
        params = {
            "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code,
            "FID_INPUT_DATE_1": start, "FID_INPUT_DATE_2": end,
            "FID_PERIOD_DIV_CODE": "D", "FID_ORG_ADJ_PRC": "0",
        }
        r = requests.get(url, headers=self._headers("FHKST03010100"), params=params, timeout=10)
        r.raise_for_status()
        rows = r.json().get("output2", [])
        return _candles_to_df(rows, date_key="stck_bsop_date")

    def minute_ohlcv(self, code: str, base_time: str = "153000") -> pd.DataFrame:
        """당일 분봉. base_time = 기준시각 'HHMMSS'(이 시각 이전 30건). 반환 규격 loader와 동일."""
        url = f"{self.cfg.base}/uapi/domestic-stock/v1/quotations/inquire-time-itemchartprice"
        params = {
            "FID_ETC_CLS_CODE": "", "FID_COND_MRKT_DIV_CODE": "J",
            "FID_INPUT_ISCD": code, "FID_INPUT_HOUR_1": base_time,
            "FID_PW_DATA_INCU_YN": "Y",
        }
        r = requests.get(url, headers=self._headers("FHKST03010200"), params=params, timeout=10)
        r.raise_for_status()
        rows = r.json().get("output2", [])
        return _candles_to_df(rows, date_key="stck_cntg_hour", intraday=True)

    # ── 실시간(WebSocket) ──────────────────────────────────
    def stream(self, codes: list[str], on_tick, tr_id: str = "H0STCNT0"):
        """실시간 체결(H0STCNT0)/호가(H0STASP0) 구독. websocket-client 필요.
        on_tick(code, fields: list[str]) 콜백 호출. Ctrl-C로 종료."""
        import websocket  # pip install websocket-client

        approval = self.approval_key()

        def _sub(ws, code):
            msg = {"header": {"approval_key": approval, "custtype": "P",
                              "tr_type": "1", "content-type": "utf-8"},
                   "body": {"input": {"tr_id": tr_id, "tr_key": code}}}
            ws.send(json.dumps(msg))

        def on_open(ws):
            for c in codes:
                _sub(ws, c)

        def on_message(ws, message):
            if message[0] in ("0", "1"):  # 실시간 데이터
                parts = message.split("|")
                if len(parts) >= 4:
                    body = parts[3].split("^")
                    on_tick(body[0], body)
            # '{' 로 시작하면 구독응답/PINGPONG → 무시

        ws = websocket.WebSocketApp(self.cfg.ws, on_open=on_open, on_message=on_message)
        ws.run_forever()

    # ── 토큰 캐시 ──────────────────────────────────────────
    def _read_token_cache(self) -> str | None:
        try:
            d = json.loads(_TOKEN_CACHE.read_text())
            if d.get("mode") == ("paper" if self.cfg.paper else "real") and time.time() < d["exp"] - 60:
                self._token, self._token_exp = d["token"], d["exp"]
                return self._token
        except Exception:  # noqa: BLE001
            pass
        return None

    def _write_token_cache(self) -> None:
        try:
            _TOKEN_CACHE.write_text(json.dumps({
                "token": self._token, "exp": self._token_exp,
                "mode": "paper" if self.cfg.paper else "real",
            }))
        except Exception:  # noqa: BLE001
            pass


def _candles_to_df(rows: list[dict], date_key: str, intraday: bool = False) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "open": pd.to_numeric(df["stck_oprc"], errors="coerce"),
        "high": pd.to_numeric(df["stck_hgpr"], errors="coerce"),
        "low": pd.to_numeric(df["stck_lwpr"], errors="coerce"),
        "close": pd.to_numeric(df["stck_prpr" if intraday else "stck_clpr"], errors="coerce"),
        "volume": pd.to_numeric(df["cntg_vol" if intraday else "acml_vol"], errors="coerce"),
    })
    if intraday:
        out.index = pd.to_datetime(df["stck_cntg_hour"], format="%H%M%S").dt.time
    else:
        out.index = pd.to_datetime(df[date_key], format="%Y%m%d")
    return out.dropna().sort_index()
