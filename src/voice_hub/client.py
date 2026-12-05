"""Zero-dependency stdlib Python client for Voice Hub (`VHP-v1` protocol)."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import secrets
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

from .security import VHP_PROTOCOL_KEY, VHP_VERSION


class VoiceHubError(RuntimeError):
    def __init__(self, message: str, *, status_code: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class _SessionTicket:
    ticket: str
    session_key: str
    expires_at_mono: float
    expires_at_wall: float
    clock_offset_s: float


class _NoRedirectProcessor:
    pass


class VoiceHubClient:
    """Thread-safe `VHP-v1` HTTP client requiring only `host` and `port`."""

    def __init__(
        self,
        host: str,
        port: int = 18630,
        *,
        scheme: str = "http",
        api_key: str = "",
        client_name: str = "voice-hub-sdk/0.1",
    ) -> None:
        raw = (host or "").strip()
        if "://" in raw:
            u = urllib.parse.urlsplit(raw)
            self.scheme = u.scheme.lower() or "http"
            self.host = (u.hostname or "").strip()
            self.port = int(u.port or (443 if self.scheme == "https" else port))
        else:
            self.scheme = scheme.lower() or "http"
            if ":" in raw and not raw.startswith("["):
                h, _, p = raw.rpartition(":")
                self.host = h.strip()
                self.port = int(p)
            else:
                self.host = raw.strip("[]")
                self.port = int(port)
        self.api_key = (api_key or "").strip()
        self.client_name = client_name
        self._lock = threading.Lock()
        self._state: _SessionTicket | None = None
        self._clock_offset_s: float = 0.0

    def _raw_http(
        self,
        method: str,
        path: str,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, dict[str, str], bytes]:
        conn_cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(self.host, self.port, timeout=timeout)
        try:
            conn.request(method.upper(), path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read(32 * 1024 * 1024)
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_hdrs, raw
        finally:
            conn.close()

    def _compute_proof(self, ts: int, client_nonce: str) -> str:
        msg = f"{VHP_VERSION}|handshake|{ts}|{client_nonce}|{self.client_name}"
        return hmac.new(VHP_PROTOCOL_KEY, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    def _derive_session_key(self, client_nonce: str, server_nonce: str) -> str:
        msg = f"{VHP_VERSION}|session|{client_nonce}|{server_nonce}"
        return hmac.new(VHP_PROTOCOL_KEY, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    def handshake(self, timeout: float = 10.0) -> _SessionTicket:
        for attempt in range(2):
            now_adj = int(time.time() + self._clock_offset_s)
            c_nonce = secrets.token_hex(16)
            proof = self._compute_proof(now_adj, c_nonce)
            payload = json.dumps({"ts": now_adj, "client_nonce": c_nonce, "client": self.client_name}).encode("utf-8")
            status, hdrs, raw = self._raw_http(
                "POST",
                "/v1/handshake",
                body=payload,
                headers={"Content-Type": "application/json", "X-VHP-Proof": proof},
                timeout=timeout,
            )
            srv_hdr = hdrs.get("x-vhp-server-time", "")
            if srv_hdr:
                try:
                    self._clock_offset_s = float(srv_hdr) - time.time()
                except ValueError:
                    pass
            if status == 409 and attempt == 0:
                try:
                    data = json.loads(raw.decode("utf-8"))
                    if "server_time" in data:
                        self._clock_offset_s = float(data["server_time"]) - time.time()
                except Exception:
                    pass
                continue
            if status != 200:
                raise VoiceHubError(f"握手失败 ({status})", status_code=status)
            data = json.loads(raw.decode("utf-8"))
            ticket = str(data["ticket"])
            s_nonce = str(data["server_nonce"])
            exp_in = float(data.get("expires_in", 600))
            if "server_time" in data:
                self._clock_offset_s = float(data["server_time"]) - time.time()
            skey = self._derive_session_key(c_nonce, s_nonce)
            margin = min(60.0, max(5.0, exp_in * 0.2))
            st = _SessionTicket(
                ticket=ticket,
                session_key=skey,
                expires_at_mono=time.monotonic() + exp_in - margin,
                expires_at_wall=time.time() + exp_in - margin,
                clock_offset_s=self._clock_offset_s,
            )
            self._state = st
            return st
        raise VoiceHubError("时钟校准握手失败", status_code=409)

    def _ensure_ticket(self, failed_ticket: str = "", timeout: float = 10.0) -> _SessionTicket:
        with self._lock:
            st = self._state
            if (
                st is not None
                and st.ticket != failed_ticket
                and time.monotonic() < st.expires_at_mono
                and time.time() < st.expires_at_wall
            ):
                return st
            return self.handshake(timeout=timeout)

    def request_signed(
        self,
        method: str,
        path_and_query: str,
        body: bytes = b"",
        *,
        content_type: str = "application/octet-stream",
        timeout: float = 90.0,
    ) -> dict[str, Any]:
        failed_t = ""
        for attempt in range(2):
            hdrs = {"Content-Type": content_type}
            if self.api_key:
                hdrs["Authorization"] = f"Bearer {self.api_key}"
                cur_ticket = ""
            else:
                st = self._ensure_ticket(failed_ticket=failed_t, timeout=min(10.0, timeout))
                cur_ticket = st.ticket
                ts = int(time.time() + st.clock_offset_s)
                nonce = secrets.token_hex(12)
                b_hash = hashlib.sha256(body).hexdigest()
                canon = f"{ts}\n{nonce}\n{method.upper()}\n{path_and_query}\n{b_hash}"
                sig = hmac.new(st.session_key.encode("utf-8"), canon.encode("utf-8"), hashlib.sha256).hexdigest()
                hdrs.update(
                    {
                        "X-VHP-Ticket": st.ticket,
                        "X-VHP-Timestamp": str(ts),
                        "X-VHP-Nonce": nonce,
                        "X-VHP-Signature": sig,
                    }
                )
            status, r_hdrs, raw = self._raw_http(method, path_and_query, body=body, headers=hdrs, timeout=timeout)
            srv_hdr = r_hdrs.get("x-vhp-server-time", "")
            if srv_hdr:
                try:
                    self._clock_offset_s = float(srv_hdr) - time.time()
                except ValueError:
                    pass
            if status == 401 and not self.api_key and attempt == 0:
                failed_t = cur_ticket
                continue
            if status != 200:
                msg = f"HTTP {status}"
                try:
                    detail = json.loads(raw.decode("utf-8")).get("detail")
                    if detail:
                        msg = str(detail)
                except Exception:
                    pass
                raise VoiceHubError(msg, status_code=status)
            return json.loads(raw.decode("utf-8"))
        raise VoiceHubError("认证失败", status_code=401)

    def ping(self, timeout: float = 8.0) -> dict[str, Any]:
        t0 = time.perf_counter()
        res = self.request_signed("GET", "/v1/capabilities", b"", content_type="application/json", timeout=timeout)
        ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
        return {"ok": True, "latencyMs": ms, "statusText": f"已连通 {ms}ms", "capabilities": res}

    def transcribe_bytes(self, audio_bytes: bytes, *, lang: str = "zh", timeout: float = 120.0) -> dict[str, Any]:
        q = urllib.parse.urlencode({"lang": lang or "zh"})
        return self.request_signed(
            "POST",
            f"/v1/transcribe?{q}",
            audio_bytes,
            content_type="application/octet-stream",
            timeout=timeout,
        )

    def translate(
        self,
        text: str,
        *,
        target_lang: str,
        source_lang: str = "auto",
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        payload = json.dumps(
            {"text": text, "target_lang": target_lang, "source_lang": source_lang},
            ensure_ascii=False,
        ).encode("utf-8")
        return self.request_signed("POST", "/v1/translate", payload, content_type="application/json", timeout=timeout)
