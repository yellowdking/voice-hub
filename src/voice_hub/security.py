"""Stateless `VHP-v1` zero-key anti-abuse handshake, HMAC request signing, and replay protection."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import secrets
import threading
import time
from collections import OrderedDict, deque

VHP_VERSION = "VHP-v1"
VHP_PROTOCOL_KEY = b"voice-hub-protocol-v1:7d3e9a2c5f1b8046c2e8a4d9f3106b72"
TICKET_TTL_SEC = 600
MAX_CLOCK_SKEW_SEC = 300

_HEX_CHARS = frozenset("0123456789abcdef")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._/-]{1,64}$")
_SAFE_NONCE_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


def normalize_ticket_ip(ip_str: str | None) -> str:
    if not ip_str or not isinstance(ip_str, str):
        return "uds"
    cleaned = ip_str.strip()
    if not cleaned:
        return "uds"
    if cleaned == "testclient":
        return "loopback"
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return cleaned
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr.is_loopback:
        return "loopback"
    if isinstance(addr, ipaddress.IPv6Address):
        net = ipaddress.IPv6Network((addr, 64), strict=False)
        return f"{net.network_address}/64"
    return str(addr)


def compute_handshake_proof(ts: int | str, client_nonce: str, client_name: str = "runnote/3.2") -> str:
    msg = f"{VHP_VERSION}|handshake|{int(ts)}|{client_nonce}|{client_name}"
    return hmac.new(VHP_PROTOCOL_KEY, msg.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_handshake_proof(*, ts: int, client_nonce: str, client_name: str, proof: str) -> bool:
    if not _SAFE_NONCE_RE.match(client_nonce or ""):
        return False
    if not _SAFE_TOKEN_RE.match(client_name or ""):
        return False
    clean_proof = (proof or "").strip().lower()
    if len(clean_proof) != 64 or not all(ch in _HEX_CHARS for ch in clean_proof):
        return False
    expected = compute_handshake_proof(ts, client_nonce, client_name)
    return hmac.compare_digest(expected, clean_proof)


def derive_session_key(client_nonce: str, server_nonce: str) -> str:
    msg = f"{VHP_VERSION}|session|{client_nonce}|{server_nonce}"
    return hmac.new(VHP_PROTOCOL_KEY, msg.encode("utf-8"), hashlib.sha256).hexdigest()


def issue_vhp_ticket(
    server_secret: bytes,
    *,
    client_nonce: str,
    server_nonce: str,
    exp: int,
    client_ip: str | None,
) -> str:
    ip_tag = normalize_ticket_ip(client_ip)
    payload = f"v1.{int(exp)}.{client_nonce}.{server_nonce}"
    mac = hmac.new(server_secret, f"{payload}|{ip_tag}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{mac}"


def verify_vhp_ticket(
    server_secret: bytes,
    ticket: str,
    *,
    client_ip: str | None,
    now_ts: int | None = None,
) -> tuple[str, str, bool] | None:
    if not ticket or not isinstance(ticket, str):
        return None
    parts = ticket.strip().split(".")
    if len(parts) != 5 or parts[0] != "v1":
        return None
    _, exp_raw, client_nonce, server_nonce, mac = parts
    if not (_SAFE_NONCE_RE.match(client_nonce) and _SAFE_NONCE_RE.match(server_nonce)):
        return None
    clean_mac = mac.lower()
    if len(clean_mac) != 64 or not all(ch in _HEX_CHARS for ch in clean_mac):
        return None
    try:
        exp = int(exp_raw, 10)
    except ValueError:
        return None
    ip_tag = normalize_ticket_ip(client_ip)
    payload = f"v1.{exp}.{client_nonce}.{server_nonce}"
    expected_mac = hmac.new(server_secret, f"{payload}|{ip_tag}".encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_mac, clean_mac):
        return None
    eff_now = int(time.time()) if now_ts is None else int(now_ts)
    return (client_nonce, server_nonce, eff_now > exp)


def compute_request_signature(
    session_key: str,
    *,
    ts: int | str,
    nonce: str,
    method: str,
    path_and_query: str,
    body: bytes,
) -> str:
    body_hash = hashlib.sha256(body).hexdigest()
    canonical = f"{int(ts)}\n{nonce}\n{method.upper()}\n{path_and_query}\n{body_hash}"
    return hmac.new(session_key.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()


class ReplayAndRateGuard:
    """Bounded in-memory replay nonce cache and per-IP sliding window rate limiter."""

    def __init__(self, max_nonces: int = 8192, max_rpm_per_ip: int = 90) -> None:
        self._lock = threading.Lock()
        self._nonces: OrderedDict[str, float] = OrderedDict()
        self._max_nonces = max_nonces
        self._hits: dict[str, deque[float]] = {}
        self._max_rpm = max_rpm_per_ip
        self.server_secret: bytes = secrets.token_bytes(32)

    def check_rate(self, ip_key: str, now_mono: float | None = None) -> bool:
        now = time.monotonic() if now_mono is None else now_mono
        cutoff = now - 60.0
        with self._lock:
            q = self._hits.get(ip_key)
            if q is None:
                q = deque()
                self._hits[ip_key] = q
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self._max_rpm:
                return False
            q.append(now)
            if len(self._hits) > 1024:
                stale_ips = [k for k, dq in self._hits.items() if not dq or dq[-1] < cutoff]
                for k in stale_ips:
                    self._hits.pop(k, None)
            return True

    def register_nonce(self, scope_nonce: str, ttl_sec: float = 360.0) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._nonces:
                oldest_key, exp_mono = next(iter(self._nonces.items()))
                if exp_mono <= now:
                    self._nonces.pop(oldest_key, None)
                else:
                    break
            if scope_nonce in self._nonces:
                return False
            self._nonces[scope_nonce] = now + ttl_sec
            while len(self._nonces) > self._max_nonces:
                self._nonces.popitem(last=False)
            return True
