"""FastAPI HTTP server for Voice Hub (`POST /v1/handshake`, `/v1/transcribe`, `/v1/translate`)."""

from __future__ import annotations

import asyncio
import hmac
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .engine import SUPPORTED_LANGS, VoiceHubEngine
from .security import (
    MAX_CLOCK_SKEW_SEC,
    TICKET_TTL_SEC,
    ReplayAndRateGuard,
    compute_request_signature,
    derive_session_key,
    issue_vhp_ticket,
    normalize_ticket_ip,
    verify_handshake_proof,
    verify_vhp_ticket,
)

MAX_AUDIO_UPLOAD_BYTES = 32 * 1024 * 1024


class HandshakeRequest(BaseModel):
    ts: int
    client_nonce: str = Field(..., min_length=16, max_length=64)
    client: str = Field(default="runnote/3.2", max_length=64)


class TranslateRequest(BaseModel):
    text: str = Field(..., max_length=24000)
    target_lang: str = Field(..., min_length=2, max_length=8)
    source_lang: str = Field(default="auto", max_length=8)


def create_app(engine: Any | None = None, *, api_key: str | None = None) -> FastAPI:
    active_engine = engine or VoiceHubEngine()
    guard = ReplayAndRateGuard()
    infer_sem = asyncio.Semaphore(1)
    configured_key = (os.environ.get("VOICE_API_KEY", "") if api_key is None else api_key).strip()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if engine is None and hasattr(active_engine, "close"):
                active_engine.close()

    app = FastAPI(title="voice-hub", version=__version__, docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.engine = active_engine
    app.state.guard = guard

    def _peer_ip(request: Request) -> str:
        return request.client.host if request.client else "127.0.0.1"

    def _verify_auth(request: Request, body: bytes) -> None:
        peer = _peer_ip(request)
        ip_key = normalize_ticket_ip(peer)
        if not guard.check_rate(ip_key):
            raise HTTPException(status_code=429, detail="请求过于频繁，请稍后重试", headers={"Retry-After": "2"})

        auth_hdr = request.headers.get("Authorization", "").strip()
        if configured_key and auth_hdr.startswith("Bearer "):
            tok = auth_hdr[7:].strip()
            if hmac.compare_digest(tok, configured_key):
                return

        now_ts = int(time.time())
        ticket = request.headers.get("X-VHP-Ticket", "").strip()
        ts_raw = request.headers.get("X-VHP-Timestamp", "").strip()
        nonce = request.headers.get("X-VHP-Nonce", "").strip()
        sig = request.headers.get("X-VHP-Signature", "").strip().lower()

        hdrs = {"X-VHP-Server-Time": str(now_ts)}
        if not (ticket and ts_raw and nonce and sig):
            raise HTTPException(status_code=401, detail="缺少会话签名", headers=hdrs)

        try:
            req_ts = int(ts_raw, 10)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail="时间戳无效", headers=hdrs) from exc

        if abs(now_ts - req_ts) > MAX_CLOCK_SKEW_SEC:
            raise HTTPException(status_code=401, detail="时钟偏差过大", headers=hdrs)

        verified = verify_vhp_ticket(guard.server_secret, ticket, client_ip=peer, now_ts=now_ts)
        if verified is None:
            raise HTTPException(status_code=401, detail="会话票据无效", headers=hdrs)
        client_nonce, server_nonce, is_expired = verified
        if is_expired:
            raise HTTPException(status_code=401, detail="会话票据已过期", headers=hdrs)

        session_key = derive_session_key(client_nonce, server_nonce)
        raw_query = request.url.query
        path_and_query = f"{request.url.path}?{raw_query}" if raw_query else request.url.path
        expected_sig = compute_request_signature(
            session_key,
            ts=req_ts,
            nonce=nonce,
            method=request.method,
            path_and_query=path_and_query,
            body=body,
        )
        if not hmac.compare_digest(expected_sig, sig):
            raise HTTPException(status_code=401, detail="请求签名校验失败", headers=hdrs)

        if not guard.register_nonce(f"{client_nonce}:{nonce}"):
            raise HTTPException(status_code=401, detail="重复的请求随机数", headers=hdrs)

    @app.get("/health")
    @app.get("/v1/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "voice-hub",
            "version": __version__,
            "asr_loaded": bool(getattr(active_engine, "asr_loaded", False)),
            "mt_loaded": bool(getattr(active_engine, "mt_loaded", False)),
            "languages": list(SUPPORTED_LANGS.keys()),
        }

    @app.post("/v1/handshake")
    async def handshake(payload: HandshakeRequest, request: Request, response: Response) -> Any:
        peer = _peer_ip(request)
        ip_key = normalize_ticket_ip(peer)
        if not guard.check_rate(f"hs:{ip_key}"):
            raise HTTPException(status_code=429, detail="握手过于频繁", headers={"Retry-After": "2"})

        now_ts = int(time.time())
        response.headers["X-VHP-Server-Time"] = str(now_ts)
        proof = request.headers.get("X-VHP-Proof", "").strip()
        if not verify_handshake_proof(
            ts=payload.ts,
            client_nonce=payload.client_nonce,
            client_name=payload.client,
            proof=proof,
        ):
            raise HTTPException(status_code=401, detail="握手校验失败", headers={"X-VHP-Server-Time": str(now_ts)})

        if abs(now_ts - payload.ts) > MAX_CLOCK_SKEW_SEC:
            return JSONResponse(
                status_code=409,
                content={"detail": "clock skew", "server_time": now_ts},
                headers={"X-VHP-Server-Time": str(now_ts)},
            )

        server_nonce = secrets.token_hex(16)
        exp = now_ts + TICKET_TTL_SEC
        ticket = issue_vhp_ticket(
            guard.server_secret,
            client_nonce=payload.client_nonce,
            server_nonce=server_nonce,
            exp=exp,
            client_ip=peer,
        )
        return {
            "ticket": ticket,
            "server_nonce": server_nonce,
            "expires_in": TICKET_TTL_SEC,
            "server_time": now_ts,
        }

    @app.get("/v1/capabilities")
    async def capabilities(request: Request) -> dict[str, Any]:
        _verify_auth(request, b"")
        return {
            "object": "capabilities",
            "version": __version__,
            "asr_languages": ["zh"],
            "translate_languages": list(SUPPORTED_LANGS.keys()),
            "max_audio_bytes": MAX_AUDIO_UPLOAD_BYTES,
        }

    @app.post("/v1/transcribe")
    async def transcribe(request: Request, lang: str = "zh") -> dict[str, Any]:
        cl_hdr = request.headers.get("Content-Length")
        if cl_hdr:
            try:
                if int(cl_hdr) > MAX_AUDIO_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="音频单段体积超出上限")
            except ValueError:
                pass
        body = await request.body()
        if len(body) > MAX_AUDIO_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="音频单段体积超出上限")
        if not body:
            raise HTTPException(status_code=400, detail="音频内容为空")
        _verify_auth(request, body)

        async with infer_sem:
            try:
                return await asyncio.to_thread(active_engine.transcribe_audio_bytes, body, lang=lang)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"语音识别失败: {exc}") from exc

    @app.post("/v1/translate")
    async def translate(request: Request) -> dict[str, Any]:
        body = await request.body()
        if len(body) > 256 * 1024:
            raise HTTPException(status_code=413, detail="文本体积超出上限")
        _verify_auth(request, body)
        try:
            payload = TranslateRequest.model_validate_json(body)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="翻译请求格式无效") from exc

        async with infer_sem:
            try:
                return await asyncio.to_thread(
                    active_engine.translate_text,
                    payload.text,
                    target_lang=payload.target_lang,
                    source_lang=payload.source_lang,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"翻译失败: {exc}") from exc

    return app
