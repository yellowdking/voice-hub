"""Unit tests for Voice Hub VHP-v1 auth, language heuristics, and FastAPI routes."""

from __future__ import annotations

import json
import secrets
import time
import unittest
from typing import Any

from fastapi.testclient import TestClient

from voice_hub.app import create_app
from voice_hub.engine import detect_source_lang, split_long_line
from voice_hub.security import (
    compute_handshake_proof,
    compute_request_signature,
    derive_session_key,
)


class _DummyEngine:
    asr_loaded = True
    mt_loaded = False

    def transcribe_audio_bytes(self, raw_bytes: bytes, *, lang: str = "zh") -> dict[str, Any]:
        if raw_bytes == b"bad":
            raise ValueError("无法解析音频格式")
        return {
            "ok": True,
            "text": "今天下午三点召开产品评审会议。",
            "segments": [{"start": 0.0, "end": 2.8, "text": "今天下午三点召开产品评审会议。"}],
            "duration_sec": 2.8,
            "language": lang,
            "elapsed_ms": 12.5,
        }

    def translate_text(self, text: str, *, target_lang: str, source_lang: str = "auto") -> dict[str, Any]:
        if target_lang not in ("zh", "en", "ja", "ko"):
            raise ValueError(f"不支持的目标语言: {target_lang}")
        src = detect_source_lang(text, target_lang=target_lang) if source_lang == "auto" else source_lang
        return {
            "ok": True,
            "text": f"[{src}->{target_lang}] {text.strip()}",
            "source_lang": src,
            "target_lang": target_lang,
            "elapsed_ms": 8.2,
        }


class TestVoiceHub(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app(engine=_DummyEngine())
        self.client = TestClient(self.app)

    def _handshake(self, ts: int | None = None) -> tuple[str, str]:
        eff_ts = int(time.time()) if ts is None else ts
        c_nonce = secrets.token_hex(16)
        proof = compute_handshake_proof(eff_ts, c_nonce, "runnote/3.2")
        resp = self.client.post(
            "/v1/handshake",
            json={"ts": eff_ts, "client_nonce": c_nonce, "client": "runnote/3.2"},
            headers={"X-VHP-Proof": proof},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        return data["ticket"], derive_session_key(c_nonce, data["server_nonce"])

    def _signed_headers(self, ticket: str, skey: str, method: str, path: str, body: bytes) -> dict[str, str]:
        ts = int(time.time())
        nonce = secrets.token_hex(12)
        sig = compute_request_signature(skey, ts=ts, nonce=nonce, method=method, path_and_query=path, body=body)
        return {
            "X-VHP-Ticket": ticket,
            "X-VHP-Timestamp": str(ts),
            "X-VHP-Nonce": nonce,
            "X-VHP-Signature": sig,
        }

    def test_health_and_unauthenticated_rejection(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        r_unauth = self.client.post("/v1/transcribe", content=b"fake-audio")
        self.assertEqual(r_unauth.status_code, 401)

    def test_clock_skew_409_and_replay_protection(self) -> None:
        skew_ts = int(time.time()) - 900
        c_nonce = secrets.token_hex(16)
        proof = compute_handshake_proof(skew_ts, c_nonce, "runnote/3.2")
        r409 = self.client.post(
            "/v1/handshake",
            json={"ts": skew_ts, "client_nonce": c_nonce, "client": "runnote/3.2"},
            headers={"X-VHP-Proof": proof},
        )
        self.assertEqual(r409.status_code, 409)
        self.assertIn("server_time", r409.json())

        ticket, skey = self._handshake()
        hdrs = self._signed_headers(ticket, skey, "GET", "/v1/capabilities", b"")
        r1 = self.client.get("/v1/capabilities", headers=hdrs)
        self.assertEqual(r1.status_code, 200)
        # Replaying identical nonce must fail with 401
        r2 = self.client.get("/v1/capabilities", headers=hdrs)
        self.assertEqual(r2.status_code, 401)

    def test_transcribe_and_translate_routes(self) -> None:
        ticket, skey = self._handshake()

        audio = b"OggS-fake-opus-stream"
        path_asr = "/v1/transcribe?lang=zh"
        r_asr = self.client.post(
            path_asr,
            content=audio,
            headers=self._signed_headers(ticket, skey, "POST", path_asr, audio),
        )
        self.assertEqual(r_asr.status_code, 200)
        self.assertEqual(r_asr.json()["text"], "今天下午三点召开产品评审会议。")
        self.assertEqual(len(r_asr.json()["segments"]), 1)

        body_mt = json.dumps({"text": "会议纪要已整理完毕", "target_lang": "ja", "source_lang": "auto"}).encode("utf-8")
        r_mt = self.client.post(
            "/v1/translate",
            content=body_mt,
            headers={
                **self._signed_headers(ticket, skey, "POST", "/v1/translate", body_mt),
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(r_mt.status_code, 200)
        self.assertEqual(r_mt.json()["source_lang"], "zh")
        self.assertEqual(r_mt.json()["target_lang"], "ja")
        self.assertIn("[zh->ja]", r_mt.json()["text"])

    def test_script_detection_and_sentence_splitting(self) -> None:
        self.assertEqual(detect_source_lang("这是一段中文会议记录", target_lang="en"), "zh")
        self.assertEqual(detect_source_lang("本日の会議のアジェンダです", target_lang="zh"), "ja")
        self.assertEqual(detect_source_lang("오늘 회의록 요약입니다", target_lang="zh"), "ko")
        self.assertEqual(detect_source_lang("Project milestone review notes", target_lang="zh"), "en")

        long_p = "第一句内容。" * 45
        chunks = split_long_line(long_p, max_chars=120)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c) <= 120 for c in chunks))


if __name__ == "__main__":
    unittest.main()
