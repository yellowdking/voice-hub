"""Command-line entrypoints for `voice-hub` (`serve`, `preload`, `ping`)."""

from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice-hub", description="Voice Hub ASR & Translation service")
    sub = parser.add_subparsers(dest="cmd")

    p_serve = sub.add_parser("serve", help="Start HTTP server")
    p_serve.add_argument("--host", default=os.environ.get("VOICE_HOST", "0.0.0.0"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("VOICE_PORT", "18630")))

    p_preload = sub.add_parser("preload", help="Download ASR and NLLB-200 int8 models to disk")
    p_preload.add_argument("--model-dir", default=os.environ.get("VOICE_MODEL_DIR", "/opt/voice-hub/models"))

    p_ping = sub.add_parser("ping", help="Verify VHP-v1 handshake and capabilities")
    p_ping.add_argument("--host", default="127.0.0.1")
    p_ping.add_argument("--port", type=int, default=int(os.environ.get("VOICE_PORT", "18630")))

    args = parser.parse_args(argv)
    if args.cmd == "preload":
        from .engine import VoiceHubEngine

        eng = VoiceHubEngine(model_dir=args.model_dir, idle_unload_sec=0)
        paths = eng.preload_all_to_disk()
        print(json.dumps({"ok": True, "models": paths}, ensure_ascii=False))
        return 0

    if args.cmd == "ping":
        from .client import VoiceHubClient

        c = VoiceHubClient(args.host, args.port)
        print(json.dumps(c.ping(), ensure_ascii=False))
        return 0

    host = getattr(args, "host", os.environ.get("VOICE_HOST", "0.0.0.0"))
    port = int(getattr(args, "port", os.environ.get("VOICE_PORT", "18630")))
    import uvicorn

    from .app import create_app

    uvicorn.run(create_app(), host=host, port=port, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
