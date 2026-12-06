"""Voice Hub: lightweight Mandarin ASR & zh/en/ja/ko Translation service."""

from __future__ import annotations

__version__ = "0.1.1"
DEFAULT_VOICE_PORT = 18630

from .client import VoiceHubClient, VoiceHubError  # noqa: E402,F401
