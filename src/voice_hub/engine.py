"""Memory-bounded Mandarin ASR (`sherpa-onnx` SenseVoice int8) & Translation (`ctranslate2` NLLB-200 int8)."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_LANGS: dict[str, str] = {
    "zh": "zho_Hans",
    "en": "eng_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
}

SENSEVOICE_INT8_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
)
SILERO_VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
NLLB_HF_BASE = "https://huggingface.co/JustFrederik/nllb-200-distilled-600M-ct2-int8/resolve/main"
NLLB_FILES = ("config.json", "model.bin", "sentencepiece.bpe.model", "shared_vocabulary.txt")

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF]")
_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
_HANZI_RE = re.compile(r"[\u4E00-\u9FFF]")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\.])\s*")

_LIBC_TRIM_FN: Any = None
_LIBC_CHECKED = False


def release_native_heap() -> None:
    """Run Python GC and return freed glibc heap pages back to Linux OS."""
    gc.collect()
    if not sys.platform.startswith("linux"):
        return
    global _LIBC_TRIM_FN, _LIBC_CHECKED
    if not _LIBC_CHECKED:
        _LIBC_CHECKED = True
        with contextlib.suppress(OSError, AttributeError):
            libc = ctypes.CDLL("libc.so.6")
            fn = libc.malloc_trim
            fn.argtypes = [ctypes.c_size_t]
            fn.restype = ctypes.c_int
            _LIBC_TRIM_FN = fn
    if _LIBC_TRIM_FN is not None:
        with contextlib.suppress(Exception):
            _LIBC_TRIM_FN(0)


def detect_source_lang(text: str, target_lang: str = "") -> str:
    """Heuristic fast script detector among `zh`, `ja`, `ko`, `en`."""
    hangul = len(_HANGUL_RE.findall(text))
    kana = len(_KANA_RE.findall(text))
    hanzi = len(_HANZI_RE.findall(text))
    latin = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))

    scores = {
        "ko": hangul * 3,
        "ja": kana * 4 + (hanzi if kana > 0 else 0),
        "zh": hanzi * 2 if kana == 0 else hanzi,
        "en": latin,
    }
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_lang, best_score = ranked[0]
    if best_score == 0:
        return "en" if target_lang != "en" else "zh"
    if best_lang == target_lang and len(ranked) > 1 and ranked[1][1] > 0:
        return ranked[1][0]
    return best_lang


def split_long_line(line: str, max_chars: int = 220) -> list[str]:
    """Split a long paragraph into sentence-sized chunks under `max_chars`."""
    s = line.strip()
    if len(s) <= max_chars:
        return [s] if s else []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(s) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for p in parts:
        if len(p) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            for i in range(0, len(p), max_chars):
                chunks.append(p[i : i + max_chars])
            continue
        if not cur:
            cur = p
        elif len(cur) + 1 + len(p) <= max_chars:
            cur = f"{cur} {p}" if cur[-1].isascii() else f"{cur}{p}"
        else:
            chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def _download_file(url: str, dest: Path, timeout: float = 300.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + f".{os.getpid()}.tmp")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "voice-hub/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dest)
    except Exception:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def ensure_asr_models(model_root: Path) -> tuple[Path, Path, Path]:
    """Ensure SenseVoice int8 (`model.int8.onnx`, `tokens.txt`) and `silero_vad.onnx` exist on disk."""
    asr_dir = model_root / "asr"
    asr_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = asr_dir / "model.int8.onnx"
    tokens_path = asr_dir / "tokens.txt"
    vad_path = asr_dir / "silero_vad.onnx"

    if not (onnx_path.is_file() and tokens_path.is_file()):
        with tempfile.TemporaryDirectory(dir=str(asr_dir)) as td:
            archive_file = Path(td) / "sensevoice_int8.tar.bz2"
            _download_file(SENSEVOICE_INT8_ARCHIVE_URL, archive_file, timeout=600.0)
            with tarfile.open(archive_file, "r:bz2") as tf:
                for member in tf.getmembers():
                    bname = Path(member.name).name
                    if member.isfile() and bname in ("model.int8.onnx", "model.onnx", "tokens.txt"):
                        extracted = tf.extractfile(member)
                        if extracted is None:
                            continue
                        target_name = "model.int8.onnx" if bname.endswith(".onnx") else "tokens.txt"
                        tmp_out = asr_dir / f"{target_name}.tmp"
                        with open(tmp_out, "wb") as out_f:
                            shutil.copyfileobj(extracted, out_f)
                        os.replace(tmp_out, asr_dir / target_name)

    if not vad_path.is_file():
        _download_file(SILERO_VAD_URL, vad_path, timeout=180.0)

    return onnx_path, tokens_path, vad_path


def ensure_nllb_models(model_root: Path) -> Path:
    """Ensure NLLB-200 distilled 600M CTranslate2 int8 files exist on disk."""
    nllb_dir = model_root / "nllb"
    nllb_dir.mkdir(parents=True, exist_ok=True)
    for fname in NLLB_FILES:
        _download_file(f"{NLLB_HF_BASE}/{fname}", nllb_dir / fname, timeout=600.0)
    return nllb_dir


def decode_audio_bytes_to_f32_16k(raw_bytes: bytes, timeout: float = 90.0) -> np.ndarray:
    """Decode any audio container (m4a/mp4, webm/opus, ogg, mp3, wav) into 16kHz mono float32 [-1, 1]."""
    if not raw_bytes:
        raise ValueError("音频数据为空")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError("服务端缺少 ffmpeg 组件") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("音频解码超时") from exc

    if proc.returncode != 0 or not proc.stdout:
        err_tail = (proc.stderr or b"").decode("utf-8", errors="ignore").strip()[-180:]
        raise ValueError(f"无法解析音频格式: {err_tail or 'invalid audio'}")

    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return samples


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


class VoiceHubEngine:
    """Thread-safe ASR + Translation engine with mutual-exclusion RAM guard and idle unloading."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        idle_unload_sec: float | None = None,
        exclusive_models: bool | None = None,
        intra_threads: int = 2,
    ) -> None:
        env_dir = os.environ.get("VOICE_MODEL_DIR", "/opt/voice-hub/models")
        self.model_root = Path(model_dir or env_dir).expanduser().resolve()
        self.idle_unload_sec = (
            float(os.environ.get("VOICE_IDLE_UNLOAD_SEC", "180"))
            if idle_unload_sec is None
            else float(idle_unload_sec)
        )
        if exclusive_models is None:
            exclusive_models = os.environ.get("VOICE_EXCLUSIVE_MODELS", "true").strip().lower() not in (
                "0",
                "false",
                "no",
            )
        self.exclusive_models = bool(exclusive_models)
        self.intra_threads = max(1, int(intra_threads))

        self._lock = threading.Lock()
        self._asr_recognizer: Any = None
        self._vad_path: Path | None = None
        self._mt_translator: Any = None
        self._mt_sp: Any = None
        self._last_used_mono: float = 0.0
        self._closed = False

        if self.idle_unload_sec > 0:
            self._reaper = threading.Thread(target=self._reap_loop, daemon=True, name="voice-hub-reaper")
            self._reaper.start()

    @property
    def asr_loaded(self) -> bool:
        return self._asr_recognizer is not None

    @property
    def mt_loaded(self) -> bool:
        return self._mt_translator is not None

    def preload_all_to_disk(self) -> dict[str, str]:
        onnx_p, _, _ = ensure_asr_models(self.model_root)
        nllb_d = ensure_nllb_models(self.model_root)
        return {"asr": str(onnx_p), "nllb": str(nllb_d)}

    def _unload_asr_locked(self) -> None:
        if self._asr_recognizer is not None:
            self._asr_recognizer = None
            release_native_heap()

    def _unload_mt_locked(self) -> None:
        if self._mt_translator is not None or self._mt_sp is not None:
            self._mt_translator = None
            self._mt_sp = None
            release_native_heap()

    def unload_all(self) -> None:
        with self._lock:
            self._unload_asr_locked()
            self._unload_mt_locked()

    def close(self) -> None:
        self._closed = True
        self.unload_all()

    def _reap_loop(self) -> None:
        while not self._closed:
            time.sleep(15.0)
            if self._closed or self.idle_unload_sec <= 0:
                continue
            with self._lock:
                if (self._asr_recognizer is not None or self._mt_translator is not None) and (
                    time.monotonic() - self._last_used_mono >= self.idle_unload_sec
                ):
                    self._unload_asr_locked()
                    self._unload_mt_locked()

    def _ensure_asr_locked(self) -> tuple[Any, Path]:
        if self.exclusive_models and self._mt_translator is not None:
            self._unload_mt_locked()
        if self._asr_recognizer is None or self._vad_path is None:
            import sherpa_onnx  # type: ignore[import-untyped]

            onnx_path, tokens_path, vad_path = ensure_asr_models(self.model_root)
            self._asr_recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(onnx_path),
                tokens=str(tokens_path),
                num_threads=self.intra_threads,
                use_itn=True,
                language="zh",
                debug=False,
            )
            self._vad_path = vad_path
        self._last_used_mono = time.monotonic()
        return self._asr_recognizer, self._vad_path

    def _ensure_mt_locked(self) -> tuple[Any, Any]:
        if self.exclusive_models and self._asr_recognizer is not None:
            self._unload_asr_locked()
        if self._mt_translator is None or self._mt_sp is None:
            import ctranslate2  # type: ignore[import-untyped]
            import sentencepiece as spm  # type: ignore[import-untyped]

            nllb_dir = ensure_nllb_models(self.model_root)
            sp = spm.SentencePieceProcessor()
            sp.load(str(nllb_dir / "sentencepiece.bpe.model"))
            translator = ctranslate2.Translator(
                str(nllb_dir),
                device="cpu",
                compute_type="int8",
                inter_threads=1,
                intra_threads=self.intra_threads,
            )
            self._mt_sp = sp
            self._mt_translator = translator
        self._last_used_mono = time.monotonic()
        return self._mt_translator, self._mt_sp

    def _slice_speech_windows(self, samples: np.ndarray, vad_path: Path) -> list[tuple[int, int]]:
        """Slice 16kHz float32 audio into `(start_sample, end_sample)` speech windows <= 22s."""
        total = int(samples.shape[0])
        if total == 0:
            return []
        if total <= 16000 * 22:
            return [(0, total)]

        windows: list[tuple[int, int]] = []
        try:
            import sherpa_onnx  # type: ignore[import-untyped]

            vad_cfg = sherpa_onnx.VadModelConfig()
            vad_cfg.silero_vad.model = str(vad_path)
            vad_cfg.silero_vad.threshold = 0.45
            vad_cfg.silero_vad.min_silence_duration = 0.45
            vad_cfg.silero_vad.min_speech_duration = 0.2
            vad_cfg.silero_vad.max_speech_duration = 22.0
            vad_cfg.silero_vad.window_size = 512
            vad_cfg.sample_rate = 16000
            vad_cfg.num_threads = 1
            vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)
            step = 512
            idx = 0
            while idx + step <= total:
                vad.accept_waveform(samples[idx : idx + step].tolist())
                idx += step
                while not vad.empty():
                    seg = vad.front
                    s_idx = max(0, int(seg.start))
                    e_idx = min(total, s_idx + len(seg.samples))
                    if e_idx > s_idx:
                        windows.append((s_idx, e_idx))
                    vad.pop()
            if idx < total:
                padded = np.zeros(step, dtype=np.float32)
                padded[: total - idx] = samples[idx:total]
                vad.accept_waveform(padded.tolist())
            vad.flush()
            while not vad.empty():
                seg = vad.front
                s_idx = max(0, int(seg.start))
                e_idx = min(total, s_idx + len(seg.samples))
                if e_idx > s_idx:
                    windows.append((s_idx, e_idx))
                vad.pop()
        except Exception:
            windows = []

        if not windows:
            chunk = 16000 * 20
            for start in range(0, total, chunk):
                end = min(total, start + chunk)
                if float(np.max(np.abs(samples[start:end]))) >= 0.004:
                    windows.append((start, end))
        return windows

    def transcribe_audio_bytes(self, raw_bytes: bytes, *, lang: str = "zh") -> dict[str, Any]:
        t0 = time.perf_counter()
        samples = decode_audio_bytes_to_f32_16k(raw_bytes)
        duration_sec = float(samples.shape[0]) / 16000.0
        if duration_sec < 0.05:
            return {
                "ok": True,
                "text": "",
                "segments": [],
                "duration_sec": round(duration_sec, 2),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        with self._lock:
            recognizer, vad_path = self._ensure_asr_locked()
            windows = self._slice_speech_windows(samples, vad_path)
            segments: list[dict[str, Any]] = []
            for s_idx, e_idx in windows:
                clip = samples[s_idx:e_idx]
                if clip.shape[0] < 800:
                    continue
                stream = recognizer.create_stream()
                stream.accept_waveform(16000, clip.tolist())
                recognizer.decode_stream(stream)
                raw_txt = getattr(stream.result, "text", "") or ""
                clean_txt = _SENSEVOICE_TAG_RE.sub("", raw_txt).strip()
                if clean_txt:
                    segments.append(
                        {
                            "start": round(s_idx / 16000.0, 2),
                            "end": round(e_idx / 16000.0, 2),
                            "text": clean_txt,
                        }
                    )
            self._last_used_mono = time.monotonic()

        joined = "\n".join(seg["text"] for seg in segments).strip()
        return {
            "ok": True,
            "text": joined,
            "segments": segments,
            "duration_sec": round(duration_sec, 2),
            "language": lang or "zh",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def translate_text(
        self,
        text: str,
        *,
        target_lang: str,
        source_lang: str = "auto",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        tgt = (target_lang or "").strip().lower()
        if tgt not in SUPPORTED_LANGS:
            raise ValueError(f"不支持的目标语言: {target_lang}")

        clean_input = (text or "").replace("\r\n", "\n").replace("\r", "\n")
        if not clean_input.strip():
            return {
                "ok": True,
                "text": "",
                "source_lang": source_lang if source_lang in SUPPORTED_LANGS else "zh",
                "target_lang": tgt,
                "elapsed_ms": 0.0,
            }
        if len(clean_input) > 24000:
            raise ValueError("待翻译文本超出长度上限")

        src = (source_lang or "auto").strip().lower()
        if src == "auto" or src not in SUPPORTED_LANGS:
            src = detect_source_lang(clean_input, target_lang=tgt)

        if src == tgt:
            return {
                "ok": True,
                "text": clean_input.strip(),
                "source_lang": src,
                "target_lang": tgt,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        src_code = SUPPORTED_LANGS[src]
        tgt_code = SUPPORTED_LANGS[tgt]

        raw_lines = clean_input.split("\n")
        line_piece_map: list[list[int]] = []
        flat_sentences: list[str] = []
        for ln in raw_lines:
            stripped = ln.strip()
            if not stripped:
                line_piece_map.append([])
                continue
            pieces = split_long_line(stripped, max_chars=220)
            idxs: list[int] = []
            for p in pieces:
                idxs.append(len(flat_sentences))
                flat_sentences.append(p)
            line_piece_map.append(idxs)

        if not flat_sentences:
            return {
                "ok": True,
                "text": "",
                "source_lang": src,
                "target_lang": tgt,
                "elapsed_ms": 0.0,
            }

        with self._lock:
            translator, sp = self._ensure_mt_locked()
            tokenized = [[src_code, *sp.encode(sent, out_type=str), "</s>"] for sent in flat_sentences]
            translated_sentences: list[str] = []
            batch_size = 8
            for i in range(0, len(tokenized), batch_size):
                batch = tokenized[i : i + batch_size]
                prefixes = [[tgt_code] for _ in batch]
                results = translator.translate_batch(
                    batch,
                    target_prefix=prefixes,
                    beam_size=2,
                    max_decoding_length=384,
                    repetition_penalty=1.12,
                    no_repeat_ngram_size=4,
                )
                for res in results:
                    hyp = list(res.hypotheses[0]) if res.hypotheses else []
                    if hyp and hyp[0] == tgt_code:
                        hyp = hyp[1:]
                    if hyp and hyp[-1] == "</s>":
                        hyp = hyp[:-1]
                    translated_sentences.append(sp.decode(hyp).strip())
            self._last_used_mono = time.monotonic()

        joiner = " " if tgt == "en" else ""
        rebuilt_lines: list[str] = []
        for idxs in line_piece_map:
            if not idxs:
                rebuilt_lines.append("")
            else:
                rebuilt_lines.append(joiner.join(translated_sentences[k] for k in idxs if translated_sentences[k]))

        return {
            "ok": True,
            "text": "\n".join(rebuilt_lines).strip(),
            "source_lang": src,
            "target_lang": tgt,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
