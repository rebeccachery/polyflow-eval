"""Speech recognition backends: the code that actually runs a model.

Every backend takes a batch of clips (16 kHz mono WAV files) and returns one
transcript per clip. ``polyflow-eval transcribe`` runs a backend over a
dataset and saves the transcripts; ``polyflow-eval evaluate --model
precomputed`` scores them. Keeping the two apart means a model can run on
another machine (Colab) and be scored on this one.

Backends (all need ``pip install -e ".[asr-models]"``):

- ``whisper``: any Whisper checkpoint; language forced to Haitian Creole.
- ``mms``: Meta's MMS-1b-all with its Haitian Creole adapter (``hat``).
- ``qwen3-asr``: Qwen3-ASR checkpoints such as ``jsbeaudry/Oswald-ASR-0.6-V2``,
  prompted the way their model card shows.
- ``omniasr-ctc``, ``omniasr-llm``: Meta's Omnilingual ASR, from the
  Transformers-format checkpoints (``hf-audio/omniasr-*-v2``). The CTC models
  take no language hint; the LLM models are told the language is Haitian Creole.

The real model code paths need the model weights, so they are exercised by
the Colab smoke run, not by the unit tests (which use a fake backend).
"""

from __future__ import annotations

import math
import platform
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Generous cap on generated tokens per second of audio, to stop runaway
# repetition without cutting off real speech.
TOKENS_PER_SECOND = 15
TOKENS_BASE = 20
WHISPER_MAX_NEW_TOKENS = 440  # Whisper's decoder holds 448 positions


@dataclass(frozen=True)
class Clip:
    task_id: str
    path: Path
    duration_seconds: float


def max_new_tokens(clips: list[Clip], ceiling: Optional[int] = None) -> int:
    longest = max((c.duration_seconds for c in clips), default=0.0)
    cap = TOKENS_BASE + math.ceil(TOKENS_PER_SECOND * longest)
    return min(cap, ceiling) if ceiling else cap


def load_audio(path: Path):
    """16-bit mono WAV -> float32 numpy array in [-1, 1]."""
    import numpy as np

    with wave.open(str(path), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getsampwidth() != 2 or reader.getframerate() != 16000:
            raise ValueError(f"{path.name} is not 16 kHz mono 16-bit WAV; run it through ingest-asr")
        data = reader.readframes(reader.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_revision(model_id: str, revision: Optional[str]) -> Optional[str]:
    """The commit hash a revision points to, or None if the Hub cannot be reached."""
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_id, revision=revision).sha
    except Exception:  # offline, private, or no huggingface_hub: record what was asked for
        return None


def hardware_info(device: str, gpu_count: int = 1) -> dict:
    info = {"device": device, "machine": platform.machine(), "platform": platform.platform()}
    try:
        import torch

        info["torch"] = torch.__version__
        if device == "cuda" and torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            info["gpu"] = name if gpu_count == 1 else f"{gpu_count}x {name}"
    except ImportError:
        pass
    return info


class ASRBackend(ABC):
    kind = "backend"
    gpu_count = 1  # GPUs the loaded model is spread over

    def __init__(self, model_id: str, revision: Optional[str] = None, device: str = "auto",
                 batch_size: int = 1, num_beams: int = 1) -> None:
        if batch_size < 1 or num_beams < 1:
            raise ValueError("batch_size and num_beams must be at least 1")
        self.model_id, self.revision = model_id, revision
        self.requested_device, self.batch_size, self.num_beams = device, batch_size, num_beams
        self.device: Optional[str] = None

    def settings(self) -> dict:
        """Everything that changes the transcripts (identity for resuming and run IDs)."""
        return {
            "backend": self.kind, "model_id": self.model_id, "revision": self.revision,
            "batch_size": self.batch_size, "num_beams": self.num_beams,
            "max_new_tokens_rule": f"{TOKENS_BASE} + {TOKENS_PER_SECOND} per second of the longest clip",
        }

    @abstractmethod
    def load(self) -> None:
        """Download/load the weights. Timed separately from transcription."""

    @abstractmethod
    def transcribe(self, clips: list[Clip]) -> list[str]:
        """One transcript per clip, in order."""

    def library_versions(self) -> dict:
        versions = {}
        for name in ("transformers", "torch", "huggingface_hub", "accelerate"):
            try:
                versions[name] = __import__(name).__version__
            except ImportError:
                pass
        return versions


def _transformers():
    try:
        import torch  # noqa: F401
        import transformers
    except ImportError as exc:
        raise ImportError('running models needs: pip install -e ".[asr-models]"') from exc
    return transformers


class WhisperBackend(ASRBackend):
    kind = "whisper"
    language = "ht"

    def load(self) -> None:
        tf = _transformers()
        import torch

        self.device = pick_device(self.requested_device)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = tf.WhisperProcessor.from_pretrained(self.model_id, revision=self.revision)
        self.model = tf.WhisperForConditionalGeneration.from_pretrained(
            self.model_id, revision=self.revision, dtype=self.dtype
        ).to(self.device)
        self.model.eval()

    def settings(self) -> dict:
        return {**super().settings(), "language": self.language, "task": "transcribe"}

    def transcribe(self, clips: list[Clip]) -> list[str]:
        import torch

        audio = [load_audio(c.path) for c in clips]
        features = self.processor.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        with torch.inference_mode():
            ids = self.model.generate(
                features.input_features.to(self.device, self.dtype),
                attention_mask=features.attention_mask.to(self.device),
                language=self.language,
                task="transcribe",
                num_beams=self.num_beams,
                max_new_tokens=max_new_tokens(clips, WHISPER_MAX_NEW_TOKENS),
            )
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]


class MMSBackend(ASRBackend):
    kind = "mms"
    target_lang = "hat"

    def load(self) -> None:
        tf = _transformers()
        self.device = pick_device(self.requested_device)
        self.processor = tf.AutoProcessor.from_pretrained(
            self.model_id, revision=self.revision, target_lang=self.target_lang
        )
        self.model = tf.Wav2Vec2ForCTC.from_pretrained(
            self.model_id, revision=self.revision, target_lang=self.target_lang, ignore_mismatched_sizes=True
        ).to(self.device)
        self.model.eval()

    def settings(self) -> dict:
        base = super().settings()
        base.pop("max_new_tokens_rule")  # CTC: one output per frame, no generation
        return {**base, "target_lang": self.target_lang, "decoding": "greedy CTC"}

    def transcribe(self, clips: list[Clip]) -> list[str]:
        import torch

        audio = [load_audio(c.path) for c in clips]
        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        return [t.strip() for t in self.processor.batch_decode(torch.argmax(logits, dim=-1))]


class Qwen3ASRBackend(ASRBackend):
    """Follows the usage section of jsbeaudry/Oswald-ASR-0.6-V2's model card."""

    kind = "qwen3-asr"
    prompt = "language Haitian Creole<asr_text>"

    def load(self) -> None:
        tf = _transformers()
        if not hasattr(tf, "Qwen3ASRForConditionalGeneration"):
            raise ImportError("Qwen3-ASR needs transformers>=5.13 (see the model card)")
        self.device = pick_device(self.requested_device)
        self.processor = tf.AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        self.model = tf.Qwen3ASRForConditionalGeneration.from_pretrained(
            self.model_id, revision=self.revision, device_map=self.device
        )
        self.model.eval()

    def settings(self) -> dict:
        return {**super().settings(), "prompt": self.prompt}

    def transcribe(self, clips: list[Clip]) -> list[str]:
        import torch

        out = []
        for clip in clips:  # the model card shows one conversation at a time
            conversation = [[
                {"role": "user", "content": [{"type": "audio", "path": str(clip.path)}]},
                {"role": "assistant", "content": [{"type": "text", "text": self.prompt}]},
            ]]
            inputs = self.processor.apply_chat_template(
                conversation, tokenize=True, return_dict=True, continue_final_message=True,
            ).to(self.model.device, self.model.dtype)
            with torch.inference_mode():
                ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens([clip]), num_beams=self.num_beams)
            new_tokens = ids[:, inputs["input_ids"].shape[1]:]
            out.append(self.processor.decode(new_tokens, return_format="transcription_only")[0].strip())
        return out


def _omniasr_transformers(class_name: str):
    tf = _transformers()
    if not hasattr(tf, class_name):
        raise ImportError(f"Omnilingual ASR needs transformers>=5.24 (installed: {tf.__version__})")
    return tf


class OmniASRCTCBackend(ASRBackend):
    """Omnilingual ASR, CTC variant. Run in float32, as MMS is."""

    kind = "omniasr-ctc"

    def load(self) -> None:
        tf = _omniasr_transformers("OmniASRForCTC")
        import torch

        self.device = pick_device(self.requested_device)
        self.processor = tf.AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        self.model = tf.OmniASRForCTC.from_pretrained(
            self.model_id, revision=self.revision, dtype=torch.float32
        ).to(self.device)
        self.model.eval()

    def settings(self) -> dict:
        base = super().settings()
        base.pop("max_new_tokens_rule")  # CTC: one output per frame, no generation
        return {**base, "language": None, "decoding": "greedy CTC", "precision": "float32"}

    def transcribe(self, clips: list[Clip]) -> list[str]:
        audio = [load_audio(c.path) for c in clips]
        inputs = self.processor(audio, sampling_rate=16000).to(self.device)
        ids = self.model.generate(**inputs)
        return [t.strip() for t in self.processor.decode(ids, skip_special_tokens=True)]


class OmniASRLLMBackend(ASRBackend):
    """Omnilingual ASR, LLM variant, with the language set to Haitian Creole.

    On CUDA the weights are spread over the visible GPUs, so a model too big for
    one free GPU can run on two. Spilling onto the CPU or disk is refused: it
    would run, but far too slowly, and the recorded hardware would be wrong.
    """

    kind = "omniasr-llm"
    language = "ht"

    def load(self) -> None:
        tf = _omniasr_transformers("OmniASRForConditionalGeneration")
        import torch

        self.device = pick_device(self.requested_device)
        self.processor = tf.AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        load = tf.OmniASRForConditionalGeneration.from_pretrained
        if self.device == "cuda":
            self.model = load(self.model_id, revision=self.revision, dtype=torch.float16, device_map="auto")
            self.gpu_count = self._gpus_used(self.model.hf_device_map)
        else:
            self.model = load(self.model_id, revision=self.revision, dtype=torch.float32).to(self.device)
        self.model.eval()

    @staticmethod
    def _gpus_used(device_map: dict) -> int:
        places = {str(p) for p in device_map.values()}
        if places & {"cpu", "disk"}:
            raise ValueError("the model does not fit on the available GPU memory; use a larger GPU or two GPUs")
        return len(places)

    def settings(self) -> dict:
        return {**super().settings(), "language": self.language, "precision": "float16 on cuda, else float32"}

    def transcribe(self, clips: list[Clip]) -> list[str]:
        import torch

        audio = [load_audio(c.path) for c in clips]
        inputs = self.processor.apply_transcription_request(
            audio, language=[self.language] * len(clips), return_tensors="pt"
        ).to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            ids = self.model.generate(
                **inputs, do_sample=False, num_beams=self.num_beams, max_new_tokens=max_new_tokens(clips)
            )
        new_tokens = ids[:, inputs["input_ids"].shape[1]:]
        return [t.strip() for t in self.processor.decode(new_tokens, skip_special_tokens=True)]


BACKENDS: dict[str, type[ASRBackend]] = {
    WhisperBackend.kind: WhisperBackend,
    MMSBackend.kind: MMSBackend,
    Qwen3ASRBackend.kind: Qwen3ASRBackend,
    OmniASRCTCBackend.kind: OmniASRCTCBackend,
    OmniASRLLMBackend.kind: OmniASRLLMBackend,
}
