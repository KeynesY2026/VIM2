from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SIMILARITY_THRESHOLD = 0.27
MIN_VERIFY_SECONDS = 0.55
MIN_ANCHOR_SECONDS = 0.80
MIN_ENROLL_SECONDS = 0.80


@dataclass(frozen=True, slots=True)
class SpeakerProfile:
    embedding: tuple[float, ...]
    mic_speech_rms: float
    mic_noise_rms: float
    enrolled_at: str

    def as_array(self) -> np.ndarray:
        arr = np.asarray(self.embedding, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-8 else arr


@dataclass(frozen=True, slots=True)
class SpeakerCheckResult:
    accepted: bool
    similarity: float | None
    source: str


@dataclass(frozen=True, slots=True)
class SpeakerMaskResult:
    samples: np.ndarray
    accepted: bool
    kept_ratio: float
    similarity: float | None
    source: str


class SpeakerProfileStore:
    """Atomic JSON persistence for the enrolled primary speaker voiceprint & mic levels."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.is_file()

    def load(self) -> SpeakerProfile | None:
        if not self._path.is_file():
            return None
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            embedding = tuple(float(v) for v in raw["embedding"])
            if not embedding:
                return None
            return SpeakerProfile(
                embedding=embedding,
                mic_speech_rms=float(raw.get("mic_speech_rms", 0.0)),
                mic_noise_rms=float(raw.get("mic_noise_rms", 0.0)),
                enrolled_at=str(raw.get("enrolled_at", "")),
            )
        except Exception as exc:
            logger.warning(
                "Failed to load speaker profile from %s: %s", self._path, exc
            )
            return None

    def save(self, profile: SpeakerProfile) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedding": [float(v) for v in profile.embedding],
            "mic_speech_rms": float(profile.mic_speech_rms),
            "mic_noise_rms": float(profile.mic_noise_rms),
            "enrolled_at": profile.enrolled_at,
        }
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self._path)

    def clear(self) -> None:
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass


class SpeakerGuard:
    """Primary-speaker voiceprint lock using sherpa-onnx SpeakerEmbeddingExtractor.

    In Public-Place Mode:
    - If a user profile is enrolled, rejects Pass-2 segments whose voiceprint
      similarity falls below `similarity_threshold`.
    - If no profile is enrolled (zero-config fallback), locks onto the first
      valid speech segment in the current recording session and filters out
      interjections from different speakers during pauses.
    - Gracefully disables itself if the ONNX speaker model is absent.
    """

    def __init__(
        self,
        *,
        model_path: Path | None,
        profile_store: SpeakerProfileStore | None = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        sherpa_module: Any | None = None,
        lazy: bool = False,
    ) -> None:
        self._model_path = model_path
        self._profile_store = profile_store
        self._similarity_threshold = similarity_threshold
        self._sherpa = sherpa_module
        self._extractor: Any | None = None
        self._enrolled_profile: SpeakerProfile | None = None
        self._enrolled_vec: np.ndarray | None = None
        self._session_anchor: np.ndarray | None = None
        self._lock = threading.RLock()

        if not lazy:
            self._load_extractor()
        self._load_profile()

    @property
    def is_available(self) -> bool:
        return self._extractor is not None or (
            self._model_path is not None and self._model_path.is_file()
        )

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._extractor is None:
                self._load_extractor()

    def unload(self) -> None:
        with self._lock:
            self._extractor = None
            self._session_anchor = None

    @property
    def has_enrolled_profile(self) -> bool:
        return self._enrolled_vec is not None

    @property
    def has_reference(self) -> bool:
        with self._lock:
            return (
                self._enrolled_vec is not None
                or self._session_anchor is not None
            )

    @property
    def similarity_threshold(self) -> float:
        return self._similarity_threshold

    def score_track(
        self, samples: np.ndarray, sample_rate: int = 16_000
    ) -> float | None:
        """Read-only cosine similarity against the enrolled or session anchor.

        Unlike verify_segment(), this never mutates _session_anchor and never
        returns a permissive default for short or silent tracks.
        """
        with self._lock:
            if self._extractor is None:
                self._load_extractor()
            if self._extractor is None:
                return None
            ref_vec = (
                self._enrolled_vec
                if self._enrolled_vec is not None
                else self._session_anchor
            )
            if ref_vec is None:
                return None
            pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
            if pcm.size / max(1, sample_rate) < MIN_VERIFY_SECONDS:
                return None
            rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
            if rms < 1e-4:
                return None
            vec = self._extract_embedding(pcm, sample_rate)
            if vec is None:
                return None
            return self._cosine_similarity(ref_vec, vec)

    @property
    def enrolled_profile(self) -> SpeakerProfile | None:
        return self._enrolled_profile

    def _load_extractor(self) -> None:
        path = self._model_path
        if path is None or not path.is_file():
            if path is not None:
                logger.info(
                    "Speaker embedding model not found at %s; speaker guard disabled",
                    path,
                )
            self._extractor = None
            return
        try:
            sherpa = self._sherpa
            if sherpa is None:
                import sherpa_onnx

                sherpa = sherpa_onnx
                self._sherpa = sherpa
            cfg = sherpa.SpeakerEmbeddingExtractorConfig(
                model=str(path),
                num_threads=1,
                provider="cpu",
            )
            self._extractor = sherpa.SpeakerEmbeddingExtractor(cfg)
            logger.info("Speaker embedding extractor loaded from %s", path)
        except Exception as exc:
            logger.warning(
                "Failed to load speaker embedding model at %s; speaker guard disabled: %s",
                path,
                exc,
            )
            self._extractor = None

    def _load_profile(self) -> None:
        if self._profile_store is None:
            return
        profile = self._profile_store.load()
        if profile is not None:
            self._enrolled_profile = profile
            self._enrolled_vec = profile.as_array()
            logger.info(
                "Enrolled speaker profile loaded (speech_rms=%.5f noise_rms=%.5f)",
                profile.mic_speech_rms,
                profile.mic_noise_rms,
            )

    def reset_session(self) -> None:
        with self._lock:
            self._session_anchor = None

    def clear_enrollment(self) -> None:
        with self._lock:
            self._enrolled_profile = None
            self._enrolled_vec = None
            self._session_anchor = None
            if self._profile_store is not None:
                self._profile_store.clear()

    def enroll(
        self, samples: np.ndarray, sample_rate: int = 16_000
    ) -> SpeakerProfile:
        with self._lock:
            if self._extractor is None:
                self._load_extractor()
            if self._extractor is None:
                raise RuntimeError(
                    "声纹模型未加载，请确认 .models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx 存在。"
                )
            pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
            duration = pcm.size / max(1, sample_rate)
            if duration < MIN_ENROLL_SECONDS:
                raise ValueError("录音时长太短，请至少说话 1 秒以上再完成声线校准。")

            speech_rms, noise_rms = self.measure_mic_levels(pcm, sample_rate)
            if speech_rms < 1e-4:
                raise ValueError("未检测到有效语音，请靠近麦克风说话后重试。")

            vec = self._extract_embedding(pcm, sample_rate)
            if vec is None:
                raise RuntimeError("无法提取有效声纹特征，请重新录制 5 秒校准语音。")

            profile = SpeakerProfile(
                embedding=tuple(float(v) for v in vec.tolist()),
                mic_speech_rms=speech_rms,
                mic_noise_rms=noise_rms,
                enrolled_at=datetime.now(timezone.utc).isoformat(),
            )
            self._enrolled_profile = profile
            self._enrolled_vec = vec
            if self._profile_store is not None:
                self._profile_store.save(profile)
            logger.info(
                "Speaker profile enrolled: dim=%d speech_rms=%.5f noise_rms=%.5f",
                vec.size,
                speech_rms,
                noise_rms,
            )
            return profile

    def verify_segment(
        self,
        samples: np.ndarray,
        sample_rate: int = 16_000,
        *,
        update_anchor: bool = True,
    ) -> SpeakerCheckResult:
        with self._lock:
            if self._extractor is None:
                return SpeakerCheckResult(True, None, "disabled")

            pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
            duration = pcm.size / max(1, sample_rate)
            if duration < MIN_VERIFY_SECONDS:
                return SpeakerCheckResult(True, None, "too_short")

            vec = self._extract_embedding(pcm, sample_rate)
            if vec is None:
                return SpeakerCheckResult(True, None, "unextractable")

            if self._enrolled_vec is not None:
                sim = self._cosine_similarity(self._enrolled_vec, vec)
                accepted = sim >= self._similarity_threshold
                return SpeakerCheckResult(
                    accepted=accepted,
                    similarity=sim,
                    source="enrolled_match" if accepted else "enrolled_rejected",
                )

            # Zero-config session anchor fallback when no profile is enrolled yet.
            if self._session_anchor is None:
                if update_anchor and duration >= MIN_ANCHOR_SECONDS:
                    self._session_anchor = vec
                    return SpeakerCheckResult(True, 1.0, "session_anchor_set")
                return SpeakerCheckResult(True, None, "awaiting_anchor")

            sim = self._cosine_similarity(self._session_anchor, vec)
            accepted = sim >= self._similarity_threshold
            if accepted and update_anchor:
                # Gently adapt the session anchor toward confirmed primary speech.
                blended = 0.85 * self._session_anchor + 0.15 * vec
                norm = float(np.linalg.norm(blended))
                if norm > 1e-8:
                    self._session_anchor = (blended / norm).astype(np.float32)
            return SpeakerCheckResult(
                accepted=accepted,
                similarity=sim,
                source="session_match" if accepted else "session_rejected",
            )

    def mask_non_primary_audio(
        self,
        samples: np.ndarray,
        sample_rate: int = 16_000,
        *,
        window_seconds: float = 1.0,
        hop_seconds: float = 0.4,
        guide_samples: np.ndarray | None = None,
    ) -> SpeakerMaskResult:
        """Mask out non-primary-speaker windows inside a longer mixed segment."""
        with self._lock:
            return self._mask_non_primary_audio_locked(
                samples,
                sample_rate,
                window_seconds=window_seconds,
                hop_seconds=hop_seconds,
                guide_samples=guide_samples,
            )

    def _mask_non_primary_audio_locked(
        self,
        samples: np.ndarray,
        sample_rate: int = 16_000,
        *,
        window_seconds: float = 1.0,
        hop_seconds: float = 0.4,
        guide_samples: np.ndarray | None = None,
    ) -> SpeakerMaskResult:
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        if self._extractor is None or pcm.size == 0:
            return SpeakerMaskResult(pcm, True, 1.0, None, "disabled")

        guide_pcm = pcm
        if guide_samples is not None:
            candidate_guide = np.asarray(guide_samples, dtype=np.float32).reshape(-1)
            if candidate_guide.size == pcm.size:
                guide_pcm = candidate_guide

        duration = pcm.size / max(1, sample_rate)
        if duration < 3.5:
            check = self.verify_segment(guide_pcm, sample_rate)
            if check.accepted:
                return SpeakerMaskResult(
                    pcm, True, 1.0, check.similarity, check.source
                )
            if duration < 1.8:
                return SpeakerMaskResult(
                    np.zeros_like(pcm),
                    False,
                    0.0,
                    check.similarity,
                    check.source,
                )

        # Ensure an anchor exists (enrolled profile or session anchor).
        ref_vec = self._enrolled_vec if self._enrolled_vec is not None else self._session_anchor
        if ref_vec is None:
            check = self.verify_segment(guide_pcm, sample_rate)
            if not check.accepted:
                return SpeakerMaskResult(
                    np.zeros_like(pcm), False, 0.0, check.similarity, check.source
                )
            return SpeakerMaskResult(pcm, True, 1.0, check.similarity, check.source)

        source_prefix = "enrolled" if self._enrolled_vec is not None else "session"
        win_frames = max(1, int(sample_rate * window_seconds))
        hop_frames = max(1, int(sample_rate * hop_seconds))

        starts = list(range(0, max(1, guide_pcm.size - win_frames + 1), hop_frames))
        last_start = max(0, guide_pcm.size - win_frames)
        if starts[-1] != last_start:
            starts.append(last_start)

        win_sims: list[float | None] = []
        win_rms: list[float] = []
        win_bounds: list[tuple[int, int]] = []
        for start in starts:
            end = min(guide_pcm.size, start + win_frames)
            win_bounds.append((start, end))
            seg = guide_pcm[start:end]
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
            win_rms.append(rms)
            if rms < 1e-4:
                win_sims.append(None)
                continue
            vec = self._extract_embedding(seg, sample_rate)
            if vec is None:
                win_sims.append(None)
                continue
            win_sims.append(self._cosine_similarity(ref_vec, vec))

        all_sims = [s for s in win_sims if s is not None]
        if not all_sims:
            return SpeakerMaskResult(pcm, True, 1.0, None, "unextractable")

        # Dual-threshold hysteresis: high-confidence seed windows (>= seed_th)
        # confirm primary speech, then grow by 1 adjacent step (>= extend_th).
        seed_th = self._similarity_threshold
        extend_th = max(0.22, seed_th - 0.04)
        win_keep = [
            (s is not None and s >= seed_th) for s in win_sims
        ]
        if not any(win_keep):
            return SpeakerMaskResult(
                np.zeros_like(pcm),
                False,
                0.0,
                max(all_sims),
                f"{source_prefix}_rejected",
            )
        # Preserve low-energy pause/transition windows between confirmed primary
        # windows so natural pauses in a single-speaker utterance are never
        # misclassified as bystander speech and spliced mid-word.
        primary_rms = [r for r, k in zip(win_rms, win_keep) if k]
        quiet_pause_ceiling = (
            float(np.median(primary_rms)) * 0.45 if primary_rms else 0.0
        )
        seeds = list(win_keep)
        for idx in range(len(win_keep)):
            if seeds[idx] or win_sims[idx] is None:
                continue
            left_seed = idx > 0 and seeds[idx - 1]
            right_seed = idx + 1 < len(seeds) and seeds[idx + 1]
            # 1-step boundary extension requires extend_th; low-energy pause
            # preservation is restricted strictly to interior pauses between two
            # confirmed primary seeds so distant boundary bystanders never leak.
            if (left_seed or right_seed) and win_sims[idx] >= extend_th:
                win_keep[idx] = True
            elif left_seed and right_seed and win_rms[idx] <= quiet_pause_ceiling:
                win_keep[idx] = True
            elif (
                idx == len(win_keep) - 1
                and left_seed
                and win_sims[idx] >= 0.15
            ):
                # Final window often mixes trailing silence with the last 1-3 syllables.
                win_keep[idx] = True

        keep_votes = np.zeros(pcm.size, dtype=np.float32)
        total_votes = np.zeros(pcm.size, dtype=np.float32)
        kept_sims: list[float] = []
        for (start, end), sim, kept in zip(win_bounds, win_sims, win_keep):
            total_votes[start:end] += 1.0
            if kept:
                keep_votes[start:end] += 1.0
                if sim is not None:
                    kept_sims.append(sim)

        # Use majority vote across overlapping windows so a single boundary window
        # overlapping 0.4s of primary speech does not pull in 0.6s of bystander bleed.
        raw_mask = (
            (keep_votes * 2.0 >= total_votes) & (keep_votes > 0.0)
        ).astype(np.float32)
        if float(np.sum(raw_mask)) == 0.0:
            raw_mask = (keep_votes > 0.0).astype(np.float32)
        kept_samples = float(np.sum(raw_mask))
        kept_seconds = kept_samples / max(1, sample_rate)
        if kept_seconds < 0.35:
            return SpeakerMaskResult(
                np.zeros_like(pcm),
                False,
                0.0,
                max(all_sims),
                f"{source_prefix}_rejected",
            )
        kept_ratio = kept_samples / pcm.size
        mean_kept_sim = float(np.mean(kept_sims))

        if kept_ratio >= 0.999:
            return SpeakerMaskResult(
                pcm, True, 1.0, mean_kept_sim, f"{source_prefix}_match"
            )

        # Dilate each kept primary-speaker island by +-0.15s so opening/closing
        # syllables are never clipped, then compact islands with a short 0.20s
        # silence bridge instead of leaving multi-second dead-zero gaps that
        # cause Fun-ASR-Nano to emit EOS early and drop later speech.
        pad = int(sample_rate * 0.15)
        bridge = np.zeros(int(sample_rate * 0.20), dtype=np.float32)
        fade = max(1, int(sample_rate * 0.025))

        islands: list[tuple[int, int]] = []
        active_indices = np.flatnonzero(raw_mask > 0.0)
        if active_indices.size > 0:
            splits = np.where(np.diff(active_indices) > 1)[0] + 1
            for group in np.split(active_indices, splits):
                seg_s = max(0, int(group[0]) - pad)
                seg_e = min(pcm.size, int(group[-1]) + 1 + pad)
                if islands and seg_s <= islands[-1][1] + int(sample_rate * 0.25):
                    islands[-1] = (islands[-1][0], max(islands[-1][1], seg_e))
                else:
                    islands.append((seg_s, seg_e))

        pieces: list[np.ndarray] = []
        for idx, (seg_s, seg_e) in enumerate(islands):
            clip = pcm[seg_s:seg_e].copy()
            f = min(fade, clip.size // 4)
            if f > 1:
                ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
                clip[:f] *= ramp
                clip[-f:] *= ramp[::-1]
            if idx > 0:
                pieces.append(bridge)
            pieces.append(clip)

        filtered = (
            np.concatenate(pieces).astype(np.float32)
            if pieces
            else np.empty(0, dtype=np.float32)
        )
        return SpeakerMaskResult(
            filtered, True, kept_ratio, mean_kept_sim, f"{source_prefix}_masked"
        )

    def _extract_embedding(
        self, pcm: np.ndarray, sample_rate: int
    ) -> np.ndarray | None:
        if self._extractor is None or pcm.size == 0:
            return None
        try:
            stream = self._extractor.create_stream()
            stream.accept_waveform(sample_rate=sample_rate, waveform=pcm)
            stream.input_finished()
            if not self._extractor.is_ready(stream):
                return None
            raw = np.asarray(self._extractor.compute(stream), dtype=np.float32)
            norm = float(np.linalg.norm(raw))
            if norm <= 1e-8 or not np.all(np.isfinite(raw)):
                return None
            return (raw / norm).astype(np.float32)
        except Exception as exc:
            logger.warning("Speaker embedding extraction failed: %s", exc)
            return None

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-8:
            return 0.0
        return float(np.dot(a, b) / denom)

    @staticmethod
    def measure_mic_levels(
        pcm: np.ndarray, sample_rate: int = 16_000
    ) -> tuple[float, float]:
        """Return (speech_rms_p75, noise_rms_p15) over 20ms frames."""
        win = max(1, int(sample_rate * 0.02))
        n = pcm.size // win
        if n == 0:
            rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) if pcm.size else 0.0
            return rms, rms
        frames = pcm[: n * win].reshape(n, win).astype(np.float64)
        rms_vals = np.sqrt(np.mean(frames * frames, axis=1))
        noise_rms = float(np.percentile(rms_vals, 15))
        speech_rms = float(np.percentile(rms_vals, 75))
        return speech_rms, noise_rms
