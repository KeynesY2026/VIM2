from __future__ import annotations

import gc
import logging
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_ALIGN_STEP = 2048
_ALIGN_TAIL = 8
_MAX_CHUNK_SECONDS = 30.0
_CHUNK_WINDOW_SECONDS = 3.0
_CHUNK_OVERLAP_SECONDS = 0.5
_LOW_VRAM_THRESHOLD_BYTES = 6 * 1024 * 1024 * 1024
_LOW_VRAM_ORT_LIMIT_BYTES = 1280 * 1024 * 1024


class MossFormerGpuSeparator:
    """Lazy-loaded GPU-only 2-speaker speech separator (MossFormer2_SS_16K ONNX).

    Design invariants:
    - Never loads on CPU-only machines or when Public-Place Mode is OFF.
    - Strictly requires CUDAExecutionProvider; refuses to fall back to slow CPU
      ONNX execution (~1.9x RTF) so callers gracefully fall back to lightweight
      time-domain SpeakerGuard masking instead.
    - Immediately frees VRAM via unload() when Public-Place Mode is disabled,
      model switches, or the application exits.
    """

    def __init__(
        self,
        model_path: Path | None,
        *,
        ort_module: Any | None = None,
    ) -> None:
        self._model_path = model_path
        self._ort = ort_module
        self._session: Any | None = None
        self._input_name: str = "mix"
        self._single_stacked_output: bool = True
        self._load_failed: bool = False
        self._last_error: str | None = None
        self._missing_ort_gpu: bool = False
        self._lock = threading.Lock()

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def unavailable_reason(self) -> str | None:
        if self._model_path is None or not self._model_path.is_file():
            return "缺少模型"
        if self._missing_ort_gpu:
            return "缺少 onnxruntime-gpu"
        if self._session is None:
            try:
                ort = self._ort
                if ort is None:
                    import onnxruntime as ort

                    self._ort = ort
                if "CUDAExecutionProvider" not in ort.get_available_providers():
                    self._missing_ort_gpu = True
                    return "缺少 onnxruntime-gpu"
            except ImportError:
                self._missing_ort_gpu = True
                return "缺少 onnxruntime-gpu"
            except Exception:
                return "CUDA 加载失败"
        if self._load_failed:
            return "CUDA 加载失败"
        return None

    @property
    def is_available(self) -> bool:
        return self.unavailable_reason is None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def ensure_loaded(self, *, retry: bool = False) -> bool:
        with self._lock:
            if retry:
                self._load_failed = False
                self._missing_ort_gpu = False
                self._last_error = None
            return self._ensure_loaded_locked()

    def _ensure_loaded_locked(self) -> bool:
        if self._session is not None:
            return True
        if self._load_failed or self._missing_ort_gpu:
            return False
        if self._model_path is None or not self._model_path.is_file():
            self._last_error = "缺少强力分离模型文件 mossformer2_ss_16k.onnx"
            return False

        try:
            # Import torch first when installed so CUDA 12.8 / cuDNN 9 DLLs from
            # torch/lib are already loaded into the process before ORT initializes.
            try:
                import torch  # noqa: F401
            except ImportError:
                pass

            ort = self._ort
            if ort is None:
                import onnxruntime as ort

                self._ort = ort

            available = ort.get_available_providers()
            if "CUDAExecutionProvider" not in available:
                self._last_error = (
                    "未检测到 onnxruntime-gpu 的 CUDAExecutionProvider"
                    "（请安装 onnxruntime-gpu==1.26.0）"
                )
                logger.info(
                    "CUDAExecutionProvider unavailable for MossFormer2 (%s); "
                    "disabling GPU speech separation",
                    available,
                )
                self._missing_ort_gpu = True
                return False

            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls(directory="")
                except Exception:
                    pass

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            # Dynamic-length audio chunks fragment ORT's static mem pattern cache.
            opts.enable_mem_pattern = False
            cuda_options: dict[str, Any] = {
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            }
            try:
                import torch

                if torch.cuda.is_available():
                    _free, total_vram = torch.cuda.mem_get_info()
                    if total_vram <= _LOW_VRAM_THRESHOLD_BYTES:
                        cuda_options["gpu_mem_limit"] = _LOW_VRAM_ORT_LIMIT_BYTES
            except Exception:
                pass
            sess = ort.InferenceSession(
                str(self._model_path),
                sess_options=opts,
                providers=[("CUDAExecutionProvider", cuda_options)],
            )
            if "CUDAExecutionProvider" not in sess.get_providers():
                self._last_error = "MossFormer2 未能挂载到 CUDAExecutionProvider"
                logger.warning(
                    "MossFormer2 did not attach to CUDAExecutionProvider; disabling"
                )
                self._load_failed = True
                return False

            self._input_name = sess.get_inputs()[0].name
            self._single_stacked_output = len(sess.get_outputs()) == 1
            self._session = sess
            self._last_error = None
            logger.info(
                "MossFormer2 GPU separator loaded on CUDA from %s (input=%s stacked=%s)",
                self._model_path,
                self._input_name,
                self._single_stacked_output,
            )
            return True
        except ImportError:
            self._last_error = "缺少 onnxruntime-gpu==1.26.0 依赖"
            self._missing_ort_gpu = True
            self._session = None
            return False
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning(
                "Failed to load MossFormer2 GPU separator from %s; "
                "falling back to lightweight speaker guard: %s",
                self._model_path,
                exc,
            )
            self._session = None
            self._load_failed = True
            return False

    def unload(self) -> None:
        with self._lock:
            self._load_failed = False
            self._last_error = None
            if self._session is None:
                return
            self._session = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("MossFormer2 GPU separator unloaded and VRAM released")

    def separate(
        self,
        samples: np.ndarray,
        sample_rate: int = 16_000,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Separate 16kHz mono float32 mixture into two equal-length tracks.

        Audio longer than 3.0s is processed in overlapping 3.0s chunks (0.5s
        overlap with correlation-based permutation alignment and crossfade) to
        cap peak CUDA activation VRAM so 4GB GPUs stay clear of WDDM paging.
        """
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        if pcm.size == 0 or sample_rate != 16_000:
            return None
        if pcm.size > int(sample_rate * _MAX_CHUNK_SECONDS):
            return None

        with self._lock:
            if not self._ensure_loaded_locked() or self._session is None:
                return None
            chunk_frames = int(sample_rate * _CHUNK_WINDOW_SECONDS)
            if pcm.size <= chunk_frames:
                pair = self._run_single_chunk_locked(pcm, sample_rate)
            else:
                pair = self._run_chunked_locked(pcm, sample_rate)
            if pair is None:
                return None

        rms_in = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
        return (
            self._renormalize_track(pair[0], rms_in),
            self._renormalize_track(pair[1], rms_in),
        )

    def _run_single_chunk_locked(
        self, pcm: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        assert self._session is not None
        orig_len = pcm.size
        padded = self._pad_for_mossformer(pcm)
        try:
            outputs = self._session.run(
                None, {self._input_name: padded[np.newaxis, :]}
            )
        except Exception as exc:
            logger.warning(
                "MossFormer2 CUDA separation failed (len=%.2fs); "
                "falling back to lightweight speaker guard: %s",
                orig_len / sample_rate,
                exc,
            )
            return None

        if self._single_stacked_output:
            stacked = np.asarray(outputs[0], dtype=np.float32)
            spk0 = stacked[0, 0, :orig_len].copy()
            spk1 = stacked[0, 1, :orig_len].copy()
        else:
            spk0 = np.asarray(outputs[0], dtype=np.float32).reshape(-1)[:orig_len].copy()
            spk1 = np.asarray(outputs[1], dtype=np.float32).reshape(-1)[:orig_len].copy()
        return spk0, spk1

    def _run_chunked_locked(
        self, pcm: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        n = pcm.size
        win = int(sample_rate * _CHUNK_WINDOW_SECONDS)
        overlap = int(sample_rate * _CHUNK_OVERLAP_SECONDS)
        step = max(1, win - overlap)

        out0 = np.zeros(n, dtype=np.float32)
        out1 = np.zeros(n, dtype=np.float32)
        starts = list(range(0, max(1, n - win + 1), step))
        last_start = max(0, n - win)
        if starts[-1] != last_start:
            starts.append(last_start)

        prev_end = 0
        for idx, start in enumerate(starts):
            end = min(n, start + win)
            pair = self._run_single_chunk_locked(pcm[start:end], sample_rate)
            if pair is None:
                return None
            c0, c1 = pair
            if idx == 0:
                out0[start:end] = c0
                out1[start:end] = c1
                prev_end = end
                continue

            ov_len = max(0, prev_end - start)
            if ov_len > 0:
                prev0 = out0[start:prev_end].astype(np.float64)
                prev1 = out1[start:prev_end].astype(np.float64)
                head0 = c0[:ov_len].astype(np.float64)
                head1 = c1[:ov_len].astype(np.float64)
                direct = float(np.dot(prev0, head0) + np.dot(prev1, head1))
                swapped = float(np.dot(prev0, head1) + np.dot(prev1, head0))
                if swapped > direct:
                    c0, c1 = c1, c0
                fade_in = np.linspace(0.0, 1.0, ov_len, dtype=np.float32)
                fade_out = 1.0 - fade_in
                out0[start:prev_end] = out0[start:prev_end] * fade_out + c0[:ov_len] * fade_in
                out1[start:prev_end] = out1[start:prev_end] * fade_out + c1[:ov_len] * fade_in
            if end > prev_end:
                out0[prev_end:end] = c0[ov_len:]
                out1[prev_end:end] = c1[ov_len:]
                prev_end = end

        return out0, out1

    @staticmethod
    def _pad_for_mossformer(pcm: np.ndarray) -> np.ndarray:
        """Pad to T = 2048 * k + 8 as required by MossFormer2_SS_16K ONNX."""
        n = pcm.size
        if n <= _ALIGN_TAIL:
            target = _ALIGN_STEP + _ALIGN_TAIL
        else:
            k = math.ceil((n - _ALIGN_TAIL) / _ALIGN_STEP)
            target = k * _ALIGN_STEP + _ALIGN_TAIL
        if target == n:
            return pcm.astype(np.float32, copy=False)
        padded = np.zeros(target, dtype=np.float32)
        padded[:n] = pcm
        return padded

    @staticmethod
    def _renormalize_track(track: np.ndarray, target_rms: float) -> np.ndarray:
        cleaned = np.nan_to_num(track, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        rms = float(np.sqrt(np.mean(cleaned.astype(np.float64) ** 2)))
        if rms < 1e-6 or target_rms < 1e-6:
            return cleaned
        scale = min(4.0, target_rms / rms)
        return np.clip(cleaned * scale, -0.95, 0.95).astype(np.float32)
