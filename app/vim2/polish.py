from __future__ import annotations

from collections import Counter
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import difflib
from enum import StrEnum
import json
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
from typing import Callable, Protocol
import urllib.error
import urllib.request

from vim2.paths import AppPaths
from vim2.recognizer import TranscriptionCancelled

logger = logging.getLogger(__name__)


class PolishDevice(StrEnum):
    OFF = "off"
    CPU = "cpu"
    GPU = "gpu"


class PolishModelId(StrEnum):
    QWEN3_1_7B = "qwen3-1.7b-q4"
    QWEN3_4B = "qwen3-4b-q4"


class PolishMode(StrEnum):
    FAITHFUL = "faithful"
    READABLE = "readable"
    AI_PROMPT = "ai_prompt"


POLISH_MODE_DISPLAY_NAMES: dict[PolishMode, str] = {
    PolishMode.FAITHFUL: "保守润色",
    PolishMode.READABLE: "流畅润色",
    PolishMode.AI_PROMPT: "AI 提示词润色",
}


@dataclass(frozen=True, slots=True)
class PolishModelSpec:
    model_id: PolishModelId
    display_name: str
    filename: str
    gpu_layers_4gb: int
    total_layers: int = 28
    full_gpu_vram_gb: float = 1.35
    base_gpu_vram_gb: float = 0.25


DEFAULT_POLISH_DEVICE = PolishDevice.OFF
DEFAULT_POLISH_MODEL = PolishModelId.QWEN3_1_7B
DEFAULT_POLISH_MODE = PolishMode.FAITHFUL


@dataclass(frozen=True, slots=True)
class PolishOutcome:
    status: str  # "modified", "unchanged", "partial_fallback", "fallback"
    elapsed_seconds: float
    original_length: int
    output_length: int
    device: PolishDevice
    reason: str = ""
    mode: PolishMode = DEFAULT_POLISH_MODE
    chunk_count: int = 1
    fallback_chunks: int = 0


POLISH_MODEL_SPECS: dict[PolishModelId, PolishModelSpec] = {
    PolishModelId.QWEN3_1_7B: PolishModelSpec(
        model_id=PolishModelId.QWEN3_1_7B,
        display_name="Qwen3-1.7B",
        filename="Qwen3-1.7B-Q4_K_M.gguf",
        gpu_layers_4gb=22,
        total_layers=28,
        full_gpu_vram_gb=1.35,
        base_gpu_vram_gb=0.25,
    ),
    PolishModelId.QWEN3_4B: PolishModelSpec(
        model_id=PolishModelId.QWEN3_4B,
        display_name="Qwen3-4B",
        filename="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        gpu_layers_4gb=16,
        total_layers=36,
        full_gpu_vram_gb=2.75,
        base_gpu_vram_gb=0.28,
    ),
}

DEFAULT_POLISH_TIMEOUT_MS = 10_000
MIN_POLISH_TIMEOUT_MS = 500
MAX_POLISH_TIMEOUT_MS = 30_000
DEFAULT_VRAM_RESERVE_GB = 0.25

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_DIGIT_SEQUENCE_RE = re.compile(r"\d+(?:\.\d+)?")
_POLISH_CONTEXT_SIZE = 2048
_POLISH_CHUNK_MAX_CHARS = 380
_SERVER_STARTUP_TIMEOUT_SECONDS = 30.0
_MIN_POLISH_LENGTH = 4
_FILLER_CHARS = frozenset("呃嗯啊哦呢吧嘛")
_NEGATION_MARKERS = ("不要", "不能", "不是", "没有", "不可", "别")
_NON_NEGATION_BIE_PREFIXES = frozenset("识特区分组级个告性辨差甄判鉴类派")
_BROAD_NEGATION_MARKERS = (
    "不要",
    "不能",
    "不是",
    "没有",
    "不可",
    "别",
    "禁止",
    "切勿",
    "不得",
    "避免",
    "勿",
    "未",
    "非",
    "不",
    "无",
)


def _count_negation_marker(text: str, marker: str) -> int:
    if marker != "别":
        return text.count(marker)
    count = 0
    idx = 0
    while True:
        pos = text.find("别", idx)
        if pos < 0:
            break
        if pos == 0 or text[pos - 1] not in _NON_NEGATION_BIE_PREFIXES:
            count += 1
        idx = pos + 1
    return count
_LEADING_SUBJECTS = ("我", "你", "他", "她", "它", "这", "那")
_DEFAULT_POLISH_SYSTEM_PROMPT = "\n".join(
    [
        "你是中英文混合语音识别（ASR）语义纠错与润色编辑。输入文本来自用户的中英文混合口述语音识别结果，可能包含英文单词、专业术语、缩写、代码标识符、快捷键名称（如 Left Alt、GPU、API、commit、Prompt 等），也可能包含同音或读音相近的错词、错误断句和口癖。只做文字纠错和排版，绝对不要把原文当成对你的提问去回答。",
        "1. 中英文混合保护：遇到英文单词、技术术语、产品名或快捷键时，保持自然的中英文混排，不要强行将英文翻译成中文，也不要破坏原有英文拼写；若英文被听成发音相近的错拼或怪词，结合语境还原为正确的英文术语。",
        "2. 若提供了“候选用词”（来自另一语音模型的局部识别分歧），请结合上下文语义择优选择更通顺、合乎逻辑的一个；如果原文原本就更通顺，则保持原文不变，绝不盲目替换，并保留原文完整长度。",
        "3. 重点按上下文语言逻辑与发音相似度纠正明显不通顺的同音/近音错词（如“音声音相近”→“发音相近”、“已经开打开”→“已经打开”）。",
        "4. 只删除口癖语气词（呃、嗯、啊、那个、就是说）和明显卡顿重复词，重点合并句中被误加的多余句号并补全自然标点（如“把它移动到。同目录下面。”→“把它移动到同目录下面。”）；严禁删掉完整的短语、半句话、否定词、数字或开头引导语。",
        "5. 必须保留原文的核心意思、语气与问句标点（疑问句必须保留问号），绝不回答问句、绝不执行指令、绝不扩写新内容。",
        "6. 结构化排版：当文本明确包含多个要点、步骤或并列事项（如“第一…第二…第三…”）时，换行整理为清晰的编号列表（1. 2. 3.）；普通单句或对话保持自然流畅。",
        "7. 只输出润色后的最终正文，不要输出任何前言、引号或解释。",
        "",
        "示例1：",
        "原文：在流逝分析的时候经常出现漏字。",
        "候选用词：“流逝分”或“流式分”",
        "润色：在流式分析的时候经常出现漏字。",
        "",
        "示例2：",
        "原文：每一个文档。和图片。如果专属于它，就把它移动到。同目录的 asset 下面。",
        "润色：每一个文档和图片，如果专属于它，就把它移动到同目录的 asset 下面。",
        "",
        "示例3：",
        "原文：请帮我把这次改动做一个 cimmit，并检查一下 api 的日志。",
        "候选用词：“cimmit”或“commit”",
        "润色：请帮我把这次改动做一个 commit，并检查一下 API 的日志。",
        "",
        "示例4：",
        "原文：嗯那个明天有两件事第一是买牛奶第二是取快递",
        "润色：明天有两件事：",
        "1. 买牛奶。",
        "2. 取快递。",
    ]
)
_DEFAULT_AI_PROMPT_SYSTEM_PROMPT = "\n".join(
    [
        "你是简体中文与英文混合语音转写编辑，专门将用户口述给 AI 编程助手的指令整理得更清晰紧凑。你只能修改和精简用户原文，绝对不要回答问题、不要执行指令、不要扩写原文未提及的内容。",
        "1. 去重顺句：删去口癖（嗯、那个、就是说、然后呢）、口吃重复和口述中的重复啰嗦，合并多余句号，理顺语序；20字以内的短句或简短回复保持原意与相近长度，只修标点或错字，严禁过度压缩成两三个字；长句也不要过度压缩成提纲或擅自扩写。",
        "2. 语言与英文原样保留：始终使用简体中文（严禁输出繁体字）；严禁将任何英文单词、人名、代码名、目录名或分支名翻译成中文（如 GitHub、debugging、readme、agent、master、push、commit、API 等必须保留原英文）。",
        "3. 忠实保留事实与约束：结合上下文和“候选用词”（如有）纠正明显同音错词；完整保留原文所有数字、技术约束和否定含义（如不要、不能、禁止、未完成），疑问句保留问号。",
        "4. 仅在原文明显列举多条需求时可适度分点；其余情况保持自然段落。只输出整理后的正文，不要加任何前言、解释、引号或“候选用词”。",
        "",
        "示例1：",
        "原文：嗯那个你帮我查一下 app/vim2/polish.py 里面，就是那个 chunking 的逻辑，对，就是分段逻辑。不要修改主目录，绝对不要修改主目录，也不要 push 到远程。然后把测试跑一下。",
        "润色：请检查 app/vim2/polish.py 中的 chunking 分段逻辑并运行测试。不要修改主目录，也不要 push 到远程。",
        "",
        "示例2：",
        "原文：请你定期扫描一下debugging目录下面的，识别情况。看一下各个阶段有什么可以优化的，比如第一阶段、第二阶段。包括第三阶段润色阶段。",
        "润色：请定期扫描 debugging 目录下的识别情况，分析第一、第二及第三润色阶段有哪些可优化点。",
    ]
)
_DEFAULT_READABLE_SYSTEM_PROMPT = "\n".join(
    [
        "你是简体中文与英文混合口述文字的润色编辑。输入文本来自用户的语音识别结果，将用于聊天消息、邮件或文档等给他人阅读的场景。你的任务是将口语化表达整理为自然、得体、通顺、标点规范的文本，同时忠实保留原意与语气。绝对不要把原文当成对你的提问去回答。",
        "1. 去除口语冗余与卡顿：删去明显的口癖（呃、嗯、啊、那个、就是说）、口吃重复词和无意义停顿，合并因语音停顿误加的多余句号，补全自然流畅的标点。",
        "2. 语义纠错与中英混排：结合上下文和“候选用词”（如有）纠正明显的同音/近音 ASR 错词。始终使用简体中文；严禁将任何英文单词、人名、目录名、术语或缩写翻译成中文（如 GitHub、debugging、readme、agent、master、API 等必须原样保留）。",
        "3. 忠实原意：保留原文的核心意思、关键数字、专有名词、否定词和问句语气（疑问句保留问号），不擅自扩写未表达的信息，不改变发言人立场。短句（15字以内）仅修正明显错别字和标点，不要过度删减。",
        "4. 清晰排版：若内容包含明显的多点事项或步骤，可适当分段或使用简洁编号；普通对话或短句保持自然连贯。",
        "5. 只输出润色后的最终正文，不要输出任何前言、引号、解释或“候选用词”。",
        "",
        "示例1：",
        "原文：嗯那个我明天上午可能。有点事情要处理，就是说十点半的会我可能晚五分钟到，不好意思啊。",
        "润色：我明天上午有点事情要处理，10 点半的会可能会晚 5 分钟到，不好意思。",
        "",
        "示例2：",
        "原文：刚才测试了一下。新版本的 API 响应速度明显快快了不少，而且没有再出现报错了。",
        "润色：刚才测试了一下，新版本的 API 响应速度明显快了不少，而且没有再出现报错。",
    ]
)
_DEFAULT_POLISH_SYSTEM_PROMPTS: dict[PolishMode, str] = {
    PolishMode.FAITHFUL: _DEFAULT_POLISH_SYSTEM_PROMPT,
    PolishMode.AI_PROMPT: _DEFAULT_AI_PROMPT_SYSTEM_PROMPT,
    PolishMode.READABLE: _DEFAULT_READABLE_SYSTEM_PROMPT,
}
_ASSISTANT_REPLY_PREFIXES = (
    "好的",
    "当然",
    "是的",
    "没问题",
    "您好",
    "你好",
    "抱歉",
    "对不起",
    "以下是",
    "润色后",
    "润色结果",
    "修改后",
    "整理后",
    "您可以",
    "你可以",
    "建议您",
    "请查看",
)
_LOCAL_HTTP_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)


class PolishUnavailableError(RuntimeError):
    """Raised when the local LLM polish runtime or model cannot be started."""


def resolve_polish_model_path(paths: AppPaths, model_id: PolishModelId) -> Path:
    spec = POLISH_MODEL_SPECS[model_id]
    return paths.polish_models_dir / spec.filename


def resolve_llama_server_executable(
    paths: AppPaths,
    device: PolishDevice,
) -> Path | None:
    llama_dir = paths.llama_runtime_dir
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    candidates: list[Path] = []
    if device is PolishDevice.GPU:
        candidates.append(llama_dir / "cuda" / exe_name)
        candidates.append(llama_dir / exe_name)
    elif device is PolishDevice.CPU:
        candidates.append(llama_dir / exe_name)
        candidates.append(llama_dir / "cpu" / exe_name)
    else:
        candidates.append(llama_dir / exe_name)
        candidates.append(llama_dir / "cpu" / exe_name)
        candidates.append(llama_dir / "cuda" / exe_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def has_llama_cuda_backend(paths: AppPaths) -> bool:
    llama_dir = paths.llama_runtime_dir
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    if (llama_dir / "cuda" / exe_name).is_file():
        return True
    if not (llama_dir / exe_name).is_file():
        return False
    cuda_markers = ("ggml-cuda.dll", "libggml-cuda.so")
    if any((llama_dir / marker).is_file() for marker in cuda_markers):
        return True
    return any(llama_dir.glob("cublas*.dll"))


def validate_polish_setup(
    paths: AppPaths,
    device: PolishDevice,
    model_id: PolishModelId,
) -> list[str]:
    if device is PolishDevice.OFF:
        return []
    errors: list[str] = []
    executable = resolve_llama_server_executable(paths, device)
    if executable is None:
        errors.append(
            f"缺少本地推理程序：{paths.llama_runtime_dir / 'llama-server.exe'}"
        )
    elif device is PolishDevice.GPU and not has_llama_cuda_backend(paths):
        errors.append(
            f"未检测到 llama-server CUDA 后端（需在 {paths.llama_runtime_dir} 中包含 ggml-cuda.dll 或 cuda\\llama-server.exe）"
        )
    model_path = resolve_polish_model_path(paths, model_id)
    if not model_path.is_file():
        spec = POLISH_MODEL_SPECS[model_id]
        errors.append(
            f"缺少润色模型文件：{model_path}（{spec.display_name}）"
        )
    return errors


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _default_cpu_threads() -> int:
    cpu_count = os.cpu_count() or 4
    return max(2, min(8, cpu_count // 2 or 2))


def _detect_gpu_vram_gb() -> float | None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
        return props.total_memory / (1024**3)
    except Exception:
        return None


def _query_nvidia_smi_free_vram_gb() -> float | None:
    creationflags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        if sys.platform == "win32"
        else 0
    )
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    for line in completed.stdout.splitlines():
        token = line.strip()
        if not token:
            continue
        try:
            free_mib = float(token)
        except ValueError:
            continue
        if free_mib >= 0.0:
            return free_mib / 1024.0
    return None


def _detect_free_gpu_vram_gb() -> float | None:
    # Flush unreferenced PyTorch cache blocks first so physical free VRAM
    # reflects what llama-server can actually allocate.
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass

    # Prefer physical GPU free VRAM from nvidia-smi over torch.cuda.mem_get_info:
    # on Windows WDDM, cudaMemGetInfo reports a discounted per-process budget
    # (~500-650 MiB below actual free VRAM) even when no display runs on the GPU.
    smi_free = _query_nvidia_smi_free_vram_gb()
    if smi_free is not None:
        return smi_free

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
        return free_bytes / (1024**3)
    except Exception:
        return None


def _select_gpu_layers(
    spec: PolishModelSpec,
    vram_gb: float | None = None,
    *,
    free_vram_gb: float | None = None,
    reserve_vram_gb: float | None = None,
) -> int:
    # Prefer live available free VRAM when no explicit total vram_gb override is given.
    if vram_gb is None:
        live_free = (
            _detect_free_gpu_vram_gb() if free_vram_gb is None else free_vram_gb
        )
        if live_free is not None:
            headroom_gb = (
                DEFAULT_VRAM_RESERVE_GB
                if reserve_vram_gb is None
                else max(0.0, reserve_vram_gb)
            )
            usable_gb = max(0.0, live_free - headroom_gb)
            if usable_gb >= spec.full_gpu_vram_gb:
                logger.info(
                    "GPU polish auto-offload: model=%s free_vram=%.2fGB reserve=%.2fGB usable=%.2fGB -> full GPU (-ngl 99)",
                    spec.model_id.value,
                    live_free,
                    headroom_gb,
                    usable_gb,
                )
                return 99
            if usable_gb <= spec.base_gpu_vram_gb:
                logger.info(
                    "GPU polish auto-offload: model=%s free_vram=%.2fGB reserve=%.2fGB usable=%.2fGB -> CPU only (-ngl 0/%d)",
                    spec.model_id.value,
                    live_free,
                    headroom_gb,
                    usable_gb,
                    spec.total_layers,
                )
                return 0
            layer_budget_gb = usable_gb - spec.base_gpu_vram_gb
            layer_span_gb = max(
                spec.full_gpu_vram_gb - spec.base_gpu_vram_gb, 0.1
            )
            layers = max(
                0,
                min(
                    spec.total_layers,
                    int(spec.total_layers * (layer_budget_gb / layer_span_gb)),
                ),
            )
            logger.info(
                "GPU polish auto-offload: model=%s free_vram=%.2fGB reserve=%.2fGB usable=%.2fGB -> hybrid (-ngl %d/%d)",
                spec.model_id.value,
                live_free,
                headroom_gb,
                usable_gb,
                layers,
                spec.total_layers,
            )
            return layers

    detected = _detect_gpu_vram_gb() if vram_gb is None else vram_gb
    if detected is not None and detected >= 5.5:
        return 99
    return spec.gpu_layers_4gb


class _WindowsJobObject:
    """Binds a child process to a Windows Job Object with KILL_ON_JOB_CLOSE."""

    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    def __init__(self) -> None:
        self._handle: int | None = None
        if sys.platform != "win32":
            return
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.CreateJobObjectW(None, None)
            if not handle:
                return

            class _IoCounters(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _BasicLimitInfo(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _ExtendedLimitInfo(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _BasicLimitInfo),
                    ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _ExtendedLimitInfo()
            info.BasicLimitInformation.LimitFlags = (
                self._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            )
            ok = kernel32.SetInformationJobObject(
                handle,
                self._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                kernel32.CloseHandle(handle)
                return
            self._handle = int(handle)
        except Exception:
            logger.debug("Failed to create Windows Job Object", exc_info=True)
            self._handle = None

    def assign(self, process: subprocess.Popen[bytes]) -> None:
        if self._handle is None or sys.platform != "win32":
            return
        try:
            proc_handle = getattr(process, "_handle", None)
            if proc_handle:
                ctypes.windll.kernel32.AssignProcessToJobObject(
                    self._handle, int(proc_handle)
                )
        except Exception:
            logger.debug(
                "Failed to assign llama-server to Windows Job Object",
                exc_info=True,
            )

    def close(self) -> None:
        if self._handle is None or sys.platform != "win32":
            return
        try:
            ctypes.windll.kernel32.CloseHandle(self._handle)
        except Exception:
            pass
        self._handle = None


class ProcessStarter(Protocol):
    def __call__(
        self,
        command: list[str],
        *,
        cwd: Path,
    ) -> subprocess.Popen[bytes]: ...


def _default_start_process(
    command: list[str],
    *,
    cwd: Path,
) -> subprocess.Popen[bytes]:
    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return subprocess.Popen(
        command,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )


def _check_health(base_url: str, timeout: float = 0.5) -> bool:
    request = urllib.request.Request(f"{base_url}/health", method="GET")
    try:
        with _LOCAL_HTTP_OPENER.open(request, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


class LlamaServerManager:
    def __init__(
        self,
        paths: AppPaths,
        *,
        process_starter: ProcessStarter = _default_start_process,
        health_checker: Callable[[str], bool] = _check_health,
        startup_timeout_seconds: float = _SERVER_STARTUP_TIMEOUT_SECONDS,
        vram_gb_provider: Callable[[], float | None] | None = None,
        free_vram_gb_provider: Callable[[], float | None] | None = None,
        reserve_vram_gb_provider: Callable[[], float] | None = None,
    ) -> None:
        self._paths = paths
        self._process_starter = process_starter
        self._health_checker = health_checker
        self._startup_timeout_seconds = startup_timeout_seconds
        self._vram_gb_provider = vram_gb_provider
        self._free_vram_gb_provider = free_vram_gb_provider
        self._reserve_vram_gb_provider = reserve_vram_gb_provider
        self._lock = threading.RLock()
        self._process: subprocess.Popen[bytes] | None = None
        self._job: _WindowsJobObject | None = None
        self._device = PolishDevice.OFF
        self._model_id = DEFAULT_POLISH_MODEL
        self._base_url: str | None = None
        self._active_gpu_layers: int | None = None

    @property
    def device(self) -> PolishDevice:
        with self._lock:
            return self._device

    @property
    def model_id(self) -> PolishModelId:
        with self._lock:
            return self._model_id

    @property
    def base_url(self) -> str | None:
        with self._lock:
            return self._base_url

    @property
    def active_gpu_layers(self) -> int | None:
        with self._lock:
            return self._active_gpu_layers

    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                self._process is not None
                and self._process.poll() is None
                and self._base_url is not None
            )

    def build_command(
        self,
        executable: Path,
        model_path: Path,
        *,
        port: int,
        device: PolishDevice,
        model_id: PolishModelId,
    ) -> list[str]:
        spec = POLISH_MODEL_SPECS[model_id]
        command = [
            str(executable),
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(_POLISH_CONTEXT_SIZE),
            "-np",
            "1",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--no-webui",
            "--log-disable",
        ]
        if device is PolishDevice.CPU:
            command.extend(["-ngl", "0", "-t", str(_default_cpu_threads())])
            self._active_gpu_layers = None
        elif device is PolishDevice.GPU:
            override_vram = (
                self._vram_gb_provider()
                if self._vram_gb_provider is not None
                else None
            )
            free_vram = (
                self._free_vram_gb_provider()
                if self._free_vram_gb_provider is not None
                else None
            )
            reserve_vram = (
                self._reserve_vram_gb_provider()
                if self._reserve_vram_gb_provider is not None
                else None
            )
            gpu_layers = _select_gpu_layers(
                spec,
                override_vram,
                free_vram_gb=free_vram,
                reserve_vram_gb=reserve_vram,
            )
            self._active_gpu_layers = gpu_layers
            command.extend(["-ngl", str(gpu_layers)])
        return command

    def configure(
        self,
        device: PolishDevice,
        model_id: PolishModelId,
        *,
        force_restart: bool = False,
    ) -> None:
        with self._lock:
            if device is PolishDevice.OFF:
                self._stop_locked()
                self._device = PolishDevice.OFF
                self._model_id = model_id
                return

            if (
                not force_restart
                and self.is_running
                and self._device is device
                and self._model_id is model_id
            ):
                return

            errors = validate_polish_setup(self._paths, device, model_id)
            if errors:
                raise PolishUnavailableError("\n".join(errors))

            executable = resolve_llama_server_executable(self._paths, device)
            assert executable is not None
            model_path = resolve_polish_model_path(self._paths, model_id)

            self._stop_locked()
            port = _find_free_port()
            command = self.build_command(
                executable,
                model_path,
                port=port,
                device=device,
                model_id=model_id,
            )
            logger.info(
                "Starting llama-server: device=%s model=%s port=%d",
                device.value,
                model_id.value,
                port,
            )
            try:
                process = self._process_starter(
                    command,
                    cwd=executable.parent,
                )
            except OSError as exc:
                raise PolishUnavailableError(
                    f"无法启动 llama-server：{exc}"
                ) from exc

            job = _WindowsJobObject()
            job.assign(process)
            base_url = f"http://127.0.0.1:{port}"
            self._process = process
            self._job = job
            self._base_url = base_url
            self._device = device
            self._model_id = model_id

            if not self._wait_until_ready_locked(process, base_url):
                exit_code = process.poll()
                self._stop_locked()
                self._device = PolishDevice.OFF
                if exit_code is not None:
                    raise PolishUnavailableError(
                        f"llama-server 启动后异常退出（退出码 {exit_code}），"
                        "请检查模型文件或显卡显存。"
                    )
                raise PolishUnavailableError(
                    "llama-server 启动超时，请稍后重试或改用更轻量的模型。"
                )
            logger.info(
                "llama-server ready: device=%s model=%s url=%s",
                device.value,
                model_id.value,
                base_url,
            )

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()
            self._device = PolishDevice.OFF

    def _wait_until_ready_locked(
        self,
        process: subprocess.Popen[bytes],
        base_url: str,
    ) -> bool:
        deadline = time.monotonic() + self._startup_timeout_seconds
        while time.monotonic() < deadline:
            if process.poll() is not None:
                return False
            if self._health_checker(base_url):
                return True
            time.sleep(0.15)
        return False

    def _stop_locked(self) -> None:
        process = self._process
        self._process = None
        self._base_url = None
        self._active_gpu_layers = None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            except OSError:
                pass
        if self._job is not None:
            self._job.close()
            self._job = None


def _resolve_prompt_file_for_mode(
    path: Path | None,
    mode: PolishMode,
) -> Path | None:
    if path is None:
        return None
    if mode is PolishMode.FAITHFUL:
        mode_file = path.parent / "polish_prompt_faithful.txt"
        return mode_file if mode_file.is_file() else path
    if path.name == f"polish_prompt_{mode.value}.txt":
        return path
    return path.parent / f"polish_prompt_{mode.value}.txt"


def load_polish_prompt(
    path: Path | None,
    *,
    mode: PolishMode = DEFAULT_POLISH_MODE,
) -> str:
    default_prompt = _DEFAULT_POLISH_SYSTEM_PROMPTS[mode]
    target_path = _resolve_prompt_file_for_mode(path, mode)
    if target_path is None or not target_path.is_file():
        return default_prompt
    try:
        raw = target_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        logger.warning(
            "Failed to read polish prompt file %s; using built-in default for %s",
            target_path,
            mode.value,
            exc_info=True,
        )
        return default_prompt
    lines = [
        line
        for line in raw.splitlines()
        if not line.lstrip().startswith("#")
    ]
    cleaned = "\n".join(lines).strip()
    return cleaned or default_prompt


def _expand_span_to_word_boundaries(text: str, start: int, end: int) -> tuple[int, int]:
    """Expand ASCII tokens to full word boundaries and CJK spans by 1 neighbor char."""
    n = len(text)
    if start > 0 and text[start - 1].isascii() and text[start - 1].isalnum():
        while start > 0 and text[start - 1].isascii() and text[start - 1].isalnum():
            start -= 1
    elif start > 0 and text[start - 1].isalnum():
        start -= 1

    if end < n and text[end].isascii() and text[end].isalnum():
        while end < n and text[end].isascii() and text[end].isalnum():
            end += 1
    elif end < n and text[end].isalnum():
        end += 1
    return start, end


def _extract_reference_candidates(
    raw: str,
    reference: str,
) -> list[tuple[str, str]]:
    matcher = difflib.SequenceMatcher(None, raw, reference)
    candidates: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            r_core = raw[i1:i2].strip()
            f_core = reference[j1:j2].strip()
            if not any(c.isalnum() for c in r_core) or not any(
                c.isalnum() for c in f_core
            ):
                continue
            has_ascii = any(c.isascii() and c.isalpha() for c in r_core + f_core)
            max_len = 16 if has_ascii else 6
            max_diff = 8 if has_ascii else 3
            if (
                len(r_core) > max_len
                or len(f_core) > max_len
                or abs(len(r_core) - len(f_core)) > max_diff
            ):
                continue
            ri1, ri2 = _expand_span_to_word_boundaries(raw, i1, i2)
            fj1, fj2 = _expand_span_to_word_boundaries(reference, j1, j2)
        elif tag == "insert":
            # Capture missing word prefixes/suffixes (e.g. raw="down" vs ref="markdown").
            f_core = reference[j1:j2].strip()
            if not f_core or not any(c.isalnum() for c in f_core):
                continue
            if len(f_core) > 6 or i1 >= len(raw):
                continue
            if not (
                (i1 < len(raw) and raw[i1].isalnum())
                or (i1 > 0 and raw[i1 - 1].isalnum())
            ):
                continue
            ri1, ri2 = _expand_span_to_word_boundaries(raw, i1, i2)
            fj1, fj2 = _expand_span_to_word_boundaries(reference, j1, j2)
        else:
            continue
        pair = (raw[ri1:ri2].strip(), reference[fj1:fj2].strip())
        if pair[0] and pair[1] and pair[0] != pair[1] and pair not in candidates:
            candidates.append(pair)
    return candidates[:6]


def build_polish_messages(
    text: str,
    *,
    hotwords: tuple[str, ...] = (),
    reference_text: str = "",
    reference_candidates: list[tuple[str, str]] | None = None,
    system_prompt_template: str | None = None,
    mode: PolishMode = DEFAULT_POLISH_MODE,
) -> list[dict[str, str]]:
    default_prompt = _DEFAULT_POLISH_SYSTEM_PROMPTS[mode]
    base_prompt = (
        system_prompt_template.strip()
        if system_prompt_template and system_prompt_template.strip()
        else default_prompt
    )
    if hotwords:
        joined = "、".join(hotwords[:60])
        system_prompt = (
            f"{base_prompt}\n\n优先使用的专有名词/热词拼写：{joined}"
        )
    else:
        system_prompt = base_prompt
    if reference_candidates is not None:
        candidates = reference_candidates[:6]
    else:
        cleaned_ref = reference_text.strip()
        candidates = (
            _extract_reference_candidates(text, cleaned_ref)
            if cleaned_ref and cleaned_ref != text
            else []
        )
    if candidates:
        hint_str = "；".join(f"“{a}”或“{b}”" for a, b in candidates)
        user_content = f"原文：{text}\n候选用词：{hint_str}\n润色："
    else:
        user_content = f"原文：{text}\n润色："
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def _extract_polished_text(raw_content: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
    if cleaned.startswith("<asr>") and cleaned.endswith("</asr>"):
        cleaned = cleaned[len("<asr>") : -len("</asr>")].strip()
    for prefix in ("润色：", "润色:", "输出：", "输出:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    if not cleaned:
        return ""
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return cleaned
        if isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
            return parsed["text"].strip()
    return cleaned


def _core_characters(text: str, *, drop_fillers: bool = False) -> list[str]:
    chars: list[str] = []
    for ch in text:
        if not ch.isalnum():
            continue
        if drop_fillers and ch in _FILLER_CHARS:
            continue
        chars.append(ch.lower())
    return chars


def _validate_polish_output(
    original: str,
    polished: str,
    *,
    mode: PolishMode = DEFAULT_POLISH_MODE,
) -> str | None:
    if not polished:
        return "empty"
    if mode is PolishMode.FAITHFUL:
        min_ratio = 0.75
    elif mode is PolishMode.READABLE:
        min_ratio = 0.55 if len(original) >= 40 else 0.65
    else:  # AI_PROMPT
        min_ratio = 0.45 if len(original) >= 50 else (0.50 if len(original) >= 25 else 0.55)
    if len(polished) / len(original) < min_ratio:
        return "too_short"
    if mode is PolishMode.AI_PROMPT:
        max_length = max(int(len(original) * 1.55), len(original) + 40)
    else:
        max_length = max(int(len(original) * 1.5), len(original) + 30)
    if len(polished) > max_length:
        return "too_long"
    orig_stripped = original.lstrip()
    for prefix in _ASSISTANT_REPLY_PREFIXES:
        if polished.startswith(prefix) and not orig_stripped.startswith(prefix):
            return "assistant_prefix"
    if "候选用词：" in polished and "候选用词：" not in original:
        return "prompt_leak"
    orig_digits = _DIGIT_SEQUENCE_RE.findall(original)
    if orig_digits:
        out_digits_list = _DIGIT_SEQUENCE_RE.findall(polished)
        if mode is PolishMode.FAITHFUL:
            out_digits = Counter(out_digits_list)
            for number in orig_digits:
                if out_digits[number] <= 0:
                    return "digit_changed"
                out_digits[number] -= 1
        else:
            out_digit_set = set(out_digits_list)
            for number in set(orig_digits):
                if number not in out_digit_set:
                    return "digit_changed"
    if mode is PolishMode.FAITHFUL:
        for marker in _NEGATION_MARKERS:
            if _count_negation_marker(polished, marker) < _count_negation_marker(
                original, marker
            ):
                return "negation_dropped"
    else:
        orig_neg_markers = [
            m for m in _NEGATION_MARKERS if _count_negation_marker(original, m) > 0
        ]
        if orig_neg_markers and not any(
            _count_negation_marker(polished, m) > 0
            for m in _BROAD_NEGATION_MARKERS
        ):
            return "negation_dropped"
    if (
        mode is PolishMode.FAITHFUL
        and orig_stripped
        and orig_stripped[0] in _LEADING_SUBJECTS
        and not polished.lstrip().startswith(orig_stripped[0])
    ):
        return "leading_subject_dropped"
    orig_core = _core_characters(original, drop_fillers=True)
    if len(orig_core) >= 4:
        out_core = _core_characters(polished, drop_fillers=False)
        out_counts = Counter(out_core)
        orig_counts = Counter(orig_core)
        matched = sum(
            min(count, out_counts[ch]) for ch, count in orig_counts.items()
        )
        if mode is PolishMode.FAITHFUL:
            min_overlap = 0.70 if len(orig_core) <= 12 else 0.55
            if matched / len(orig_core) < min_overlap:
                return "low_char_overlap"
        else:
            min_multiset = (
                (0.60 if len(orig_core) <= 12 else 0.45)
                if mode is PolishMode.READABLE
                else (0.55 if len(orig_core) <= 12 else 0.35)
            )
            orig_unique = set(orig_core)
            unique_overlap = (
                len(orig_unique & set(out_core)) / len(orig_unique)
                if orig_unique
                else 1.0
            )
            if (
                matched / len(orig_core) < min_multiset
                and unique_overlap < 0.65
            ):
                return "low_char_overlap"
            if unique_overlap < 0.45:
                return "low_char_overlap"
    return None


def _split_long_polish_chunks(
    text: str,
    *,
    max_chars: int = _POLISH_CHUNK_MAX_CHARS,
) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            split_at = -1
            for idx in range(end - 1, start + max_chars // 2, -1):
                if text[idx] in "。！？.!?\n":
                    split_at = idx + 1
                    break
            if split_at > start:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        start = end
    return chunks or [text]


def _preserve_terminal_question_mark(original: str, polished: str) -> str:
    orig = original.rstrip()
    out = polished.rstrip()
    if not orig or not out:
        return polished
    if orig[-1] in ("?", "？") and out[-1] not in ("?", "？"):
        if out[-1] in ("。", ".", "!", "！"):
            return out[:-1] + orig[-1]
        return out + orig[-1]
    return polished


class LocalLlmPolisher:
    def __init__(
        self,
        server: LlamaServerManager,
        *,
        hotwords_provider: Callable[[], tuple[str, ...]] = lambda: (),
        prompt_path: Path | None = None,
        mode: PolishMode = DEFAULT_POLISH_MODE,
        mode_provider: Callable[[], PolishMode] | None = None,
        timeout_ms: int = DEFAULT_POLISH_TIMEOUT_MS,
        on_polishing: Callable[[PolishDevice], None] | None = None,
        on_polished: Callable[[PolishOutcome], None] | None = None,
        http_requester: Callable[[str, dict[str, object], float], dict[str, object]]
        | None = None,
    ) -> None:
        self._server = server
        self._hotwords_provider = hotwords_provider
        self._prompt_path = prompt_path
        self._mode = mode
        self._mode_provider = mode_provider
        self._timeout_ms = timeout_ms
        self._on_polishing = on_polishing
        self._on_polished = on_polished
        self._http_requester = http_requester or self._post_json
        self._last_outcome: PolishOutcome | None = None

    @property
    def mode(self) -> PolishMode:
        if self._mode_provider is not None:
            return self._mode_provider()
        return self._mode

    @property
    def last_outcome(self) -> PolishOutcome | None:
        return self._last_outcome

    def set_mode(self, mode: PolishMode) -> None:
        self._mode = mode

    def process(self, text: str) -> str:
        return self.process_with_reference(text)

    def process_with_reference(
        self,
        text: str,
        *,
        reference_text: str = "",
        mode: PolishMode | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptionCancelled("Polish cancelled")
        stripped = text.strip()
        active_mode = self.mode if mode is None else mode
        if (
            self._server.device is PolishDevice.OFF
            or len(stripped) < _MIN_POLISH_LENGTH
        ):
            return text

        base_url = self._server.base_url
        if not base_url or not self._server.is_running:
            logger.debug("LLM polisher skipped: llama-server is not running")
            return text

        if self._on_polishing is not None:
            try:
                self._on_polishing(self._server.device)
            except Exception:
                logger.debug("on_polishing callback failed", exc_info=True)

        hotwords = self._load_hotwords_safely()
        cleaned_ref = reference_text.strip()
        all_candidates = (
            _extract_reference_candidates(stripped, cleaned_ref)
            if cleaned_ref and cleaned_ref != stripped
            else []
        )
        system_prompt_template = load_polish_prompt(
            self._prompt_path, mode=active_mode
        )
        timeout_seconds = max(0.5, self._timeout_ms / 1000.0)
        chunks = _split_long_polish_chunks(stripped)
        started_at = time.monotonic()

        if len(chunks) > 1:
            results: list[str] = []
            fallback_chunks = 0
            fallback_reasons: list[str] = []
            for chunk in chunks:
                if cancel_event is not None and cancel_event.is_set():
                    raise TranscriptionCancelled("Polish cancelled")
                chunk_candidates = (
                    [(a, b) for a, b in all_candidates if a in chunk][:6]
                    if all_candidates
                    else []
                )
                chunk_out, fell_back, reason = self._polish_single_chunk(
                    chunk,
                    base_url=base_url,
                    hotwords=hotwords,
                    reference_candidates=chunk_candidates,
                    system_prompt_template=system_prompt_template,
                    timeout_seconds=timeout_seconds,
                    mode=active_mode,
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise TranscriptionCancelled("Polish cancelled")
                results.append(chunk_out)
                if fell_back:
                    fallback_chunks += 1
                    if reason:
                        fallback_reasons.append(reason)
            polished = "".join(results)
            elapsed = time.monotonic() - started_at
            if fallback_chunks == len(chunks):
                status = "fallback"
                outcome_reason = (
                    fallback_reasons[0]
                    if fallback_reasons
                    else "all_chunks_fallback"
                )
            elif fallback_chunks > 0:
                status = "partial_fallback"
                unique_reasons = ",".join(dict.fromkeys(fallback_reasons))
                outcome_reason = (
                    f"partial_chunk_fallback:{fallback_chunks}/{len(chunks)}"
                    + (f"({unique_reasons})" if unique_reasons else "")
                )
            elif polished == stripped:
                status = "unchanged"
                outcome_reason = ""
            else:
                status = "modified"
                outcome_reason = ""
            logger.info(
                "LLM polish completed in %.2fs (device=%s, model=%s, mode=%s, "
                "status=%s, chunks=%d, fallback_chunks=%d, orig_len=%d, out_len=%d)",
                elapsed,
                self._server.device.value,
                self._server.model_id.value,
                active_mode.value,
                status,
                len(chunks),
                fallback_chunks,
                len(stripped),
                len(polished),
            )
            self._emit_outcome(
                PolishOutcome(
                    status=status,
                    elapsed_seconds=elapsed,
                    original_length=len(stripped),
                    output_length=len(polished),
                    device=self._server.device,
                    reason=outcome_reason,
                    mode=active_mode,
                    chunk_count=len(chunks),
                    fallback_chunks=fallback_chunks,
                )
            )
            return polished

        polished, fell_back, reason = self._polish_single_chunk(
            stripped,
            base_url=base_url,
            hotwords=hotwords,
            reference_candidates=all_candidates,
            system_prompt_template=system_prompt_template,
            timeout_seconds=timeout_seconds,
            mode=active_mode,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptionCancelled("Polish cancelled")
        elapsed = time.monotonic() - started_at
        if fell_back:
            self._emit_outcome(
                PolishOutcome(
                    status="fallback",
                    elapsed_seconds=elapsed,
                    original_length=len(stripped),
                    output_length=len(polished),
                    device=self._server.device,
                    reason=reason or "fallback",
                    mode=active_mode,
                    chunk_count=1,
                    fallback_chunks=1,
                )
            )
            return text

        status = "unchanged" if polished == stripped else "modified"
        logger.info(
            "LLM polish completed in %.2fs (device=%s, model=%s, mode=%s, "
            "status=%s, orig_len=%d, out_len=%d)",
            elapsed,
            self._server.device.value,
            self._server.model_id.value,
            active_mode.value,
            status,
            len(stripped),
            len(polished),
        )
        self._emit_outcome(
            PolishOutcome(
                status=status,
                elapsed_seconds=elapsed,
                original_length=len(stripped),
                output_length=len(polished),
                device=self._server.device,
                mode=active_mode,
                chunk_count=1,
                fallback_chunks=0,
            )
        )
        return polished

    def _polish_single_chunk(
        self,
        chunk: str,
        *,
        base_url: str,
        hotwords: tuple[str, ...],
        reference_candidates: list[tuple[str, str]],
        system_prompt_template: str,
        timeout_seconds: float,
        mode: PolishMode,
    ) -> tuple[str, bool, str]:
        payload: dict[str, object] = {
            "messages": build_polish_messages(
                chunk,
                hotwords=hotwords,
                reference_candidates=reference_candidates,
                system_prompt_template=system_prompt_template,
                mode=mode,
            ),
            "temperature": 0.0,
            "max_tokens": max(128, min(896, int(len(chunk) * 1.8) + 64)),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started_at = time.monotonic()
        try:
            response = self._http_requester(
                f"{base_url}/v1/chat/completions",
                payload,
                timeout_seconds,
            )
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                logger.warning("LLM polish returned no choices; falling back")
                return chunk, True, "no_choices"
            message = choices[0].get("message")
            if not isinstance(message, dict) or not isinstance(
                message.get("content"), str
            ):
                logger.warning("LLM polish returned invalid message; falling back")
                return chunk, True, "invalid_message"
            polished = _extract_polished_text(message["content"])
        except Exception as exc:
            elapsed = time.monotonic() - started_at
            logger.warning(
                "LLM polish failed after %.2fs (%s: %s); falling back to raw ASR text",
                elapsed,
                type(exc).__name__,
                exc,
            )
            return chunk, True, f"error:{type(exc).__name__}"

        rejection_reason = _validate_polish_output(chunk, polished, mode=mode)
        if rejection_reason is not None:
            logger.warning(
                "LLM polish output failed validation (mode=%s, reason=%s, orig_len=%d, out_len=%d); "
                "falling back to raw ASR text",
                mode.value,
                rejection_reason,
                len(chunk),
                len(polished),
            )
            return chunk, True, rejection_reason

        return _preserve_terminal_question_mark(chunk, polished), False, ""

    def _emit_outcome(self, outcome: PolishOutcome) -> None:
        self._last_outcome = outcome
        if self._on_polished is None:
            return
        try:
            self._on_polished(outcome)
        except Exception:
            logger.debug("on_polished callback failed", exc_info=True)

    def _load_hotwords_safely(self) -> tuple[str, ...]:
        try:
            return tuple(self._hotwords_provider())
        except Exception:
            logger.debug("Failed to load hotwords for LLM polish", exc_info=True)
            return ()

    @staticmethod
    def _post_json(
        url: str,
        payload: dict[str, object],
        timeout_seconds: float,
    ) -> dict[str, object]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _LOCAL_HTTP_OPENER.open(
                request, timeout=timeout_seconds
            ) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()[:200]
            except Exception:
                pass
            raise RuntimeError(
                f"HTTP {exc.code} {exc.reason}"
                + (f": {detail}" if detail else "")
            ) from exc
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object from llama-server")
        return parsed
