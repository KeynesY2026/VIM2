# VIM2 Windows 安装手册

本手册面向第一次安装 Python 程序的用户，请按顺序操作。

> 当前版本支持 Windows 10/11 x64。macOS 支持正在路上。

## 1. 选择模型

第一次使用需准备**一个主识别模型（二选一）**和**一组共享基础组件（推荐必装）**。VIM2 启动时不会自动下载模型，目录名称和层级必须与下表及第 6 节一致。

### 主识别模型（二选一，必装）

| 模型 | 需要 NVIDIA 显卡 | 放置目录 | 建议 |
|---|---|---|---|
| Qwen3-ASR 0.6B INT8 (CPU) | 否 | `.models\sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25` | 无 NVIDIA 显卡 |
| Fun-ASR-Nano 2512 (GPU) | 是（4GB+） | `.models\Fun-ASR-Nano-2512-hf` | 推荐，响应更快、中英混说质量高 |

### 共享基础组件（CPU / GPU 通用，推荐必装）

| 组件 | 放置位置 | 大小 | 作用 |
|---|---|---|---|
| 实时流式预览模型（480ms INT8） | `.models\streaming-preview-zh-en\` | 约 161 MiB | 录音时在悬浮条“边说边出”实时预览文字 |
| Silero VAD | `.models\silero_vad.onnx` | 约 0.6 MiB | 精准语音活动检测与停顿断句 |

> **强烈建议安装上述两项共享基础组件**：缺失它们虽然仍可启动，但录音时完全没有实时预览，必须等整段说完停顿并经过 Pass-2 离线精修后才出字，体感会明显变慢。仅在极简部署或离线受限时可跳过。

### 按需选配组件（可选，CPU / GPU 共用）

- **本地文字润色小模型**（`.models\llm-polish\`，CPU 与 GPU 共用同一份 GGUF 文件）：识别定稿后自动纠错、去口癖并整理排版。
- **公共场所模式降噪与声纹模型**（`.models\gtcrn_simple.onnx` 约 523 KB、`.models\3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` 约 27 MB）：嘈杂环境压制底噪与过滤旁人插话，缺失时自动平滑降级。

## 2. 安装 Python 3.13 x64

VIM2 支持 Python 3.10 至 3.13，当前验证版本为 Python 3.13。不要安装 Python 3.14 或 32 位版本。

1. 打开 [Python Windows 下载页](https://www.python.org/downloads/windows/)。
2. 找到最新的 Python 3.13 稳定版。
3. 下载 **Windows installer (64-bit)**。
4. 运行安装程序，勾选 **Add python.exe to PATH**。
5. 点击 **Install Now**。
6. 安装完成后重新打开 PowerShell。

执行以下命令验证：

```powershell
python --version
python -m pip --version
```

第一行应显示 `Python 3.13.x`。如果提示找不到 `python`，重新运行安装程序，选择 **Modify**，确认 Python 已加入 PATH。

## 3. GPU 模式安装 NVIDIA 驱动

CPU 模式可跳过本节。GPU 模式需要 NVIDIA 显卡，驱动版本不得低于 `570.65`。

```powershell
nvidia-smi
```

确认输出中有显卡名称，且 `Driver Version` 不低于 `570.65`。如果命令不存在或版本过低：

1. 打开 [NVIDIA 驱动下载页](https://www.nvidia.com/Download/index.aspx)。
2. 选择自己的显卡型号和 Windows 版本。
3. 下载并安装最新驱动。
4. 重启电脑，再执行 `nvidia-smi`。

不需要单独安装 CUDA Toolkit、cuDNN、FFmpeg、.NET 或 Visual Studio。

## 4. 准备 VIM2 文件夹

1. 获取 VIM2 发布包或项目目录。
2. 如果是 ZIP，右键选择 **全部解压缩**，不要直接在压缩包中运行。
3. 将文件夹放在固定位置，例如 `D:\Apps\VIM2`。
4. 确认根目录有 `Start.cmd`、`start.ps1`、`requirements-cpu.lock`、`requirements-gpu-cu128.lock`、`app` 和 `config`。
5. 在资源管理器中打开 VIM2 根目录，点击地址栏，输入 `powershell` 后按 Enter。

后续命令都在这个 PowerShell 窗口中执行。

## 5. 安装 Python 依赖

先升级 pip：

```powershell
python -m pip install --upgrade pip
```

**根据使用模式只安装一份依赖，不要同时安装两份。**

### CPU 模式

不使用 NVIDIA GPU 时安装 CPU 依赖；此配置不安装 PyTorch CUDA 或 Transformers GPU 依赖：

```powershell
python -m pip install -r .\requirements-cpu.lock
python -c "import PySide6, numpy, sherpa_onnx, sounddevice, soundfile; print('CPU 依赖正常')"
```

### GPU 模式（CUDA 12.8）

使用 NVIDIA GPU 时，确认驱动版本不低于 `570.65`，然后安装 GPU 依赖。此配置也包含 CPU 模型后端，可在应用中切换 CPU 模型；安装会下载较大的 CUDA/PyTorch 依赖：

```powershell
python -m pip install -r .\requirements-gpu-cu128.lock --extra-index-url https://download.pytorch.org/whl/cu128
python -c "import torch, torchaudio, transformers, sherpa_onnx; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

GPU 模式必须显示 `CUDA: True`。如果显示 `False`，请确认使用 NVIDIA 驱动并重启电脑。

## 6. 下载并放置模型

先创建模型总目录：

```powershell
New-Item -ItemType Directory -Force .\.models | Out-Null
```

请按以下顺序操作：
1. **先执行 6.1（推荐必装）**：安装 CPU / GPU 共用的实时流式预览模型与 Silero VAD。
2. **再从 6.2（CPU）或 6.3（GPU）二选一**：安装你的主识别模型。
3. **最后按需选配 6.4、6.5**：本地文字润色、公共场所降噪与声纹过滤。

### 6.1 共享基础组件：实时流式预览与 Silero VAD（推荐必装，CPU / GPU 通用）

无论使用 CPU 模式还是 GPU 模式，都**推荐先安装**以下两项轻量组件（总计约 162 MiB，纯 CPU 运行，复用已安装的 `sherpa-onnx`，无需额外 Python 依赖）：

1. **CPU 实时流式预览模型**：[X-ASR-zh-en 480ms INT8](https://huggingface.co/lorneluo/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05)（约 161 MiB）→ `.models\streaming-preview-zh-en\`（包含 `encoder.int8.onnx`、`decoder.onnx`、`joiner.int8.onnx`、`tokens.txt`）
2. **Silero VAD**：`silero_vad.onnx`（约 0.6 MiB）→ `.models\silero_vad.onnx`

> 缺失这两项会导致录音时完全没有边说边出的实时预览，只能等整段说完停顿并等待 Pass-2 离线精修后才出字，体感极慢。仅在极简部署或离线受限时可跳过本小节。

以下下载命令直接使用 Windows 10/11 自带的 `curl.exe`，**纯 CPU 环境无需额外安装 `huggingface_hub`**，CPU 与 GPU 用户均可直接执行：

```powershell
New-Item -ItemType Directory -Force .\.models\streaming-preview-zh-en | Out-Null
curl.exe -fSL -o .\.models\streaming-preview-zh-en\encoder.int8.onnx "https://huggingface.co/lorneluo/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05/resolve/main/encoder.int8.onnx"
curl.exe -fSL -o .\.models\streaming-preview-zh-en\decoder.onnx "https://huggingface.co/lorneluo/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05/resolve/main/decoder.onnx"
curl.exe -fSL -o .\.models\streaming-preview-zh-en\joiner.int8.onnx "https://huggingface.co/lorneluo/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05/resolve/main/joiner.int8.onnx"
curl.exe -fSL -o .\.models\streaming-preview-zh-en\tokens.txt "https://huggingface.co/lorneluo/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05/resolve/main/tokens.txt"
curl.exe -fSL -o .\.models\silero_vad.onnx "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
```

（如果你已安装 GPU 依赖或手动安装了 `huggingface_hub`，也可以用 `python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='lorneluo/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05', local_dir=r'.models\streaming-preview-zh-en')"` 替代前四条 `curl.exe` 命令。）

### 6.2 主模型 A：Qwen3-ASR 0.6B INT8（CPU 模式，二选一）

这是第三方转换的 ONNX INT8 模型，并非 Qwen 官方预量化 checkpoint。来源：[zengshuishui/Qwen3-ASR-onnx](https://modelscope.cn/models/zengshuishui/Qwen3-ASR-onnx/files)。

1. 创建模型目录：

```powershell
New-Item -ItemType Directory -Force .\.models\sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25\tokenizer | Out-Null
```

2. 在 ModelScope 页面进入 `model_0.6B`，下载 `conv_frontend.onnx`、`encoder.int8.onnx` 和 `decoder.int8.onnx`。
3. 将三个文件放入 `.models\sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25\`。
4. 在页面中进入 `tokenizer`，下载 `merges.txt`、`tokenizer_config.json` 和 `vocab.json`。
5. 将三个文件放入上述模型目录的 `tokenizer\` 文件夹。
6. 默认配置已经选择该模型（`"selected_model": "qwen3-asr-0.6b-int8-cpu"`），无需修改 `config\settings.json`。

### 6.3 主模型 B：Fun-ASR-Nano 2512（GPU 模式，二选一）

请确认已先完成 **6.1 共享基础组件**。随后下载 GPU 精修主模型 [FunAudioLLM/Fun-ASR-Nano-2512-hf](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf)（约 1.57 GiB）到 `.models\Fun-ASR-Nano-2512-hf\`（GPU 依赖 `requirements-gpu-cu128.lock` 已包含 `huggingface_hub`）：

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='FunAudioLLM/Fun-ASR-Nano-2512-hf', local_dir=r'.models\Fun-ASR-Nano-2512-hf')"
```

要首次启动就使用它，将 `config\settings.json`（或 `~/.vim2/settings.local.json`）中的模型改为：

```json
"selected_model": "fun-asr-nano-2512-gpu"
```

旧配置中的 `qwen3-asr-0.6b-fp16` / `qwen3-asr-1.7b-int8` 启动时也会自动迁移至此模式。

也可以启动后从托盘的“识别模型”菜单切换。

### 6.4 本地大模型文字润色（可选，CPU / GPU 共用同一份模型）

如果需要在语音识别定稿后进一步修正同音错别字、去除口癖，并将多要点口述内容整理为分段或编号列表，可以放置本地 `llama-server` 和 Qwen3 GGUF 小模型（不安装也不影响语音识别启动）。

1. **放置 `llama-server`（推理程序）**：
   - 从 [ggml-org/llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 下载 Windows x64 预编译包：
     - **纯 CPU 机器**：下载 `llama-b*-bin-win-cpu-x64.zip`（或 `avx2` 版），提取 `llama-server.exe` 与所有 `*.dll` 放入 `runtime\llama\`。
     - **NVIDIA GPU 机器（同时支持 CPU 与 GPU 切换）**：下载 `llama-b*-bin-win-cuda-12.4-x64.zip` 及对应的 `cudart-llama-bin-win-cuda-12.4-x64.zip`，提取 `llama-server.exe` 与所有 `*.dll`（含 `ggml-cuda.dll`、`cublas64_12.dll`、`cudart64_12.dll` 等）放入 `runtime\llama\`。

2. **下载并放置 GGUF 润色模型（CPU / GPU 共用同一份文件）**：

```powershell
New-Item -ItemType Directory -Force .\.models\llm-polish | Out-Null
# Qwen3-1.7B（约 1.06 GB；4GB 专卡全开推荐，自动控制卸载层数）
curl.exe -fL -o .\.models\llm-polish\Qwen3-1.7B-Q4_K_M.gguf "https://modelscope.cn/models/unsloth/Qwen3-1.7B-GGUF/resolve/master/Qwen3-1.7B-Q4_K_M.gguf"
# 可选高画质版 Qwen3-4B-Instruct-2507（约 2.50 GB；6GB+ 显卡或 CPU 高质量润色推荐）
curl.exe -fL -o .\.models\llm-polish\Qwen3-4B-Instruct-2507-Q4_K_M.gguf "https://modelscope.cn/models/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/master/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
```

（若使用 Hugging Face，可将上述地址替换为 `https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf`。）

3. **开启与切换**：
   - 启动 VIM2 后，右键托盘图标 → **“文字润色”**，可直接在 `关闭 / CPU / GPU` 之间即时切换，仅在后台重启 `llama-server`，无需重启 VIM2。
   - 也可以在 `config\settings.json`（或 `~/.vim2/settings.local.json`）中预设 `polish_device`（`off` / `cpu` / `gpu`）、`polish_model`（`qwen3-1.7b-q4`）和 `polish_timeout_ms`（默认 `10000`，已有配置不自动改写）。

### 6.5 公共场所模式（Whisper Mode）降噪与主讲人声纹模型（可选，CPU / GPU 共用）

在咖啡馆、办公室等背景杂音较多或停顿期间有旁人插话的环境下，可在托盘菜单开启 **“公共场所模式（轻声优先）”**，并可配合以下两个可选轻量模型（缺失时自动平滑降级，不影响启动或录音）：

1. **GTCRN 在线神经降噪模型**（约 523 KB，压制键盘、器皿、空调等平稳与非平稳底噪）→ `.models\gtcrn_simple.onnx`
2. **3D-Speaker CAM++ 中文声纹模型**（约 27 MB，用于主讲人声线锁定与停顿期旁人插话过滤）→ `.models\3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`

```powershell
curl.exe -fSL -o .\.models\gtcrn_simple.onnx "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
curl.exe -fSL -o .\.models\3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
```

放置后重启 VIM2 即可自动启用：`gtcrn_simple.onnx` 与 `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` 复用现有 `sherpa-onnx`，无需新增 Python 依赖，且零 GPU 显存占用。在托盘菜单点击 **“校准声纹”** 按悬浮条提示朗读（说完停顿 1 秒自动完成），即可一次完成本人声纹录入与麦克风响度自适应校准（仅保存不可逆特征向量至用户目录 `~/.vim2/speaker_profile.json`，不写入仓库目录、不保存原始录音）。

## 7. 检查安装

确保配置中选择的主识别模型已经下载，然后执行：

```powershell
$env:PYTHONPATH = "$PWD\app"
python -m vim2 --check
```

成功时显示 `VIM2 preflight check passed.`。失败时会列出缺少的依赖或模型文件，按提示修复后重新检查。

> **同时确认共享基础组件已就位**：`--check` 仅校验主识别模型与 Python 运行依赖，即使缺少实时流式预览模型和 Silero VAD 也会显示通过。请再执行以下命令确认 6.1 的 5 个文件全部输出 `True`：

```powershell
@(
  ".\.models\streaming-preview-zh-en\encoder.int8.onnx",
  ".\.models\streaming-preview-zh-en\decoder.onnx",
  ".\.models\streaming-preview-zh-en\joiner.int8.onnx",
  ".\.models\streaming-preview-zh-en\tokens.txt",
  ".\.models\silero_vad.onnx"
) | ForEach-Object { "{0} : {1}" -f (Test-Path $_), $_ }
```

## 8. 首次启动

1. 双击 `Start.cmd`。
2. 等待托盘中的 VIM2 图标变为绿色。
3. 打开记事本并点击输入位置。
4. 按一次右 Alt 开始录音，说话后再按一次右 Alt。
5. 等待识别，文字会自动粘贴到记事本。

录音期间按 Esc 可取消。如果 Windows 询问麦克风权限，请允许桌面应用访问麦克风。以后只需双击 `Start.cmd`。

## 9. 常见问题

- **双击后没有反应：** 打开 `runtime\vim2.log`，或重新执行“检查安装”中的命令查看错误。
- **Model is incomplete：** 模型目录、层级不正确或下载未完成；重点检查是否多套一层同名目录。
- **CUDA unavailable：** 执行 `nvidia-smi` 和 `python -c "import torch; print(torch.cuda.is_available())"`，更新驱动并重启；无 NVIDIA 显卡请改用 CPU 模型。
- **Hugging Face 下载失败：** 重新运行同一命令会复用已完成文件。也可在另一台联网电脑下载完整模型目录后复制到 `.models`。
- **CPU 模型仍报 GPU 错误：** 确认配置中的 `selected_model` 是 `qwen3-asr-0.6b-int8-cpu`。
- **录音时没有实时预览 / 说完等很久才出字：** 检查 `.models\streaming-preview-zh-en\` 下是否完整放入 `encoder.int8.onnx`、`decoder.onnx`、`joiner.int8.onnx`、`tokens.txt`，以及 `.models\silero_vad.onnx` 是否存在（按 6.1 下载）。缺少这两项时系统不会边说边出实时预览，只能等整段说完停顿并经过 Pass-2 离线精修后才一次性出字；也可以打开 `runtime\vim2.log`，确认日志中出现 `Pass-1 streaming preview loaded` 与 `Pass-1 Silero VAD loaded`。
- **文字润色菜单中 GPU 灰显或提示缺少模型：** 确认 `runtime\llama\llama-server.exe` 及 `ggml-cuda.dll` 等 DLL 已放入 `runtime\llama\`，且 `.models\llm-polish\` 下存在对应的 `.gguf` 文件（见 6.4）。润色服务不可用或超时时会自动静默回退至原始语音识别结果，不会丢失已说出的文字。
- **录音没有声音：** 右键 VIM2 托盘图标，在“麦克风”菜单查看当前输入，可临时选择其他麦克风或恢复“跟随 Windows 默认”。也可以在 Windows 的 **设置 > 系统 > 声音 > 输入** 中更改默认麦克风，下一次录音生效。请同时允许桌面应用访问麦克风。
