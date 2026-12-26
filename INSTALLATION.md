# VIM2 Windows 安装手册

本手册面向第一次安装 Python 程序的用户，请按顺序操作。

> 当前版本支持 Windows 10/11 x64。macOS 支持正在路上。

## 1. 选择模型

第一次只需安装一个模型：

| 模型 | 需要 NVIDIA 显卡 | 放置目录 | 建议 |
|---|---|---|---|
| Qwen3-ASR 0.6B INT8 (CPU) | 否 | `.models\sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25` | 无 NVIDIA 显卡 |
| Fun-ASR-Nano 2512 (GPU) | 是（4GB+） | `.models\Fun-ASR-Nano-2512-hf` | 推荐，响应更快、中英混说质量高 |

两种模式共用可选的实时流式预览模型（`.models\streaming-preview-zh-en`）与 Silero VAD（`.models\silero_vad.onnx`）。VIM2 启动时不会自动下载模型，目录名称和层级必须与上表一致。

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
python -c "import torch, torchaudio, transformers, sherpa_onnx; print('PyTorch:', torch.__version__); print('CUDA 可用:', torch.cuda.is_available())"
```

GPU 模式必须显示 `CUDA 可用: True`。如果显示 `False`，请确认使用 NVIDIA 驱动并重启电脑。

## 6. 下载并放置模型

先创建模型总目录：

```powershell
New-Item -ItemType Directory -Force .\.models | Out-Null
```

只执行所选模型对应的小节。

### A. 默认 0.6B INT8 CPU 模型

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

### B. Fun-ASR-Nano 2512 GPU 模型与共享流式组件

需要放置三组本地模型（总计约 1.73 GiB）：
1. **GPU 精修主模型**：[FunAudioLLM/Fun-ASR-Nano-2512-hf](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) → `.models\Fun-ASR-Nano-2512-hf\`
2. **CPU 流式预览模型**：[X-ASR-zh-en 480ms INT8](https://huggingface.co/lorneluo/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05) → `.models\streaming-preview-zh-en\`
3. **Silero VAD**：`silero_vad.onnx`（~0.6 MiB）→ `.models\silero_vad.onnx`

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='FunAudioLLM/Fun-ASR-Nano-2512-hf', local_dir=r'.models\Fun-ASR-Nano-2512-hf')"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='lorneluo/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05', local_dir=r'.models\streaming-preview-zh-en')"
python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx', r'.models\silero_vad.onnx')"
```

要首次启动就使用它，将 `config\settings.json`（或 `~/.vim2/settings.local.json`）中的模型改为：

```json
"selected_model": "fun-asr-nano-2512-gpu"
```

旧配置中的 `qwen3-asr-0.6b-fp16` / `qwen3-asr-1.7b-int8` 启动时也会自动迁移至此模式。

也可以启动后从托盘的“识别模型”菜单切换。

## 7. 检查安装

确保配置中选择的模型已经下载，然后执行：

```powershell
$env:PYTHONPATH = "$PWD\app"
python -m vim2 --check
```

成功时显示 `VIM2 preflight check passed.`。失败时会列出缺少的依赖或模型文件，按提示修复后重新检查。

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
- **录音没有声音：** 右键 VIM2 托盘图标，在“麦克风”菜单查看当前输入，可临时选择其他麦克风或恢复“跟随 Windows 默认”。也可以在 Windows 的 **设置 > 系统 > 声音 > 输入** 中更改默认麦克风，下一次录音生效。请同时允许桌面应用访问麦克风。
