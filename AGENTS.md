# VIM2 Agent Guidelines (`AGENTS.md`)

本文件沉淀了 **VIM2** 项目的自动化开发、测试、每日巡检、产品工程及安全发布规范，供所有 Coding Agent 与新会话直接继承执行。

> **开源与可移植约定**：本仓库为公开开源项目。文档、代码、测试与提交记录中严禁包含个人用户名、本机绝对路径、真实口述/听写文本或任何私密信息，统一使用可移植路径引用（如 `<main-repo-dir>`、`.models`、`runtime\llama`、`runtime\vim2.log`、`%USERPROFILE%\.vim2\debug-recordings`、`%USERPROFILE%\.vim2\golden-eval`）。

---

## 1. 自动化技术 Bug 修复与上线流程

- **自主决策边界**：遇到明确的纯技术 Bug 或性能回退（不涉及需求变更或设计原则冲突）时，**不要询问是否修复**，直接自主执行完整修复、验证与候选部署流程。仅在涉及需求变更或设计原则冲突时向用户确认，最大限度减少用户负担。
- **隔离开发**：所有开发与测试必须在全新的独立 git `worktree` 分支中进行，严禁直接在 `master` 分支上修改或调试。
- **复用本地模型（严禁重新下载）**：在各 `worktree` 中通过 Windows 目录联接（junction）复用 `<main-repo-dir>\.models` 与 `<main-repo-dir>\runtime\llama`，同时保持各 `worktree` 的 `runtime\` 目录独立，用于隔离运行日志与临时状态；**绝对禁止重新下载模型**。
- **回归测试与真机验证**：
  - 每次修复必须补充聚焦的回归测试（regression tests），并在存在真实失败样本时针对真实样本进行验证。
  - 若运行中的 VIM2 实例占用显存（VRAM）或影响本地 GPU 性能验证，验证期间可干净地停止正在运行的 VIM2 实例，待候选版本部署完成后再自动重启。
- **候选版本可识别性**：每个推荐给用户手动确认的候选版本，必须在托盘菜单的「关于」（About）中清晰展示当前版本、分支与 commit 信息。
- **提交与切换部署**：
  1. 先在 `worktree` 分支提交已验证通过的改动，并在汇报中明确给出分支名、commit SHA 与回滚命令（`git checkout master`）。
  2. 如需释放分支引用，可在 `worktree` 中执行 detach HEAD，随后将 `<main-repo-dir>` 切换到该候选分支。
  3. 自动**从 `<main-repo-dir>` 目录**重启 VIM2（切勿让用户运行在 `worktree` 目录中）。
- **人工确认后再合并**：向用户汇报简洁的修复与验证摘要，等待用户明确确认后，再合并到本地 `master`。

---

## 2. 每日自动巡检与三阶段评估流程

- **巡检触发与数据源**：每日本地时间 `12:00`（开机时）自动执行巡检，扫描以下数据源中**自上次巡检以来的新增样本**：
  - `%USERPROFILE%\.vim2\debug-recordings`（`*-meta.json` / `*-raw.wav`）
  - `%USERPROFILE%\.vim2\golden-eval`（本地非 git 黄金评测集，若存在）
  - `runtime\vim2.log`
  - 若无新增样本，如实说明即可，不强行修改提示词或代码。
- **三阶段评估（以 4GB+ VRAM 性能基线为标准）**：
  - **Stage 1（音频前端）**：降噪/人声分离、说话人/声纹过滤、分段（segmentation）、流式预览 / `reference_text`、跨麦克风通用性（microphone-agnostic generality）、处理延迟。
  - **Stage 2（主 ASR）**：主转写输出（`raw_text`）、中英混读识别、同音字准确率、热词（hotwords）生效情况、重复幻觉抑制（repetition-hallucination suppression）以及解码循环停止触发器（decoding loop-stop triggers）。
  - **Stage 3（本地 LLM 润色）**：聚焦 `Qwen3-1.7B`，**不可仅评估当前启用或默认模式**，必须完整评估并横向对比**全部三种模式**——`faithful`（保守润色）、`readable`（流畅润色）、`ai_prompt`（AI 提示词润色）——重点考察：修改率、精简/去重效果、流畅度与逻辑性、忠实度（faithfulness）、回退/部分回退率（fallback / partial-fallback rate）、P50/P95 延迟以及 4GB 显存余量（VRAM headroom）。
- **发现问题即闭环**：若巡检定位到明确的纯技术 Bug 或性能回退，直接进入「1. 自动化技术 Bug 修复与上线流程」执行修复与验证，不要询问“是否需要修复”。

---

## 3. 产品与工程原则

- **本地润色模型聚焦**：主要面向 `Qwen3-1.7B` 进行优化与评测（跳过 `Qwen3-4B` 测试）。
- **润色模式与排序**：保持保守润色为默认模式，维护 3 个可选模式及其差异化提示词模板，严格保持以下顺序：
  1. `保守润色`（`faithful`，默认）
  2. `流畅润色`（`readable`）
  3. `AI 提示词润色`（`ai_prompt`）
- **硬件基线与开源通用性**：作为开源项目，面向 4GB+ VRAM GPU 与跨麦克风通用性（microphone-agnostic generality）持续优化，避免针对单一设备过拟合。
- **ASR 重复幻觉处理**：在面向用户的输出中自动、静默地抑制 ASR 重复幻觉，同时在 `runtime\vim2.log` 中如实记录原始幻觉内容与抑制详情，确保问题可追踪、可复盘。
- **本地黄金评测集**：精选并脱敏的评测样本统一存放在仓库外部（`%USERPROFILE%\.vim2\golden-eval`），严禁提交或推送到 git 仓库。
- **延后范围（Deferred Scope）**：超长录音的外部技能接入、结构化总结与内容深化等功能暂延后，留待后续专题讨论，不在常规修复或巡检中擅自引入。

---

## 4. 安全、隐私与发布红线

- **合并红线**：未经用户明确确认，严禁合并到 `master`（除非用户针对纯文档类改动明确批准直接合并）。
- **推送红线**：严禁自动 `git push` 到远程仓库；仅在用户明确要求时执行推送，且**仅推送 `master`**（严禁推送任何临时功能分支或候选分支）。
- **推送前隐私审计**：任何远程推送前，必须对完整 diff 执行严格的隐私审计，确保零个人数据、零真实口述/听写摘录、零本机用户名或绝对路径、零密钥或敏感凭据。
