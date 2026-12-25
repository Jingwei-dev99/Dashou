# Jev 开发环境与试用

**安装桌面版**：在 Apple Silicon Mac（macOS 15+）上双击 `Install-Jev.command`，或在项目目录执行 `bash Install-Jev.command`。之后直接打开 `~/Applications/MiniSkydive-Jev.app`。不必执行下方开发步骤，也不需要另装 JevMac 或 `ffmpeg`。[首次授权与安装检查](docs/onejev.zh-CN.md#安装与启动-miniskydive-jev)

以下是开发者分步测试流程。如果只想听写中文并检查断句效果，完成前两步即可。测试使用系统合成语音，不需要麦克风、屏幕录制权限或云端 API 密钥。

## 1. 准备 Python 环境

在 Apple Silicon Mac 上安装 `uv` 和 `ffmpeg`，确认系统有可用的普通话音色。在仓库根目录运行：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev,jev-asr]'
uv pip install --python .venv/bin/python --no-deps silero-vad
```

这里仅使用 `silero-vad` 包中的 ONNX 模型文件来检测语音起止。

## 2. 试跑连续语音识别

首次运行前需要联网下载 Qwen3-ASR-0.6B 8bit 权重（约 836 MB）。以下命令使用代码中指定的模型版本：

```bash
.venv/bin/python -c 'from huggingface_hub import snapshot_download; from skydive_agent.audio.asr import QWEN_REPO, QWEN_REVISION; snapshot_download(QWEN_REPO, revision=QWEN_REVISION, allow_patterns=["*.json", "*.txt", "*.safetensors"])'
.venv/bin/python scripts/bench_speech.py --live
```

检查两条连续的翻页指令是否分开，以及带停顿的长句是否保持完整。这个测试不会执行识别出的指令，也不衡量桌面操作耗时。

## 3. 验证本地路由并安装桌面端

已使用安装脚本的用户直接执行以下命令。若只完成了前两步，可先运行 `bash Install-Jev.command`，或在 `bench` 后传入现有 JevMac `.runtime` 路径。

```bash
bash scripts/run_onejev.sh bench
```

该测试使用模拟画面和模拟的外部模型响应。确认本地路由正常后，按[安装与启动说明](docs/onejev.zh-CN.md#安装与启动-miniskydive-jev)配置签名、权限和支持图片输入的模型。桌面端选择 **Local** 使用本地语音识别。

[返回项目首页](README.md) · [断句参数、路由策略与测试结果](docs/onejev.zh-CN.md)
