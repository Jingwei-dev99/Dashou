# Jev 开发环境与试用

如果只想听写中文并检查断句效果，完成前两步即可。测试使用系统合成语音，不需要麦克风、屏幕录制权限或云端 API 密钥。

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

完整运行还需要单独配置好的 JevMac `.runtime`，包括 qev、llama.cpp、OneJev 权重、视觉投影和分词器。将下面的示例路径替换为实际路径：

```bash
bash scripts/run_onejev.sh bench /path/to/JevMac/.runtime
```

该测试使用模拟画面和模拟的外部模型响应。确认本地路由正常后，按[安装与启动说明](docs/onejev.zh-CN.md#安装与启动-miniskydive-jev)配置签名、权限和支持图片输入的模型。桌面端选择 **Local** 使用本地语音识别。

[返回项目首页](README.md) · [断句参数、路由策略与测试结果](docs/onejev.zh-CN.md)
