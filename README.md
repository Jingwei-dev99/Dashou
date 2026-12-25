<p align="center">
  <img src="https://raw.githubusercontent.com/Jingwei-dev99/MiniSkydive-Jev/refs/heads/main/assets/jev-hero.svg" width="100%" alt="Jev · 用声音操作你的 Mac">
</p>

<p align="center">
  <strong>MiniSkydive-Jev</strong> 是一款面向 Apple Silicon Mac 的中文语音桌面助手。<br>
  不必切换窗口，直接开口提问、翻页，或让 Jev 把答案标在屏幕上。
</p>

<p align="center">
  <a href="README.zh-CN.md"><strong>快速开始</strong></a> ·
  <a href="docs/onejev.zh-CN.md#安装与启动-miniskydive-jev">安装桌面端</a> ·
  <a href="docs/onejev.zh-CN.md">模型与隐私设置</a> ·
  <a href="https://github.com/Jingwei-dev99/MiniSkydive-Jev/issues">反馈问题</a>
</p>

## 从「往下翻」到「帮我找」

读一份很长的产品说明时，你不需要先截图、切到聊天窗口，再描述自己看到的页面。

> **「往下翻一屏。」**

**本机操作。** 如果只是翻一屏，Jev 直接在 Mac 上完成，不需要把页面发给外部模型。

> **「往下翻，帮我找一下退款期限，圈出来。」**

**结合画面。** 这次，翻页只是第一步。Jev 可以结合滚动后的页面查找相关条款，再用屏幕标注指出位置。需要配置支持图片输入的模型。

> **「自然日和工作日有什么区别？」**

**纯文字回答。** 问题与当前画面无关时，Jev 可以只发送这次问题和简短提示，不附带截图或历史对话。

## 可以随时改口

任务还在进行时，你可以补充「只看年付方案」，也可以纠正「不对，我说的是月付」。Jev 会结合当前任务判断这句话的意思，不需要点击「继续」或「取消」。

- **连续说话**：Silero VAD 检测停顿，Qwen3-ASR-0.6B 通过 MLX 和 Metal 在本机转写中文。
- **判断下一步**：OneJev 在本机判断是否需要回应、是否修改当前任务，以及新请求该在本机处理、只发文字，还是结合画面处理。
- **没听清时**：跳过不确定的新请求；若已有任务，先冻结待执行的操作，继续监听下一句。需要立即停止时按 <kbd>Esc</kbd>，连按两次关闭连续监听。

## 在你的 Mac 上试试

目前提供**源码开发版**。可以先验证本地听写，再决定是否部署完整桌面助手。

1. **[试跑中文听写](README.zh-CN.md)**：准备 Apple Silicon Mac、`uv` 和 `ffmpeg`，下载语音模型后，用系统合成语音测试连续识别与断句。无需麦克风、录屏权限或云端 API 密钥。
2. **[验证 OneJev 路由](README.zh-CN.md#3-验证本地路由并安装桌面端)**：另行准备 JevMac `.runtime` 与 OneJev 权重。先用模拟画面检查分流，不操作真实桌面。
3. **[安装并启动 Jev](docs/onejev.zh-CN.md#安装与启动-miniskydive-jev)**：配置本机签名、macOS 权限和模型服务。首次体验建议使用不含敏感信息的窗口。

## 哪些数据会离开 Mac？

使用 **Local 语音识别 + HTTP 模型**时，Jev 在本机转写，不向外部模型发送原始录音。文字问答会发送问题，视觉任务或主动屏幕观察可能发送截图、任务目标和对话上下文。任务历史和部分画面也会保存在本机。

如果改用原生实时音视频服务，音频和画面可能直接发送给服务商，不经过上述本地语音判断。

活动记录会显示最近一轮的判断、耗时，以及向外部 HTTP 模型尝试发送的请求数和图片数。它不是计费清单。详见[数据流、配置与离线测试](docs/onejev.zh-CN.md)。

## 来源与许可

Jev 参考并基于 [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) 开发，由本仓库独立维护，沿用 [Apache 2.0 许可证](LICENSE)。
