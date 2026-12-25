# OneJev 本地智能路由（macOS）

Jev 版的 MiniSkydive 桌面会话在本机用 OneJev 1.6 0.8B 对完整请求分类。不再按固定句式匹配快捷动作，也不先用正则猜测意图。以下为 HTTP 模型路径；原生实时音视频和进行中的显式监控不走这个分类器。

- **本地语义分类**：同一请求中，`choice` 从完整意图集合选一类，`veto` 独立判断是否应拒绝单步操作。分类置信度默认至少 0.90；执行翻页、清除标注还要求目标为 macOS 且否决分数低于 0.30。Harness 只把受支持的类别转成单次上下翻页、清除助手标注、查询本地时间或日期。模型不能直接提供命令、坐标或授权决定。
- **独立知识问答**：如“什么是量子计算？”判定为纯文本后，仅向配置的模型发送简短系统提示和这次问题，不带历史画面或对话。结果只作为回答展示，不解析为桌面动作。该轮不再调用慢模型或预热历史。
- **看图或操作**：“点击个人”“往下滑看具体的详情”直接走原视觉流程。只在第一步为只读问答、成功输出 `say` 和 `done` 时，才允许 OneJev 根据问题和回答判断是否省去慢复核。它不校验回答的事实准确性。执行过 GUI、出错或仍有显式监控事项时，不能用此判断结束任务。
- **边说边识别**：半句话不再按关键词打开应用、打开网址或清除标注。空闲时的云端提前请求只在 OneJev 判断屏幕问题已说完整后放行，提前返回的模型指令只允许回答或不动作。半句分数不足或超时就等最终转写；最终指令独立处理，不会被半句判定丢弃。已有任务中的语音更新沿用原逻辑。
- **空闲画面**：继续检查最新构建/测试失败、等待授权两类事件。显式监控不受编程事件分类器否决。

## 中文连续语音

Jev 版桌面端选择 **Local** 时只使用 Qwen3-ASR-0.6B 8bit（Apple Silicon，MLX + Metal）。模型只从本机缓存读取，无法加载时会报错，不会换用其他引擎或切换至云端。`/health` 的 `asr_model` 应为 `local:qwen3-asr-0.6b-8bit`。`config.toml` 中 `[asr].local_language = "zh"` 选择中文，改回 `""` 可自动判断。显式的 `language` 优先级更高。`model` 是远端 API 的模型名，不控制本地引擎。

在新机器上，从项目根目录运行一次以下命令安装依赖并缓存指定版本的权重（约 836 MB），然后重新打开 Jev：

```bash
uv pip install --python .venv/bin/python -e '.[jev-asr]'
.venv/bin/python -c 'from huggingface_hub import snapshot_download; from skydive_agent.audio.asr import QWEN_REPO, QWEN_REVISION; snapshot_download(QWEN_REPO, revision=QWEN_REVISION, allow_patterns=["*.json", "*.txt", "*.safetensors"])'
```

Silero 保留开口前 192 ms 的音频，起音阈值 0.50、说话中维持阈值 0.35。检测到 192 ms 静音时在本地预识别，继续说话则废弃这次结果。“停止”等按 320 ms 收句，一般停顿（含翻页、清空标注）按 512 ms；“请帮我把”“不要”“然后”等未说完的句尾、不明确的一两个汉字延至 864 ms。以上是静音阈值，不是意图判断或从发声到执行的总延迟。设置 `[vad].adaptive_endpoint = false` 可恢复固定 `hangover_ms`。按键说话仍按松开按键结束。

本机复测需要已缓存的 Qwen3-ASR、Silero、macOS 中文音色和 `ffmpeg`，不访问麦克风或云端，不执行识别出的指令：

```bash
.venv/bin/python scripts/bench_speech.py --baseline
.venv/bin/python scripts/bench_speech.py
.venv/bin/python scripts/bench_speech.py --live
```

可用 `--voice 'Reed (Chinese (China mainland))'` 更换音色，`--pause 400` 指定句中停顿。`--baseline` 只切换为原来的固定断句和自动语言，仍使用 Qwen。`exact` 要求整句未拆分且去标点后的文字完全正确；`cer` 按拼接后的文字计算字符错误率。Tingting、Flo、Reed 三种合成音色各 16 条，18 条有 400 ms 句中停顿。M4 Pro 本地对照测试中，Qwen 整句正确 41/48，误拆 0 次，字符错误 19/381。合成测试不反映真实口音、环境噪声或端到端操作耗时。

`--live` 按每 40 ms 一包的节奏连续传入 24 kHz 合成音频，覆盖两条独立翻页命令、停顿 400 ms 的费用查询、停顿 650 ms 的否定句。只检查转写、断句和说完到最终转写的时间，禁用提前执行、桌面动作及外部模型。

## OneJev 离线复测

在仓库根目录运行，第二个参数指向已经跑通的 JevMac `.runtime`。也可把路径设为环境变量 `ONEJEV_RUNTIME`。需要 MiniSkydive 的 `.venv`、macOS 字体和 JevMac 原有的 qev 虚拟环境、llama-b13368、Q8_0 权重、F16 投影及分词器缓存。脚本不下载权重，默认使用 Metal 自动选设备，可设 `JEV_METAL=0` 对照 CPU。

```bash
bash scripts/run_onejev.sh bench /path/to/JevMac/.runtime
```

`bench` 不启动 App、不读实际桌面、不连外部模型。它发送模拟 JPEG 和变化元数据，经过真实会话处理器及本地 OneJev，使用返回 `noop` 的计数替身代替外部快模型。每个样本都是全新空闲会话，变化率固定为 25%，因此测的是已过上游变化筛选的候选帧，不是长期使用的节费比例。脚本先预热，再分别输出 16 个校准样本和 12 个独立中英文样本的统计。`dispatch_ms` 从会话收到帧开始，到计数替身收到请求为止，不包括屏幕采集、等待下一帧、外部模型生成与 UI 展示。

本机 M4 Pro，608×144 JPEG，阈值 0.65：校准集 16 次候选触发降为 6 次，6 个事件均命中；独立集 12 次降为 5 次，6 个事件命中 5 个，没有误报，触发延迟 P50 171.4 ms、P95 182.4 ms。漏掉“需要你的确认才能继续：应用修改？”。分数不是概率保证。不能据此承诺真实 IDE 的召回率或 500 ms 内获得云端答复。

`bench` 最后回放相同的 22 条最终转写，分别关闭和开启语义路由，两组都禁用旧快捷匹配器。若本地服务已启动，可单独运行 `.venv/bin/python scripts/bench_onejev.py --router --port 8791`。一次 M4 Pro 回放中，11 条在本地完成，3 条只发文本，8 条进入视觉流程（其中 7 条继续复核）。模拟模型请求从 44 次降为 18 次；预热后 22 次路由判断 P50 144 ms、P95 165.9 ms。使用固定的模拟回答和空操作执行器，未测试真实云端耗时、费用、语音或 GUI 成功率；不包括半句、后台观察和缓存预热。低置信度的知识问题也可能走视觉路径，例如一次测试中的“电池为什么会老化”。

## 安装与启动 MiniSkydive-Jev

已安装时，直接打开 `~/Applications/MiniSkydive-Jev.app`，或在仓库根目录执行 `bash scripts/run_onejev.sh app`。菜单栏带 **Jev** 字样。请勿从 `app/build/MiniSkydive.app`、原版 DMG 或 `start_app.sh` 启动 Jev 版。

1. 首次使用请在系统设置 → 隐私与安全性 → 屏幕与系统音频录制里选择 **MiniSkydive-Jev**，按提示退出并重新打开。麦克风用于语音，辅助功能用于桌面控制，按需要授权。无需移除或重设原版的权限。
2. Jev 版的 `ai.miniskydive.jev` 身份、用户偏好、凭据与历史独立。请在 Jev 界面或 `~/Library/Application Support/MiniSkydive-Jev/.env.local` 单独配置支持图片的 HTTP VLM。它不会复制原版的 API 密钥。Jev 后端默认使用 8792，OneJev 使用 8791，原版保留 8790。首次语音启动可能需要下载模型。
3. Finder 启动、权限重启都会启动 Jev 本地服务，不需要保持终端打开。日志位于 `~/Library/Logs/MiniSkydive-Jev/brain.log`。请保留源码和 JevMac 目录，这是本机开发版，并非可分发的独立安装包。
4. 请先用无敏感信息的桌面测试。应用会保存画面历史，放行的画面、用户的主动请求等可能发送给配置的模型。不要同时让两个版本操作桌面，它们仍共用系统输入设备与快捷键。

### 首次部署和后续更新

以下命令只需在新机器首次安装时执行。第一条在用户登录钥匙串创建专用自签代码签名身份，不更改系统信任或原版授权；本地指纹保存在 Jev 支持目录的 `signing.sha1` 中。第二条编译并安装到用户应用目录。

```bash
bash app/scripts/setup_jev_signing.sh
bash app/scripts/install_jev.sh /path/to/JevMac/.runtime
```

以后更新，先退出 Jev 版，再执行：

```bash
bash app/scripts/install_jev.sh
```

更新会校验证书和旧版本的签名要求，不会回退到临时签名。不要删除钥匙串中的 `MiniSkydive-Jev Local Development` 或指纹记录；换证、迁移设备或系统重新要求授权时，可能需要再次授权。脚本优先使用本机可用的 26.5 SDK，也可显式指定 `SDKROOT`。

## 行为与配置

- `SKYDIVE_ONEJEV_PORT` 或 `config.toml` 的 `[agent].onejev_port`：0 为关闭（默认）。一键脚本设为 8791。只向 `127.0.0.1` 请求 `/v1/systemone`，不走环境代理，不跟随重定向。已有 qev 时可只给 MiniSkydive 后端设置端口，无需重复启动。
- 在仓库 `config.toml` 的 `[agent]` 下设置 `onejev_router = false` 并重启后端即可只保留空闲观察过滤。请求路由默认开启，`onejev_route_threshold = 0.90`，`onejev_route_timeout_s = 0.35`（单次判断）。输入不确定或本地判断失败时，**完整用户请求会回到原视觉流程，可能携带画面和历史**；未完成的回答保留原复核策略。日志中搜索 `[OneJev route]` 可看到检查类别、分数、耗时或错误类别。
- 空闲观察用 `[agent].onejev_threshold` 默认 0.65，两个分数取最大值。`[agent].onejev_timeout_s` 默认 1.5 秒。超时、无效响应或本地服务异常均跳过本次主动唤醒，不因故障转发。独立回放使用代码默认值，不读取 `.env.local`。
- 空闲观察仍受 `proactive_screen_watch`、Live、语音、Esc、动作冷却、变化比例和退避限制。默认上游间隔 0.6 秒、变化率 3%；小面积或短时变化可能根本不进入分类器。每个会话最多一个推理请求和一个最新待判帧。局部测试图片未缩小；大图提交给 OneJev 前最长边缩至 960，放行后仍给上游原帧。
