# OneJev 本地智能路由（macOS）

## OneJev 统一语音判断（2026-12-25）

适用搭手 Local 语音和 HTTP 模型。普通启动默认使用 `[agent].interaction_mode = "enforce"`，无需 `trial`。每句最终转写由本机 OneJev 的 `decide()` 结合上下文判断是否回应、与原任务的关系和新任务的执行路径。新任务直接复用该路径，不再并行运行旧语音路由。停止或部分报时请求可能由同一模型再做一次语义复核。原生实时音视频不经此入口。

回退时将 `config.toml` 的 `interaction_mode` 改为 `"shadow"` 并完全退出重开；此时判断只记录，**旧流程仍会执行，可能向配置的模型发送转写、历史和截图**。`off` 关闭联合判断，保留旧路由。`SKYDIVE_INTERACTION_MODE` 可显式覆盖配置；兼容入口 `trial` 强制本次使用 `enforce`。关闭 OneJev 路由时联合判断也会停用。

语音判断不弹出决策卡片，也不需要点击继续或取消。活动记录里只读显示上一轮的识别耗时、判断耗时、关系、路径、分数、处置及外发统计。计数是非本机模型的发送尝试，包含重试，不含本机 OneJev、ASR、独立后台任务或浏览器流量；不是计费凭证。`[Interaction]`、`[Interaction HTTP]` 和 `[Action]` 日志记录元数据。已接受任务的原有历史、截图和其他运行日志仍可能包含敏感内容。

### 生效模式下的行为

- 检测到语音先冻结待执行的桌面操作。中间转写不写进活动任务，也不提前调用视觉模型。最终判定为无关对话时先检查前台应用和画面；有明显变化则维持暂停。模型无法仅凭文字可靠辨认说话者。
- 补充或纠正沿用原任务编号和原路由：纯文字仍只发文字，视觉任务结合当前画面与回执重新规划。本地单步操作、路径尚未确定或等待回执时，不自动重放，也不升级为视觉请求。已提交给系统的动作不可撤回。
- 取消候选会再次判断是否是直接停止指令，避免把转述当成命令。**需要立即停下时按 Esc**，双 Esc 关闭连续监听。遇到不确定、识别异常或模型超时，空闲时跳过本轮；有任务时冻结旧操作，仍监听下一句。明确的补充或纠正会重新规划，新任务可替换旧任务，取消可结束任务。沉默或闲聊不会放行已冻结的操作。
- 默认浏览器操作通过 macOS 查找系统 HTTPS 处理程序并验证前台应用，不传入网址。`interaction_browser = false` 可停用。指定其他浏览器、搜索网页或多步骤操作不等同于单独启动默认浏览器。此版本不保证任意应用都能在本机解析。
- `onejev_interaction_timeout_s = 1.0` 是交互决策总预算（包含停止复核），与原路由的 350 ms 限时分开。`interaction_preview = true` 在停顿时本地预判，只复用相同停顿、转写、前台和任务版本的结果。`interaction_endpoint = false` 默认不试验语义收句；开启后需同时启用预判，可能延长不确定句尾或缩短已确认的报时、日期请求。
- `[asr].local_context` 可选填简短的本机专名提示，如 `"OneJev MiniSkydive Hackathon"`，默认空。不会读取屏幕自动造词表或对转写做强制替换。配置变更需重启。

### 离线复测

先退出桌面端，使用已准备好的运行时。在两个终端中分别从仓库根目录启动模型与执行评估；结束后在第一个终端按 Ctrl+C。

```bash
# 终端一
SKYDIVE_ONEJEV_PORT=19791 bash scripts/serve_onejev.sh "$(<"$HOME/Library/Application Support/MiniSkydive-Jev/onejev-runtime")"
```

```bash
# 终端二
.venv/bin/python scripts/eval_jev_admission.py --port 19791
.venv/bin/python scripts/bench_interaction.py --port 19791 --split validation
.venv/bin/python scripts/bench_speech.py --compare-context
```

前两项用合成转写调用本机模型，不读麦克风、不执行动作；最后一项用合成语音对比固定词表，单独运行即可。详见[优化方案与实测进展](dashou-interaction-plan.zh-CN.md)。

## 原有路由（键盘输入及回退模式）

搭手桌面会话在本机用 OneJev 1.6 0.8B 对完整请求分类。不再按固定句式匹配快捷动作，也不先用正则猜测意图。以下为 HTTP 模型路径；原生实时音视频和进行中的显式监控不走这个分类器。

- **本地语义分类**：同一请求中，`choice` 从完整意图集合选一类，`veto` 独立判断是否应拒绝单步操作。分类置信度默认至少 0.90；执行翻页、清除标注还要求目标为 macOS 且否决分数低于 0.30。Harness 只把受支持的类别转成单次上下翻页、清除助手标注、查询本地时间或日期。模型不能直接提供命令、坐标或授权决定。
- **独立知识问答**：如“什么是量子计算？”判定为纯文本后，仅向配置的模型发送简短系统提示和这次问题，不带历史画面或对话。结果只作为回答展示，不解析为桌面动作。该轮不再调用慢模型或预热历史。
- **看图或操作**：“点击个人”“往下滑看具体的详情”直接走原视觉流程。只在第一步为只读问答、成功输出 `say` 和 `done` 时，才允许 OneJev 根据问题和回答判断是否省去慢复核。它不校验回答的事实准确性。执行过 GUI、出错或仍有显式监控事项时，不能用此判断结束任务。
- **边说边识别**：半句话不再按关键词打开应用、打开网址或清除标注。空闲时的云端提前请求只在 OneJev 判断屏幕问题已说完整后放行，提前返回的模型指令只允许回答或不动作。半句分数不足或超时就等最终转写；最终指令独立处理，不会被半句判定丢弃。已有任务中的语音更新沿用原逻辑。
- **空闲画面**：继续检查最新构建/测试失败、等待授权两类事件。显式监控不受编程事件分类器否决。

## 中文连续语音

搭手桌面端选择 **Local** 时只使用 Qwen3-ASR-0.6B 8bit（Apple Silicon，MLX + Metal）。模型只从本机缓存读取，无法加载时会报错，不会换用其他引擎或切换至云端。`/health` 的 `asr_model` 应为 `local:qwen3-asr-0.6b-8bit`。`config.toml` 中 `[asr].local_language = "zh"` 选择中文，改回 `""` 可自动判断。显式的 `language` 优先级更高。`model` 是远端 API 的模型名，不控制本地引擎。

安装脚本已包含本地语音。若只想在已有 `.venv` 里单独补装语音依赖和指定版本的权重（约 836 MB），从项目根目录执行：

```bash
uv pip install --python .venv/bin/python -e '.[jev-asr]'
uv pip install --python .venv/bin/python --no-deps silero-vad==6.3
.venv/bin/python scripts/prepare_jev_models.py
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

安装后在仓库根目录运行，默认读取安装时保存的运行时路径。也可将已有 JevMac `.runtime` 作为第二个参数，或设置环境变量 `ONEJEV_RUNTIME`。回放脚本不下载权重，默认使用 Metal 自动选设备，可设 `JEV_METAL=0` 对照 CPU。

```bash
bash scripts/run_onejev.sh bench
```

`bench` 不启动 App、不读实际桌面、不连外部模型。它发送模拟 JPEG 和变化元数据，经过真实会话处理器及本地 OneJev，使用返回 `noop` 的计数替身代替外部快模型。每个样本都是全新空闲会话，变化率固定为 25%，因此测的是已过上游变化筛选的候选帧，不是长期使用的节费比例。脚本先预热，再分别输出 16 个校准样本和 12 个独立中英文样本的统计。`dispatch_ms` 从会话收到帧开始，到计数替身收到请求为止，不包括屏幕采集、等待下一帧、外部模型生成与 UI 展示。

本机 M4 Pro，608×144 JPEG，阈值 0.65：校准集 16 次候选触发降为 6 次，6 个事件均命中；独立集 12 次降为 5 次，6 个事件命中 5 个，没有误报，触发延迟 P50 171.4 ms、P95 182.4 ms。漏掉“需要你的确认才能继续：应用修改？”。分数不是概率保证。不能据此承诺真实 IDE 的召回率或 500 ms 内获得云端答复。

`bench` 最后回放相同的 22 条最终转写，分别关闭和开启语义路由，两组都禁用旧快捷匹配器。若本地服务已启动，可单独运行 `.venv/bin/python scripts/bench_onejev.py --router --port 8791`。一次 M4 Pro 回放中，11 条在本地完成，3 条只发文本，8 条进入视觉流程（其中 7 条继续复核）。模拟模型请求从 44 次降为 18 次；预热后 22 次路由判断 P50 144 ms、P95 165.9 ms。使用固定的模拟回答和空操作执行器，未测试真实云端耗时、费用、语音或 GUI 成功率；不包括半句、后台观察和缓存预热。低置信度的知识问题也可能走视觉路径，例如一次测试中的“电池为什么会老化”。

## 安装与启动搭手

适用于 Apple Silicon Mac（macOS 15+，原生 arm64 终端）。请把源码放在主目录下准备长期保留的位置。双击根目录的 `Install-Dashou.command`，或在该目录的终端运行：

```bash
bash Install-Dashou.command
```

首次安装需要联网访问 GitHub、PyPI 和 Hugging Face。脚本会复用已有 `uv` 或下载并校验临时版本，准备 Python 3.12 环境、Silero、Qwen3-ASR、OneJev、llama.cpp，随后配置本机签名、编译安装。模型合计约 1.9 GB，另需依赖和编译空间。无需 Homebrew、独立 JevMac 安装或用于回放测试的 `ffmpeg`。安装不会启动监听或自动授予系统权限。

- **缺少开发工具**：运行 `xcode-select --install`，按系统提示完成安装，再运行脚本。
- **下载中断**：检查网络后重新运行。模型固定版本，已缓存的文件可复用。请使用默认的 Hugging Face 缓存，避免 Finder 启动时找不到语音模型。
- **已有 JevMac**：默认复用已登记的运行时，不向其中安装依赖。首次指定可用 `ONEJEV_RUNTIME="/path/to/JevMac/.runtime" bash Install-Dashou.command`。原目录已丢失时，使用 `ONEJEV_RUNTIME="$HOME/Library/Application Support/MiniSkydive-Jev/runtime" bash Install-Dashou.command` 创建独立运行时。
- **安装后自检**：运行 `bash Install-Dashou.command --check`。离线检查 OneJev 文件与工具、Silero、Qwen 的 Metal 加载、应用签名和关联源码路径；不启动助手，不验证云端、权限或实际桌面操作。
- **更新**：完全退出搭手，原位置更新源码，再运行同一安装脚本。保留登录钥匙串中的本地证书及应用支持目录，不要用 `sudo` 安装。
- **从旧版升级**：脚本会先核对签名，再将 `~/Applications/MiniSkydive-Jev.app` 更新为 `~/Applications/搭手.app`。应用标识、数据目录和历史记录沿用旧版，无需迁移密钥。若系统再次提示授权，请选择「搭手」。

已安装时，直接打开 `~/Applications/搭手.app`，或在仓库根目录执行 `bash scripts/run_onejev.sh app`。菜单栏带 **搭手** 字样。请勿从 `app/build/MiniSkydive.app`、原版 DMG 或 `start_app.sh` 启动搭手。

1. 首次使用请在系统设置 → 隐私与安全性 → 屏幕与系统音频录制里选择 **搭手**，按提示退出并重新打开。麦克风用于语音，辅助功能用于桌面控制，按需要授权。无需移除或重设原版的权限。
2. 搭手的 `ai.miniskydive.jev` 身份、用户偏好、凭据与历史独立。请在搭手界面或 `~/Library/Application Support/MiniSkydive-Jev/.env.local` 单独配置支持图片的 HTTP VLM。它不会复制原版的 API 密钥。搭手后端默认使用 8792，OneJev 使用 8791，原版保留 8790。首次语音启动可能需要下载模型。
3. Finder 启动、权限重启都会启动搭手本地服务，不需要保持终端打开。日志位于 `~/Library/Logs/MiniSkydive-Jev/brain.log`。请保留源码和运行时目录，这是本机开发版，并非可分发的独立安装包。
4. 请先用无敏感信息的桌面测试。应用会保存画面历史，放行的画面、用户的主动请求等可能发送给配置的模型。不要同时让两个版本操作桌面，它们仍共用系统输入设备与快捷键。

### 手动签名和编译（仅开发者）

已使用 `Install-Dashou.command` 的用户无需重复执行。若已自行准备好 Python 环境、语音模型和 JevMac，第一条在用户登录钥匙串创建专用自签代码签名身份，不更改系统信任或原版授权；本地指纹保存在搭手支持目录的 `signing.sha1` 中。第二条编译并安装到用户应用目录。

```bash
bash app/scripts/setup_jev_signing.sh
bash app/scripts/install_jev.sh /path/to/JevMac/.runtime
```

以后更新，先退出搭手，再执行：

```bash
bash app/scripts/install_jev.sh
```

更新会校验证书和旧版本的签名要求，不会回退到临时签名。不要删除钥匙串中的 `MiniSkydive-Jev Local Development` 或指纹记录；换证、迁移设备或系统重新要求授权时，可能需要再次授权。脚本优先使用本机可用的 26.5 SDK，也可显式指定 `SDKROOT`。

## 行为与配置

- `SKYDIVE_ONEJEV_PORT` 或 `config.toml` 的 `[agent].onejev_port`：0 为关闭（默认）。一键脚本设为 8791。只向 `127.0.0.1` 请求 `/v1/systemone`，不走环境代理，不跟随重定向。已有 qev 时可只给 MiniSkydive 后端设置端口，无需重复启动。
- 在仓库 `config.toml` 的 `[agent]` 下设置 `onejev_router = false` 并重启后端即可只保留空闲观察过滤。请求路由默认开启，`onejev_route_threshold = 0.90`。默认语音联合判断超时后不放行该轮。键盘和回退模式的 `route()` 采用 `onejev_route_timeout_s = 0.35`，输入不确定或本地判断失败时，**可能携带画面和历史进入视觉流程**。日志中 `[Interaction]` 记录联合判断，`[OneJev route]` 记录旧路由或辅助检查。
- 空闲观察用 `[agent].onejev_threshold` 默认 0.65，两个分数取最大值。`[agent].onejev_timeout_s` 默认 1.5 秒。超时、无效响应或本地服务异常均跳过本次主动唤醒，不因故障转发。独立回放使用代码默认值，不读取 `.env.local`。
- 空闲观察仍受 `proactive_screen_watch`、Live、语音、Esc、动作冷却、变化比例和退避限制。默认上游间隔 0.6 秒、变化率 3%；小面积或短时变化可能根本不进入分类器。每个会话最多一个推理请求和一个最新待判帧。局部测试图片未缩小；大图提交给 OneJev 前最长边缩至 960，放行后仍给上游原帧。
