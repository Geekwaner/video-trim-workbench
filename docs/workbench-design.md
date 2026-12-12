# 视频商业信息裁剪统一操作工作台 — Agent 执行设计规范

> **文档用途**：自包含技术与交互设计文档，供接手开发的 Agent 直接在工作区 `D:\coding\video-trim-workbench` 内按规范实施，不依赖任何历史对话记忆。  
> **目标**：打造一个**零前端构建依赖、双击启动、本地/局域网可用**的 Web 操作工作台（默认 `http://127.0.0.1:8788`），覆盖日常任务发起、API Key 安全放置与连通性测试、精简参数配置、实时结构化日志排查、人工抽审高风险视频与历史评测看板。

---

## 1. 工作区基线与绝对红线

### 1.1 已有核心资产（直接复用，勿重复造轮子）

工作区 `D:\coding\video-trim-workbench` 已完成 Phase 1 批处理流水线与既有压测工具：

| 路径 | 职责 | 本次集成方式 |
| :--- | :--- | :--- |
| `remove-commerce-overlays/references/workflow.json` | 业务规则与裁剪阈值 SSOT（小黄车、具体商品价格、运费险、缓冲与风控阈值） | **只读**，前端提供只读参考面板 |
| `config/pipeline.yaml` | 流水线运行时配置（DeepSeek API、FunASR、视觉漏斗、渲染、并发） | 读写非敏感配置（绝不写 API Key） |
| `engines/`（`_runtime.py`, `probe.py`, `cut.py`） | 加固后的底层探测、NVENC 槽位锁、混合 seek 渲染与 A/V 同步硬校验 | 直接复用 |
| `pipeline/`（`config.py`, `runner.py`, `vision_funnel.py`, `asr_service.py`, `llm_client.py`, `plan_engine.py`, `render_verify.py`） | Phase 1 异步批处理核心包 | 轻量接入 `pipeline/logging_hub.py` 与 `.secrets/api.env` 加载 |
| `eval/benchmark_grid.py` | 样片多网格（`1x1 / 2x2 / 3x2 / 4x2`）对照评测器 | 由工作台发起并展示 `eval_report.json` |
| `cli.py` | 统一 CLI（`check-env` / `selftest` / `run-video` / `run-batch` / `eval-grid`） | 新增 `serve-ui` 子命令 |
| `bench/monitor.py` | 跨平台 CPU / RAM / GPU / NVENC / 磁盘采样器 | 直接复用其采样类给工作台提供底部硬件遥测 |
| `bench/workbench.py` & `bench/workbench.html` | 既有性能压测监控台（浅色卡片风参考模板） | **保持独立可用，不破坏** |

### 1.2 绝对红线与明确不做项（Non-Goals）

1. **禁止修改 `remove-commerce-overlays/` 内的任何文件**（保持原始技能包只读干净）。
2. **禁止破坏 `bench/workbench.py` 原有压测功能**；新工作台独立建在 `web_ui/` 目录。
3. **API Key 零泄露**：API Key 仅写入 `.secrets/api.env`（同步加入 `.gitignore`），**绝不写入 `config/pipeline.yaml`**，GET 接口永不回传明文 Key，日志中枢必须强制脱敏。
4. **明确不做项（Out of Scope，本次禁止生成对应 UI 与接口）**：
   - ❌ **不做「一键清 API / ASR 缓存」功能**（前端不生成清理缓存按钮，后端不实现缓存清理接口）；
   - ❌ **配置页不生成「视觉漏斗参数」编辑表单**（粗扫 fps、闪现雷达、去重阈值、精定位窗口等参数继续保留在 `config/pipeline.yaml` 内部管理，配置中心不渲染这些输入框）。

---

## 2. 总体架构与技术栈

- **后端**：Python 3.10+ 原生 `ThreadingHTTPServer`（零额外 Web 框架依赖），支持：
  - REST JSON API（任务控制、配置读写、密钥管理、人工审核）；
  - 双路 SSE（Server-Sent Events）：`/api/stream` 推送任务进度与硬件遥测（运行中 `0.5s`，空闲 `1.5s`）；`/api/logs/stream` 毫秒级实时推送结构化日志；
  - HTTP `206 Partial Content` Range 流媒体接口（`/api/media`），支持大体积 MP4 在浏览器中秒开与任意拖动播放。
- **前端**：零 Node.js / 零 npm 打包，纯原生 `index.html` + `style.css` + `app.js`（ES6），视觉风格延续 `bench/workbench.html` 的清爽浅色卡片风，日志终端区域采用高对比度深色终端风。
- **启动方式**：
  - CLI：`python cli.py serve-ui --host 127.0.0.1 --port 8788`（支持 `--no-browser` 与可选 `--token`）；
  - Windows 一键双击：`start-pipeline-ui.bat`（自动检测 `.venv` 激活并打开浏览器）。

```mermaid
flowchart LR
    UI["浏览器工作台 (5 大 Tab)<br/>任务操作 / API与配置 / 实时日志 / 人工抽审 / 历史评测"]

    subgraph SERVER["web_ui/server.py (ThreadingHTTPServer :8788)"]
        REST["REST API"]
        SSE_STATE["SSE /api/stream (状态+硬件)"]
        SSE_LOG["SSE /api/logs/stream (实时日志)"]
        MEDIA["HTTP 206 /api/media (视频+拼图)"]
    end

    UI <-->|"JSON"| REST
    UI <==|"EventSource"| SSE_STATE
    UI <==|"EventSource"| SSE_LOG
    UI <==|"Range 206"| MEDIA

    REST --> SECRETS[(".secrets/api.env<br/>仅本机, .gitignore隔离")]
    REST --> CFG[("config/pipeline.yaml<br/>热更新非敏感配置")]
    REST --> JM["web_ui/job_manager.py<br/>后台 asyncio 线程 + 取消/续跑"]

    JM --> PIPE["pipeline/ & eval/"]
    PIPE --> LOGHUB["pipeline/logging_hub.py<br/>5000条缓冲 + JSONL落盘 + Key脱敏"]
    LOGHUB --> SSE_LOG
    LOGHUB --> LOGFILE[("runs/<batch>/logs/pipeline.jsonl")]
    JM --> HW["复用 bench/monitor.py"]
    HW --> SSE_STATE
```

---

## 3. 五大核心页面与交互规格

顶部固定导航栏包含：品牌标题 + 5 个 Tab 按钮（人工抽审 Tab 带实时待审角标数）+ 右侧 4 个状态胶囊（`API Key`、`FFmpeg`、`GPU NVENC`、`FunASR` 绿/红灯）+ 全局运行状态指示灯。

### Tab 1：任务操作台（Run & Batch）
1. **三种任务模式切换**：
   - **单条视频**：支持浏览器**拖拽上传**（保存到 `samples/_uploads/`）或直接输入/选择本机绝对路径（大文件免拷贝）；
   - **批量目录跑批**：输入本地文件夹路径 → 点击「扫描目录」展示视频列表、数量与总大小，支持文件名关键字过滤及「跳过已有 `cleaned.mp4`」勾选；
   - **网格对照评测（`eval-grid`）**：输入样片目录，勾选对照网格（`1x1 / 2x2 / 3x2 / 4x2`）与可选真值目录，一键跑评测。
2. **参数控制栏**：
   - 运行模式：`auto（自动出片复检）` / `preview（仅生成 cut-plan.json，不渲染）`；
   - 网格覆盖：`默认（竖屏 3x2 / 横屏 2x3）` / `3x2` / `4x2` / `2x2` / `1x1`；
   - 并发视频数：`1 ~ 8`；
   - 硬件加速：`discrete（独显优先）` / `auto` / `cpu`；
   - 勾选开关：`输出限制 1080p (--fit-1080p)`、`允许跳过高删减拦截 (--confirm-high-removal)`；
   - 按钮：`▶ 开始任务`、`⏸ 暂停派发新视频`、`⏹ 优雅停止`。
3. **实时进度与监控区**：
   - **6 项 KPI 卡**：`总任务` / `已完成 (passed)` / `待人工复核 (needs_review)` / `无内容 (no_content)` / `失败 (failed)` / `累计 Token & 吞吐 ETA`；
   - **活跃任务泳道表**：展示正在处理的视频当前阶段（`probe / preprocess / vision / asr / plan / render / verify`）、已耗时、删减率，点击行可直达 Tab 3 并自动按该 `video_id` 过滤日志；
   - **底部紧凑硬件监控条**：CPU%、内存、GPU/NVENC%、显存与导出盘剩余空间（`< 20GB` 红字预警）。

### Tab 2：API 与系统配置中心（Settings & Secrets）
1. **API 密钥安全托管区**：
   - `DeepSeek API Key`：密码输入框；后端已有 Key 时仅以 placeholder/状态显示脱敏值（如 `已配置：sk-ab****ef12`），输入新值点击保存即覆写 `.secrets/api.env` 并热更新 `os.environ`；
   - `Base URL`（默认 `https://api.deepseek.com`）、`Model`（默认 `deepseek-flash`）、`最大并发数`（默认 `100`，提示「官方账号并发上限 2,500 路」）、`平滑起量速率 (req/s)`（默认 `40`）；
   - **⚡ 一键连通性测试按钮**：后端执行双项检测——① 最小文本 JSON 补全；② 内存动态生成一张 `64×64` 测试 JPEG 调多模态视觉接口——回显 `✅ 连通成功 | 模型 deepseek-flash | 视觉多模态: OK | RTT: xxx ms` 或具体中文失败原因。
2. **精简参数编辑器（读写 `config/pipeline.yaml`）**：
   - **输出路径**：`output_root`（支持填写自定义导出目录，如 `D:\裁剪导出`）；
   - **ASR 语音配置**：后端切换（`funasr` / `faster_whisper`）、设备（`auto` / `cuda:0` / `cpu`）、FunASR VAD 阈值滑块（`speech_noise_thres`，默认 `0.45`）、**电商热词 & 同音错字词表 Tag 可视化增删**；
   - **渲染基础项**：NVENC 最大槽位（`nvenc_max_slots`，默认 `8`）、默认 `--fit-1080p` 开关、音频边缘微淡入淡出毫秒（`audio_edge_fade_ms`，默认 `8`）、复检通过后自动清理 `_work/` 开关；
   - **规则 SSOT 只读预览卡片**：折叠展示 `remove-commerce-overlays/references/workflow.json` 的三类目标（小黄车、具体商品价格、运费险）口径与缓冲阈值；
   - **一键环境体检卡片**：调用 `engines.probe.check_deps()` + 依赖检测，逐项亮绿/红灯并附带缺失项安装命令。
   - **再次确认**：本页**不生成**任何清理缓存按钮，**不生成**任何视觉漏斗参数（`coarse_fps` / `overlay_watch` / `dedup` / `refine` 等）编辑控件。

### Tab 3：实时日志中心（Live Logs & Diagnostics）
1. **深色实时终端流**：通过 `/api/logs/stream` SSE 毫秒级推送，按级别着色（`DEBUG` 灰 / `INFO` 蓝 / `WARN` 橙 / `ERROR` 红），支持「自动滚底 / 暂停滚屏」开关。
2. **多维秒级过滤**：
   - 级别复选：`INFO` / `WARN` / `ERROR` / `DEBUG`；
   - 快捷过滤胶囊：`只看错误与警告`、`只看 429 / 重试`、`只看慢阶段 (>10s)`；
   - 模块下拉：`全部 / probe / preprocess / asr / deepseek_api / vision_funnel / plan / cut_nvenc / verify`；
   - 单条视频聚焦：输入或下拉选择 `video_id`，仅查看该条视频全链路日志；
   - 关键词搜索高亮（同时支持检索当前实时缓冲与历史落盘 `pipeline.jsonl`）。
3. **产物检视抽屉与导出**：
   - 点击日志里的 `video_id` 可从右侧滑出抽屉，切换查看该视频的 `probe.json`、`transcript.json`、`cut-plan.json`、`verify.json` 与 `review_summary.md`；
   - 顶部工具按钮：`⬇ 导出当前过滤日志 (.log)`、`⬇ 下载完整原始日志 (.jsonl)`、`📦 导出单条排障包 (.zip，含全部 JSON 与日志，不含大视频)`。

### Tab 4：人工抽审台（Review Queue）
- **左栏（待审列表）**：扫描 `output_root` 下所有 `qa_status == "needs_review"` 的运行目录，按拦截原因筛选（`高删减 >= 50%` / `模型存疑` / `扫描不完整` / `3 轮残留`）。
- **中栏（音画审看区）**：
  - HTML5 `<video>` 播放器对接 HTTP `206` Range 接口，支持原片与候选成片一键切换；
  - 播放器下方绘制交互式彩色时间轴（绿=保留 / 红=待删 / 黄=存疑），点击任意色块直接 `video.currentTime = start_ms / 1000` 跳转播放。
- **右栏（证据与决策）**：
  - 展示命中区间的拼图证据缩略图 + FunASR 口播原文 + 类别与理由；
  - 支持单条区间微调起止毫秒、勾选「误报（改为 keep）」；
  - 底部操作：`✅ 确认并立即渲染`（将修改写回 `cut-plan.json` 并置 `user_confirmed=true`，推入后台渲染复检队列）、`💾 仅保存计划`、`🗑️ 标记废弃`。

### Tab 5：历史批次与网格评测（History & Eval）
- **历史批次列表**：读取 `output_root` 下全部 `batch_summary.json` 与单条运行目录，显示时间、总数、通过率、耗时、Token 消耗，支持下载 `cleaned.mp4` 与导出批次汇总 CSV；
- **网格评测看板**：读取 `eval_report.json`，以对照表格 + 纯 SVG 柱状图展示各网格（`1x1 / 2x2 / 3x2 / 4x2`）的 Recall / Precision / IoU / Token / 耗时，并提供「一键将此网格设为默认」按钮（写回 `config/pipeline.yaml` 的 `vision.grid_portrait`）。

---

## 4. 后端 HTTP / SSE 接口契约

| 分组 | 方法与路径 | 说明与约束 |
| :--- | :--- | :--- |
| **静态页** | `GET /`、`GET /static/<file>` | 提供 `web_ui/static/` 下 HTML/CSS/JS |
| **状态与遥测** | `GET /api/state` | 全局快照（运行态、批次 KPI、活跃泳道、硬件遥测、环境灯状态） |
| | `GET /api/stream` | SSE 实时推送状态快照（运行中 `0.5s`，空闲 `1.5s`） |
| **API 与配置** | `GET /api/settings` | 返回 `pipeline.yaml` 非敏感配置 + 脱敏 API Key 状态（仅 `sk-ab****ef12`）+ SSOT 规则只读摘要 |
| | `POST /api/settings` | 校验并保存精简配置到 `config/pipeline.yaml`（不触碰视觉漏斗内部参数，不写密钥） |
| | `POST /api/settings/secrets` | 将 `DEEPSEEK_API_KEY`（及可选 `DEEPSEEK_BASE_URL`）安全写入 `.secrets/api.env` 并热更新 `os.environ` |
| | `POST /api/settings/test-api` | 发起文本 JSON + `64×64` 测试图多模态连通测试，返回 `{ok, model, text_ok, vision_ok, rtt_ms, detail}` |
| | `GET /api/env-check` | 返回 Python / FFmpeg / GPU NVENC / FunASR / 核心依赖 / API Key 就绪状态与安装提示 |
| **任务控制** | `POST /api/upload` | 接收单条测试视频上传到 `samples/_uploads/`，返回保存路径 |
| | `POST /api/scan-dir` | 扫描本地目录 `.mp4/.mov/.mkv` 清单与体积 |
| | `POST /api/jobs/run-video` | 发起单条视频任务 |
| | `POST /api/jobs/run-batch` | 发起批量目录任务（后台独立 asyncio 线程） |
| | `POST /api/jobs/eval-grid` | 发起网格对照基准评测 |
| | `POST /api/jobs/pause`、`POST /api/jobs/stop` | 暂停新任务派发 / 优雅停止当前批次 |
| **实时日志** | `GET /api/logs/stream` | SSE 实时日志推送（支持 `?level=&stage=&video_id=` 过滤） |
| | `GET /api/logs/history` | 分页检索内存缓冲或历史 `pipeline.jsonl`（支持 `q=` 关键词搜索） |
| | `GET /api/logs/download` | 下载 `.log` / `.jsonl` 或单条排障 `.zip` |
| **人工抽审** | `GET /api/review/list` | 列出所有 `needs_review` 目录及拦截原因 |
| | `GET /api/review/detail?dir=...` | 读取指定运行目录的 `cut-plan.json`、`probe.json`、`transcript.json`、`verify.json`、`review_summary.md` 与证据图列表 |
| | `POST /api/review/action` | 提交人工决策：`confirm_render` / `save_only` / `reject`（含修改后的区间列表） |
| **媒体与历史** | `GET /api/media?path=...` | 带路径白名单校验的静态文件与 **HTTP `206 Partial Content` Range** 流媒体接口 |
| | `GET /api/history` | 列出历史批次、单条任务与 `eval_report.json` 列表 |
| | `POST /api/history/apply-grid` | 将选定评测网格写回 `config/pipeline.yaml` 默认值 |

---

## 5. 日志中枢与安全设计

### 5.1 结构化日志中枢（`pipeline/logging_hub.py`）
- 每条日志统一结构：
  ```json
  {"seq": 1042, "ts": "2026-12-12T12:18:04.215", "level": "INFO", "batch_id": "batch-20261212-121800", "video_id": "0.mp4", "stage": "vision_funnel", "msg": "粗扫完成: 18张拼图, 命中2段", "elapsed_ms": 1420}
  ```
- **三路分发**：① 控制台标准输出（保留 CLI 体验）；② 进程内线程安全 `deque(maxlen=5000)` + SSE 订阅者队列；③ 追加写入 `runs/<batch_id>/logs/pipeline.jsonl`。
- **强制脱敏**：内置正则 `r"(sk-[A-Za-z0-9_-]{4})[A-Za-z0-9_-]{4,}|(Bearer\s+)[A-Za-z0-9._-]{8,}"` 自动替换为脱敏掩码，任何路径都不允许明文输出 Key。

### 5.2 安全边界
1. **默认仅本机监听**：`127.0.0.1:8788`；仅显式传 `--host 0.0.0.0` 时开放局域网，且支持 `--token <secret>` 校验请求头 `X-Workbench-Token` 或 query `?token=`。
2. **路径防穿越**：`/api/media`、`/api/review/detail`、`/api/logs/download` 均校验 `Path(p).resolve()` 必须位于 `[output_root, workspace_root, active_input_dir]` 白名单内，拒绝越界访问。
3. **密钥隔离**：`.secrets/api.env` 独立保存并加入 `.gitignore`；`pipeline/config.py` 启动加载时自动读取 `.secrets/api.env`（若存在）补充环境变量。

---

## 6. 新增与修改文件清单

### 新增文件
- `pipeline/logging_hub.py`：结构化日志中枢（JSONL 落盘 + 5,000 条环形缓冲 + SSE 广播 + Key 脱敏）
- `web_ui/__init__.py`
- `web_ui/secrets_store.py`：`.secrets/api.env` 原子读写、脱敏掩码、热加载到 `os.environ`
- `web_ui/job_manager.py`：后台 asyncio 线程管理、单条/批量/评测任务调度、暂停/停止控制、硬件遥测聚合、历史与待审目录扫描
- `web_ui/server.py`：`ThreadingHTTPServer` + 全部 REST / 双 SSE / HTTP 206 Range 路由实现
- `web_ui/static/index.html`：5-Tab 单页骨架
- `web_ui/static/style.css`：浅色卡片风 + 深色日志终端 + 交互式时间轴样式
- `web_ui/static/app.js`：前端状态机、双 SSE 消费、表单校验、日志过滤、抽审播放器与时间轴交互
- `start-pipeline-ui.bat`：Windows 双击一键启动脚本
- `tests/test_workbench.py`：纯标准库单元测试（密钥脱敏读写、日志脱敏、HTTP 206 Range 解析、路径穿越拦截、审核计划更新）

### 轻量修改文件
- `.gitignore`：追加 `.secrets/`
- `pipeline/config.py`：在 `load_config()` 开头支持自动加载 `.secrets/api.env`（不覆盖显式传入的外部环境变量，或按「`.secrets/api.env` 优先于空环境变量」规则清晰定义）
- `pipeline/runner.py`、`pipeline/vision_funnel.py`、`pipeline/llm_client.py`、`pipeline/asr_service.py`、`pipeline/render_verify.py`：关键阶段入口/出口、429 重试、残留修补接入 `logging_hub.emit(...)`
- `cli.py`：新增 `serve-ui` 子命令（`--host`, `--port`, `--no-browser`, `--token`）

---

## 7. 推荐实施顺序与验收清单

### 实施阶段
1. **Sprint W1（核心闭环）**：`logging_hub.py` + `pipeline/` 埋点 + `secrets_store.py` + `job_manager.py` + `server.py`（状态/配置/密钥/测试连通/任务/日志接口）+ 前端 **Tab 1 / Tab 2 / Tab 3** + `start-pipeline-ui.bat` + `cli.py serve-ui`。
2. **Sprint W2（审核与评测闭环）**：HTTP `206` Range 媒体流 + 审核动作接口 + 前端 **Tab 4（人工抽审台）+ Tab 5（历史批次与网格评测）** + `tests/test_workbench.py`。

### 验收标准（接手 Agent 完成后必须逐项核对）
- [ ] `remove-commerce-overlays/` 目录零改动（文件数与内容不变），`bench/workbench.py` 仍可独立启动；
- [ ] `.secrets/api.env` 在 `.gitignore` 中，`GET /api/settings` 响应与日志中均无明文 API Key；
- [ ] Tab 2 配置页**不包含**清理缓存按钮，**不包含**视觉漏斗参数编辑表单；
- [ ] 「测试连通性」按钮可同时验证文本 JSON 与 `64×64` 多模态视觉接口并返回明确耗时或中文报错；
- [ ] 实时日志支持 SSE 零刷新推送、按级别/阶段/单条 `video_id`/关键词过滤，且落盘到 `runs/<batch>/logs/pipeline.jsonl`；
- [ ] 人工抽审台可流畅拖动播放视频（HTTP `206`），点击时间轴色块可精准跳播，点「确认放行渲染」可解除高删减拦截并重新出片；
- [ ] `python cli.py selftest` 与 `python -m unittest tests/test_workbench.py` 全部通过（若当前机器有 Python 3.10+）。
