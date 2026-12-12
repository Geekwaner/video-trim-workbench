# 商业信息视频裁剪流水线（2000 条/天）技术设计文档（v1.2）

> **文档状态**：Architecture Baseline v1.2（已合入 GitHub `v1.5.0` 核心工程精华，进入 Phase 1 实施）  
> **工程工作区**：`D:\coding\video-trim-workbench`  
> **目标规模**：2,000 条短视频 / 天（高性能单卡 PC 节点 **1.0~2.5 小时**内完成）  
> **已确认技术选型与 v1.2 增量合入**：
> 1. **模型与 API**：DeepSeek 官方 OpenAI 兼容 API（`https://api.deepseek.com`，模型 `deepseek-flash` → DeepSeek-V4.1-Flash 原生多模态），参考官方账号级并发上限 **2,500 路**；
> 2. **本地 ASR 引擎**：常驻 GPU **FunASR / ModelScope**（`paraformer-zh`［SeACo-Paraformer］ + `fsmn-vad` + `ct-punc`，原生词/句级时间戳 + 电商热词增强，中文与数字价格识别显著优于 Whisper）；合入 `v1.5.0` 实战电商同音错字词表与原子落盘缓存；
> 3. **视觉漏斗加固（合入 `v1.5.0` 精华）**：采用 `Fraction` 精确整数 PTS/time_base 解析 + `select` 零插值采样（`-copyts -start_at_zero -fps_mode passthrough`），并在单次粗扫解码中挂载 `12fps` `160×160` 8×8 网格 **局部闪现雷达（`overlay_watch`）**（管道直出，零磁盘 I/O，捕获 `<1s` 快闪弹窗/价签）；
> 4. **渲染与校验加固（合入 `v1.5.0` 精华）**：`cut.py` 改用 `-avoid_negative_ts auto`（修复 MP4 AAC priming delay 累积偏移）、支持可选 `--fit-1080p` / `--output-width`、输出防覆写保护，同时补齐混合 `-ss` 寻址、`start_time_ms` 对齐、拼接点 A/V 同步校验（≤40ms）、`time_map.json` 与 NVENC 槽位锁；
> 5. **价格判定口径**：严格沿用既有 `workflow.json` 规则——**仅删除具体商品售价**，不处理不含具体金额的隐晦/比喻价格表达。

---

## 1. 架构总览与设计原则

### 1.1 核心设计原则

1. **确定性编排 + 无状态原子推理**：所有调度、抽帧、拼图、时间算术、区间合并/补集、硬校验、重试与状态流转 100% 由确定性 Python 异步状态机执行；`deepseek-flash` 只承担视觉识别与口播语义判定两个原子推理节点，返回受严格 Schema 约束的证据 ID。
2. **规则单一事实来源（SSOT）**：三类业务目标（小黄车/购物入口、具体商品价格、运费险）、排除项、缓冲边界（`visual_buffer_ms=250`、`audio_buffer_ms=300`、`merge_gap_ms=200`）、高删减阈值（`0.5`）及校验容差统一读取 `remove-commerce-overlays/references/workflow.json`，Prompt 动态拼装，零规则漂移。
3. **漏斗式计算 + 闪现防漏 + 早停（Coarse-to-Fine + Overlay Watch + Early Exit）**：
   - 5 帧快检识别「全程常驻小黄车」，命中即直出 `no_content`，省去 95% 后续开销；
   - 粗扫采用 `1.5 fps` 零插值采样 + 场景切点 + `12 fps` 8×8 网格局部闪现雷达（`overlay_watch`）+ 四角感知静止帧去重 + **独立水印头网格拼图**，把视觉请求量压缩 ~100 倍且不漏 `<1s` 快闪；
   - 仅对命中的起止边界前后 `±1.0s` 局部抽 `12 fps` 高密精定位；
   - 定向复检聚焦「拼接点 `±1.5s` + 全片 `0.5 fps` 抽查」。
4. **异构资源分池解耦**：将 CPU 抽帧、常驻 GPU FunASR、DeepSeek 高并发异步池、GPU NVENC 渲染拆分为独立有界队列池，互不阻塞，且通过 NVENC 槽位锁彻底杜绝撞会话上限导致的 `libx264` 静默回退。
5. **可审计、可断点续跑、零静默降级**：每条视频的状态、切点映射、API 响应全量落盘缓存；解析失败或覆盖缺口必须标 `incomplete` 并转入人工审核台，绝不静默标 `passed`。

### 1.2 系统整体架构图

```mermaid
flowchart LR
    IN["输入批次 / 目录<br/>(2000 条/天)"] --> DB[("SQLite WAL 状态库<br/>jobs / checkpoints / api_cache")]
    SSOT["remove-commerce-overlays/references/workflow.json<br/>(规则与阈值 SSOT)"] -.-> PLAN
    SSOT -.-> LLM_POOL

    DB --> Q1["Queue 1: 预处理队列"]
    subgraph P1["Pool 1: CPU 预处理池 (6-10 workers)"]
        PROBE["probe 探测<br/>流/时长/start_time/旋转"] --> EXTRACT["单次 FFmpeg 解码<br/>select粗扫 + scene + 12fps闪现雷达 + 16kHz音频"]
        EXTRACT --> DEDUP["四角感知去重 + 网格拼图<br/>(3x2 / 4x2 + 顶部36px独立水印条)"]
    end
    Q1 --> P1

    P1 --> Q2A["Queue 2A: ASR 队列"]
    P1 --> Q2B["Queue 2B: 视觉粗扫队列"]

    subgraph P2A["Pool 2A: 常驻 GPU FunASR 服务"]
        ASR["paraformer-zh (SeACo) + fsmn-vad + ct-punc<br/>模型常驻显存 + 电商热词 + 词/句级时间戳"]
    end
    Q2A --> P2A

    subgraph P2B["Pool 2B: DeepSeek 官方 API 异步池"]
        LLM_POOL["deepseek-flash (官方并发上限 2500)<br/>Semaphore 100 并发 + 平滑起量 + 429 AIMD退避 + 缓存<br/>1) 视觉粗扫  2) 口播语义  3) 边界精定位  4) 定向复检"]
    end
    Q2B --> P2B
    P2A --> P2B

    P2B -->|"命中边界 ±1s / 闪现窗口 抽 12fps"| REFINE["局部精定位回流"]
    REFINE --> P2B

    P2B --> Q3["Queue 3: 决策队列"]
    subgraph P3["Pool 3: 确定性 Plan & 风控引擎"]
        PLAN["校验 Schema -> 扩边/合并/补集<br/>覆盖度审计 -> 风控分流"]
    end
    Q3 --> P3

    P3 -->|"needs_review / 删减>=50%"| UI["人工抽审台<br/>(扩展 bench/workbench.py)"]
    P3 -->|"no_content / blocked"| END_BLK["阻断归档 + 报表"]
    UI -->|"人工确认 / 微调切点"| Q4["Queue 4: 渲染队列"]
    P3 -->|"auto + passed"| Q4

    subgraph P4["Pool 4: NVENC 渲染 & 定向复检池"]
        CUT["NVENC 槽位锁 + 混合 seek<br/>avoid_negative_ts auto + time_map"] --> VERIFY["硬校验 (时长/流/解码/AV同步)<br/>+ 拼接点±1.5s 视觉复检"]
    end
    Q4 --> P4

    VERIFY -->|"发现残留 (<=3轮)<br/>time_map 反算原片区间"| PLAN
    VERIFY -->|"复检通过 + 自动清临时帧"| DELIVER["成品 MP4 + 审计包交付"]
```

---

## 2. 工程目录结构（以 `D:\coding\video-trim-workbench` 为准）

在当前仓库 `D:\coding\video-trim-workbench` 内增量演进，**保持 `remove-commerce-overlays/` 原样不动作为原始技能与规则 SSOT**，所有加固引擎与批处理代码落位在新目录中：

```text
D:\coding\video-trim-workbench\
├── remove-commerce-overlays/          # [现有资产，只读不动]
│   └── references/workflow.json       # 规则与阈值 SSOT（流水线直接读取）
├── docs/
│   ├── technical-design-v1.2.md       # 本文档仓库归档版
│   └── SETUP.md                       # Windows/Linux 环境部署与首跑指南
├── config/
│   └── pipeline.yaml                  # 运行时配置：DeepSeek API、并发池、FunASR热词、输出根目录
├── engines/                           # [新增] 复用并加固后的底层原子引擎
│   ├── __init__.py
│   ├── _runtime.py                    # GPU探测、resolve_ffmpeg_pair()、跨进程 NVENC 槽位锁
│   ├── probe.py                       # 流探测、start_time_ms 归一化（打通 RCO_FFMPEG）
│   └── cut.py                         # 混合 seek、avoid_negative_ts auto、微淡入淡出、time_map、AV同步校验
├── pipeline/                          # [新增] 2000条/天异步批处理核心包
│   ├── __init__.py
│   ├── config.py                      # 合并加载 pipeline.yaml + workflow.json + 环境变量覆盖
│   ├── models.py                      # 纯 stdlib dataclass 强类型数据契约
│   ├── preprocess.py                  # Fraction PTS、select采样、overlay_watch闪现雷达、Pillow独立水印拼图
│   ├── asr_service.py                 # 常驻 GPU FunASR（paraformer-zh）+ faster-whisper 备用插件 + 原子缓存
│   ├── prompt_builder.py              # 动态读取 SSOT 拼装 5 套 Prompt + 严格锚点校验器
│   ├── llm_client.py                  # DeepSeek 官方 OpenAI 兼容异步客户端（Semaphore/起量限速/AIMD/缓存）
│   ├── vision_funnel.py               # Stage 0 早停 -> Stage 1 粗扫+闪现雷达 -> Stage 2 ±1s 边界精定位
│   ├── plan_engine.py                 # 确定性区间算术、quote_span词对齐、停顿吸附、风控分流
│   ├── render_verify.py               # 渲染调度、拼接点定向复检、time_map 自动残留修补、_work清理
│   └── runner.py                      # 单条与批量异步执行入口
├── eval/                              # [新增] 基准评测套件
│   └── benchmark_grid.py              # 用 0.mp4~4.mp4 对比 1x1 / 2x2 / 3x2 / 4x2 召回率与成本
├── tests/
│   └── test_phase1.py                 # 纯标准库单元测试（PTS、overlay_watch、time_map、plan、prompt校验）
├── bench/                             # [现有资产，Phase 3 扩展为生产看板+抽审台]
├── cli.py                             # 统一 CLI（check-env / selftest / run-video / run-batch / eval-grid）
└── requirements-pipeline.txt          # 运行依赖清单
```

---

## 3. 状态机、并发池与 2000 条/天吞吐推演

- **DeepSeek 官方 API**：`https://api.deepseek.com`，`model="deepseek-flash"`（官方账号级并发上限 **2,500 路**），客户端默认 `Semaphore(100)` + `max_starts_per_sec=40` + 429 AIMD 退避 + 优先级队列（`VERIFY > REFINE > AUDIO > COARSE > EARLY_EXIT`）+ SHA256 原子磁盘缓存。
- **常驻 GPU FunASR**：`paraformer-zh`（SeACo-Paraformer）+ `fsmn-vad`（`speech_noise_thres=0.45`）+ `ct-punc`，`sentence_timestamp=True` + 电商热词偏置；保留 `faster-whisper` 备用插件。
- **单卡高性能 PC 吞吐预估**：2,000 条/天全流水线重叠执行约 **1.0~2.0 小时**（含波动余量 ≤ 2.5 小时）。

---

## 4. 漏斗式视觉检测与拼图水印规范

- **Stage 0**：5 帧常驻早停探针（`10%~90%`），命中 5/5 再 6 帧核验，确认全程常驻则直出 `no_content`。
- **Stage 1**：单次 FFmpeg 解码同步输出 `1.5fps` 零插值粗扫帧（`select` 滤镜 + `Fraction` 精确整数 PTS）、`scene > 0.10` 帧、`12fps 160×160` 8×8 网格 `overlay_watch` 闪现雷达（零磁盘 I/O）、以及全音轨 16kHz WAV；四角感知去重（最大合并跨度 `1500ms`）。
- **Stage 2**：粗扫命中边界 `±1.0s` 与 `overlay_watch` 闪现窗口抽 `12fps` 局部高密拼图（角落命中附原分辨率 ROI 放大格）。
- **拼图水印硬规范**：竖屏 `3×2`（单格 `360×640`），横屏 `2×3`（单格 `540×304`）；每格顶部独立 `36px` 纯黑标题栏（`#1 f000012 | 8000ms`），零遮挡视频四角；`6px` 纯白分割线；JPEG `quality=88, subsampling=0`；空格 `#404040` + `EMPTY`。

---

## 5. Prompt 口径、确定性 Plan 与底层加固

- **价格口径**：严格仅删除具体商品售价，不处理不含具体金额的隐晦/比喻价格；口播 Prompt 附带 `v1.5.0` 常见同音错字提醒（`运费贱/鲜/鞋/嫌/运辟鞋`、`块酒/块久`）。
- **确定性 Plan & 双向时间映射**：`plan_engine.py` 自动完成词级对齐、停顿吸附、缓冲扩边、合并补集与风控门禁；`time_map.json` 无损反算残留区间，最多修补 3 轮。
- **`engines/` 加固**：`resolve_ffmpeg_pair()` 贯通 `RCO_FFMPEG`、`NvencSlotLock` 跨进程槽位锁、混合 `-ss` + `start_time_ms` 对齐、`-avoid_negative_ts auto`、`8ms` 边缘微淡入淡出、拼接点 `±2s` A/V 同步偏移校验（≤40ms）、可选 `--fit-1080p`、软字幕 `dropped_streams` 检查、`user_confirmed` 人工放行开关。
