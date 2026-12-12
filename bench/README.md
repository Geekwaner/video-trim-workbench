# 视频处理性能监控与 5 并发压测工具

位于 `bench/` 目录，零侵入监控 `remove-commerce-overlays` 技能的资源消耗峰值（CPU、内存、GPU/显存/编解码引擎、磁盘读写与临时空间），并自动产出可视化报告与 100 并发服务器容量推演。

> 跨机器通用：在本机 Windows（Intel Arc / AMD）自动通过原生 PDH 接口采样；搬到后期 NVIDIA 独显服务器（Windows / Linux）后自动切换 `nvidia-smi` 采集 GPU%、NVENC/NVDEC、显存、温度与功耗。

---

## Web 监控工作台（可视化，推荐）

在项目根目录启动本地工作台（仅用 Python 标准库实现，零第三方 Web 依赖，100% 离线可用）：

```powershell
python bench/workbench.py
```

浏览器会自动打开 <http://127.0.0.1:8765>，页面上可以直接完成「开始压测 / 挂机监控 / 停止」以及挂机看板：

- **控制栏**：并发度（`5` / `1,5` / `1`）、加速策略（`discrete` / `auto` / `cpu`）、阶段勾选（`probe` / `scan` / `cut` / `verify_scan`）、阶段同步开关、采样间隔（`0.5s` / `1s`）；
- **4 张 Peak-Hold 指标卡**：CPU（整机% + 任务等效核数 + 单核峰值）、内存（整机 GB/% + 任务净 RSS）、GPU（利用率 + 编码引擎 + 显存 + 温度/功耗）、磁盘（读写 + 活跃 FFmpeg + 输出目录体积），均带红色 Peak 标尺线；
- **实时波形**：`总览 / CPU / 内存 / GPU / 磁盘` 五种视图、阶段背景色带、鼠标悬停十字准星读数；
- **并发泳道**：每路视频的 `probe → scan → cut → verify_scan` 状态与耗时、实际 `encoder` / `asr_device` 徽标；空闲时展示工作区视频与 `cut-plan` 就绪状态；
- **历史记录 & A/B 对比**：点击查看历史曲线、勾选两轮运行对比总耗时加速比与各项 Peak、下载 `report.md` / `charts.png` / `metrics.csv`；
- **100 并发容量推演**：按当前或选中的实测 Peak 线性外推 CPU 核数、净内存（含 1.3x 余量）、临时磁盘、写入带宽与独显池化建议；
- **控制台日志抽屉**：默认折叠，展开查看子进程实时输出。

常用参数：

```powershell
python bench/workbench.py --port 8899 --no-browser
```

- `--port`：监听端口，默认 `8765`；
- `--no-browser`：启动后不自动打开浏览器；
- `--host`：监听地址，默认 `127.0.0.1`（改为 `0.0.0.0` 可局域网访问）。

> 页面通过 SSE（`/api/stream`）每 `0.5s`（运行中）或 `1s`（空闲）刷新；工作台触发的任务与 CLI 完全等价，产物同样写入 `benchmark_runs/<时间戳>/`。按 `Ctrl+C` 关闭服务。

### 分发给同事（对方已有 Python 3.10+）

**不需要打包**：`bench/` 目录本身就是可移植的，前端是单文件自包含，Python 侧只有 `psutil` 一个硬依赖。

1. 把 `bench/` 整个文件夹拷给对方（可放在任意目录，建议连同几个测试视频）。
2. 安装依赖：
   ```powershell
   pip install -r requirements.txt
   ```
   `matplotlib` 在 `requirements.txt` 里是被注释掉的可选项：不装只是不生成 `charts.png`，`report.md` / `summary.json` / `metrics.csv` 照常产出。
3. 双击 `start-workbench.bat` 启动。脚本会先逐项检查 Python、`psutil`、`matplotlib`、`ffmpeg` 与 Skill 目录，打印 `OK` / `WARN` / `FAIL`；命令行参数会原样透传：
   ```powershell
   start-workbench.bat --port 8899 --no-browser
   ```

三个前置条件（缺失只影响对应功能，不影响页面本身打开）：

| 前置条件 | 缺失时的表现 | 处理方式 |
| :--- | :--- | :--- |
| `ffmpeg` / `ffprobe` 在 PATH 中 | 压测的 probe / cut 阶段直接失败 | 安装 ffmpeg 并加入 PATH |
| Skill 目录可被定位 | 启动压测时报 `Could not locate ... skill directory` | 默认依次查找 `~/.gemini`、`~/.codex`、`~/.workbuddy` 下的 `skills/remove-commerce-overlays`；路径不同则设 `set RCO_SKILL_DIR=D:\path\to\remove-commerce-overlays`（工作台无 `--skill-dir` 参数，只能走环境变量） |
| `*.mp4` 放在 `bench/` 的同级目录 | 「工作区视频」列表为空 | 把测试视频放到 `bench` 的父目录 |

> 分发时不必带 `benchmark_runs/`（那是历史记录，带过去会混入你本机的实测数据）。对方新生成的报告同样写在 `benchmark_runs/<时间戳>/`，结构完全一致，方便把目录发回来做 A/B 对比。

---

## 快速上手（PowerShell）

所有命令在项目根目录 `D:\vibeCoding\remove-commerce-overlays` 下运行。

### 1. 先预检配置（不跑任务、零负载）
```powershell
python bench/run_benchmark.py --dry-run
```

### 2. 模式 B：一键 5 并发极限压测（推荐摸底硬件极限）
- **标准 5 并发全流程**（`probe → scan(抽帧+Whisper) → cut(渲染+校验) → verify_scan(16fps)`，默认阶段同步对齐以逼出最坏情况峰值）：
  ```powershell
  python bench/run_benchmark.py --concurrency 5
  ```
- **1 并发 → 5 并发阶梯对照**（最适合精确推算 100 并发成本）：
  ```powershell
  python bench/run_benchmark.py --concurrency 1,5
  ```
- **单独压测渲染阶段**（比如换到独显服务器后，对比 `--hwaccel discrete` vs `--hwaccel cpu`）：
  ```powershell
  python bench/run_benchmark.py --concurrency 5 --stages cut --hwaccel discrete
  python bench/run_benchmark.py --concurrency 5 --stages cut --hwaccel cpu
  ```

### 3. 模式 A：独立挂机监控（配合真实 Skill / 手动任务）
先开一个终端启动监控，再正常跑你的 Skill，结束后按 `Ctrl+C` 即自动出报告：
```powershell
python bench/monitor.py --interval 0.5 --watch-dir output
```
也可以指定固定监控时长（例如 120 秒自动停表）：
```powershell
python bench/monitor.py --interval 0.5 --duration 120 --watch-dir output
```

---

## 输出产物说明

每次运行默认生成在 `benchmark_runs/<时间戳>/` 下（临时视频抽帧会在压测统计完磁盘峰值后自动清理；如需保留请加 `--keep-artifacts`）：

| 文件 | 说明 |
| :--- | :--- |
| `report.md` | 中文总结报告：整机 & 任务净占用极限值表、分阶段峰值归因、100 并发容量推演与独显选型建议 |
| `charts.png` | 4 合 1 高清时序曲线图（CPU / 内存 / GPU&显存 / 磁盘读写&活跃 FFmpeg），带阶段背景色带和峰值红点标注 |
| `summary.json` | 结构化指标汇总（Peak / P95 / Mean），方便后续新旧机器横向对比 |
| `metrics.csv` | 每 0.5 秒原始采样明细，可直接用 Excel 打开 |
| `events.jsonl` | 每个视频进入/完成各阶段的精确时间戳 |

## 常用参数速查

- `--hwaccel discrete|auto|cpu`：默认 `discrete`（有独显优先独显硬编与 CUDA 转写，无独显自动回退 CPU）；`auto` 允许无独显时用核显；`cpu` 强制纯 CPU 对照。
- `--no-sync-stages`：关闭阶段同步屏障（按自然流水线自由竞速）。
- `--stages probe,scan,cut,verify_scan`：按需挑选任意子阶段压测。
- `--interval 0.5`：采样间隔（秒），默认 `0.5s`。
