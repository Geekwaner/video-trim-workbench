# Phase 1 流水线环境部署与运行指南

本指南适用于在 Windows（PowerShell）或 Linux 高性能独显节点上快速启动 `video-trim-workbench` 批处理流水线及 `0.mp4`~`4.mp4` 网格基准评测。

## 1. 基础环境安装

### Windows（PowerShell）
1. **安装 Python 3.11**（安装时务必勾选 *Add Python to PATH*）：
   ```powershell
   winget install --id Python.Python.3.11
   ```
2. **安装 FFmpeg / ffprobe**（装完重开终端让 PATH 生效）：
   ```powershell
   winget install --id Gyan.FFmpeg
   ```
3. **创建虚拟环境并安装依赖**（在 `D:\coding\video-trim-workbench` 下运行）：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   # 有 NVIDIA 独显时先安装 CUDA 版 PyTorch（以 CUDA 12.1 为例）：
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
   # 安装流水线依赖（国内可加 -i https://pypi.tuna.tsinghua.edu.cn/simple）
   pip install -r requirements-pipeline.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
   ```

### Linux（Ubuntu / Debian）
```bash
sudo apt update && sudo apt install -y python3.11 python3.11-venv ffmpeg
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-pipeline.txt
```

## 2. 配置 DeepSeek API Key 与样片

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的DeepSeek官方Key"
# 可选：自定义导出根目录（默认输出到 ./runs/）
# $env:RCO_OUTPUT_DIR = "D:\裁剪导出"
```

将测试样片 `0.mp4` ~ `4.mp4` 放到任意目录（例如 `samples/`），如有人工标注真值可放到 `eval/ground_truth/0.json` ~ `4.json`（格式见下方）。

## 3. 自检与运行命令

```powershell
# 1. 检查 Python、FFmpeg、GPU/NVENC、FunASR、API Key 就绪状态
python cli.py check-env

# 2. 运行零视频依赖的单元测试与底层引擎自检
python cli.py selftest

# 3. 跑单条视频（先用 preview 模式只出 cut-plan.json，或 auto 模式全流程出片复检）
python cli.py run-video --video samples\0.mp4 --mode auto --grid 3x2

# 4. 用 0.mp4~4.mp4 跑网格对照基准评测（1x1 vs 2x2 vs 3x2 vs 4x2）
python cli.py eval-grid --input-dir samples --grids 1x1,2x2,3x2,4x2

# 5. 批量并发跑批
python cli.py run-batch --input-dir samples --concurrency 4 --mode auto
```

## 4. 真值标注格式（可选，用于 `eval-grid` 自动算 Recall / Precision / IoU）

在 `eval/ground_truth/<视频名去扩展名>.json` 中写入：
```json
{
  "events": [
    {"start_ms": 3200, "end_ms": 6800, "category": "product_price"},
    {"start_ms": 12000, "end_ms": 15400, "category": "shopping_cart"}
  ]
}
```
