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

## 2. 启动裁剪工作台

完成依赖安装后，Windows 可双击项目根目录的 `start-pipeline-ui.bat`。命令行启动方式如下。

```powershell
python cli.py serve-ui
python cli.py serve-ui --no-browser --host 127.0.0.1 --port 8788
```

浏览器访问 [本地裁剪工作台](http://127.0.0.1:8788/)。先在「API 与配置」检查环境、保存密钥并测试连通性。测试会向已保存的服务地址发送文本和一张生成的 64×64 JPEG。测试可能产生费用。文本、视觉两项分别显示耗时和失败原因。临时建连失败时只重试该项一次，已收到响应或等待读取超时时不会自动重发。请仅使用可信的 API 地址。密钥保存在本地 `.secrets/api.env`，服务重启时优先使用非空环境变量。配置变更对后续任务生效。

默认只监听本机。局域网使用时请在可信网络中显式传入 `--host 0.0.0.0 --token <随机长令牌>`，在浏览器提示框输入令牌。此服务使用明文 HTTP，持有令牌的人可以修改配置、读取允许的媒体和发起计费任务。

规则文件默认读取项目内 `remove-commerce-overlays/references/workflow.json`，也兼容规则包与项目同级的布局。其他位置可修改 `paths.workflow_ssot`。工作台只读规则包。

- 「API 与配置」中的「检查写入权限」会用工作台当前账户创建输出目录、试写临时文件并清理测试内容。保存新路径和启动任务时会再次检查。若提示权限不足，可用有权限的 Windows 账户双击启动脚本，或改用项目内的 `runs`。设置了 `RCO_OUTPUT_DIR` 时以环境变量为准。
- 「任务操作」支持上传或输入服务器本机路径。批量暂停只影响后续派发，停止时已开始的视频会继续完成。重新运行可勾选跳过已有成片。
- 任务先在本机转写全部音轨。缺少 FunASR 依赖时，若已安装 `faster-whisper` 且存在本地模型，程序会优先选用配置指定的模型，其次选 `base`，用 CPU 转写。顶部显示实际后端，配置文件保持原值。转写失败会在本条视频发起付费请求前停止。
- 「实时日志」可切换实时缓冲和历史批次，点击视频名查看产物或下载单条排障包。
- 「人工抽审」用原片毫秒调整区间。确认时未保留的存疑区间会一并裁剪，扫描不完整仍需补齐检测。废弃只标记状态，原片保留。
- 在「历史评测」展开批次，点「补扫未完成的 N 条」，或在「人工抽审」对单条补扫。确认后按当前配置新建批次，自动复用可用的分析缓存，保留原记录，重新生成计划。缺失的扫描和成片复检会调用付费 API。存疑或高删减的计划仍需抽审。
- 「批量下载成片 ZIP」只打包本批次中已通过复检且存在的成片，按序号和原片名区分。未通过的候选文件不会打包。无人工真值时，评测参考所选的第一个网格。

## 3. 配置 DeepSeek API Key 与样片

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的DeepSeek官方Key"
# 可选：自定义导出根目录（默认输出到 ./runs/）
# $env:RCO_OUTPUT_DIR = "D:\裁剪导出"
```

将测试样片 `0.mp4` ~ `4.mp4` 放到任意目录（例如 `samples/`），如有人工标注真值可放到 `eval/ground_truth/0.json` ~ `4.json`（格式见下方）。

## 4. 自检与运行命令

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

## 5. 真值标注格式（可选，用于 `eval-grid` 自动算 Recall / Precision / IoU）

在 `eval/ground_truth/<视频名去扩展名>.json` 中写入：
```json
{
  "events": [
    {"start_ms": 3200, "end_ms": 6800, "category": "product_price"},
    {"start_ms": 12000, "end_ms": 15400, "category": "shopping_cart"}
  ]
}
```
