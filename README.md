# AI 极简创作台（ComfyUI 黑盒封装版）

将复杂的 ComfyUI 节点工作流彻底隐藏为底层黑盒引擎，通过 **FastAPI + 现代单页前端** 提供小白也能一键上手的“套餐式”生图 / 生视频创作台。

## 核心特性
- **彻底隐藏底层节点**：无需理解 VAE、CLIP、KSampler、EasyCache、Lora 权重等概念。
- **内置 4 套固定黄金模型搭配（Preset）**：
  1. **《鬼刀》超写实 CG 原画**：`Z-Image Turbo` + WLOP 光影配方 + 可选一键 **RealESRGAN 4K 超分**
  2. **唯美 2.5D 厚涂精绘**：`WAI-Illustrious v17` + 自动质量词与负面词保护
  3. **LTX 极速创意视频**：`LTX-Video 2B 0.9.8 Distilled`（8 步极速出片，约 20 秒）
  4. **Wan 2.2 高画质视频**：`Wan 2.2 TI2V-5B FP8` + `EasyCache`（支持上传参考图自动切换为图生视频）
- **单卡显存防冲突**：后端内置 `asyncio.Lock` GPU 队列锁，防止 8GB 显卡同时提交多任务导致 OOM。
- **自动拉起引擎 & 实时进度条**：若 ComfyUI 未启动会自动在后台静默启动，并通过 WebSocket 实时推送采样百分比。

## 启动方式
双击运行 `start.bat`，或在终端执行：
```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
打开浏览器访问 `http://127.0.0.1:8000` 即可使用。
