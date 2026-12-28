from __future__ import annotations
import asyncio
import json
import os
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import websockets

from .config import (
    COMFY_MAIN,
    COMFY_PORT,
    COMFY_PYTHON,
    COMFY_ROOT,
    DEFAULT_LOCAL_COMFY_URL,
    ESRGAN_EXE,
    FACE_RESTORE_WORKER,
    SETTINGS_FILE,
    TELA_EXE,
    TELA_MODELS_DIR,
)


def _normalize_base_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if not u:
        return DEFAULT_LOCAL_COMFY_URL
    if not u.startswith(("http://", "https://")):
        u = "http://" + u
    return u


def _to_ws_url(http_url: str) -> str:
    if http_url.startswith("https://"):
        return "wss://" + http_url[len("https://"):] + "/ws"
    if http_url.startswith("http://"):
        return "ws://" + http_url[len("http://"):] + "/ws"
    return "ws://" + http_url + "/ws"


class ComfyEngine:
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self.gpu_lock = asyncio.Lock()
        self.mode: str = "local"
        self.cloud_url: str = ""
        self._load_settings()

    def _load_settings(self) -> None:
        if not SETTINGS_FILE.exists():
            return
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            self.mode = "cloud" if data.get("mode") == "cloud" else "local"
            self.cloud_url = (data.get("cloud_url") or "").strip()
        except Exception:
            pass

    def save_settings(self, mode: str, cloud_url: str) -> Dict[str, Any]:
        self.mode = "cloud" if mode == "cloud" else "local"
        self.cloud_url = _normalize_base_url(cloud_url) if cloud_url.strip() else ""
        if self.mode == "cloud" and not self.cloud_url:
            raise ValueError("切换到云端算力时必须填写云端 ComfyUI 地址")
        SETTINGS_FILE.write_text(
            json.dumps({"mode": self.mode, "cloud_url": self.cloud_url}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return self.get_compute_info()

    @property
    def base_url(self) -> str:
        if self.mode == "cloud" and self.cloud_url:
            return self.cloud_url
        return DEFAULT_LOCAL_COMFY_URL

    @property
    def ws_url(self) -> str:
        return _to_ws_url(self.base_url)

    def get_compute_info(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "base_url": self.base_url,
            "cloud_url": self.cloud_url,
            "tela_available": TELA_EXE.exists() and (TELA_MODELS_DIR / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors").exists(),
        }

    def is_alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/system_stats", timeout=3) as resp:
                return resp.status == 200
        except Exception:
            return False

    def start_background(self) -> bool:
        if self.mode == "cloud":
            return self.is_alive()
        if self.is_alive():
            return True
        if not COMFY_PYTHON.exists() or not COMFY_MAIN.exists():
            raise FileNotFoundError(f"未找到本地 ComfyUI 路径: {COMFY_ROOT}")
        cmd = [
            str(COMFY_PYTHON),
            "-s",
            str(COMFY_MAIN),
            "--windows-standalone-build",
            "--disable-auto-launch",
            "--disable-all-custom-nodes",
            "--use-pytorch-cross-attention",
            "--lowvram",
            "--disable-pinned-memory",
            "--listen",
            "127.0.0.1",
            "--port",
            str(COMFY_PORT),
        ]
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(COMFY_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        return True

    def stop_local_for_tela(self) -> None:
        """Stop local ComfyUI process so Tela (MiniMax-H3) gets full 8GB VRAM without OOM."""
        try:
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()
                self._proc.wait(timeout=5)
                self._proc = None
        except Exception:
            pass
        # Also stop any externally started local ComfyUI python process on this machine
        try:
            ps_cmd = (
                "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" "
                "| Where-Object { $_.CommandLine -like '*ComfyUI\\main.py*' } "
                "| ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
        except Exception:
            pass

    async def ensure_ready(self, on_progress: Callable[[int, str], None], timeout_sec: int = 180) -> None:
        if await asyncio.to_thread(self.is_alive):
            return
        if self.mode == "cloud":
            raise RuntimeError(f"无法连接云端算力节点 ({self.base_url})，请检查云端 ComfyUI 是否已启动或地址是否正确")
        on_progress(3, "正在静默启动底层 ComfyUI 引擎（极速无插件模式，约 15～25 秒）...")
        self.start_background()
        t0 = time.time()
        while time.time() - t0 < timeout_sec:
            if await asyncio.to_thread(self.is_alive):
                on_progress(8, "底层引擎已就绪")
                return
            elapsed = int(time.time() - t0)
            on_progress(min(7, 3 + elapsed // 10), f"正在静默启动底层 ComfyUI 引擎（已等待 {elapsed}s）...")
            await asyncio.sleep(2)
        raise RuntimeError("底层 ComfyUI 引擎启动超时，请检查路径或端口 8188")

    def free_vram(self) -> None:
        try:
            req = urllib.request.Request(
                f"{self.base_url}/free",
                data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=5).read()
        except Exception:
            pass

    def upload_image(self, local_path: Path) -> str:
        """Uploads an image to ComfyUI (/upload/image) so both Local and Cloud modes work identically."""
        boundary = f"----StudioBoundary{uuid.uuid4().hex}"
        filename = local_path.name
        file_bytes = local_path.read_bytes()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8") + file_bytes + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/upload/image",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        return res["name"]

    def download_view_file(self, item: Dict[str, Any], dst_path: Path) -> Path:
        params = urllib.parse.urlencode({
            "filename": item["filename"],
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        })
        url = f"{self.base_url}/view?{params}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            dst_path.write_bytes(resp.read())
        return dst_path

    async def run_workflow(
        self,
        workflow: Dict[str, Any],
        output_node_id: str,
        on_progress: Callable[[int, str], None],
        download_to: Path,
        progress_range: tuple[int, int] = (15, 86),
        stage_label: str = "AI 采样推理中",
    ) -> Path:
        client_id = uuid.uuid4().hex
        ws_url = f"{self.ws_url}?clientId={client_id}"
        p_start, p_end = progress_range

        async with websockets.connect(ws_url, max_size=None) as ws:
            payload = json.dumps({"prompt": workflow, "client_id": client_id}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/prompt",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            res_raw = await asyncio.to_thread(lambda: urllib.request.urlopen(req, timeout=20).read())
            prompt_id = json.loads(res_raw.decode("utf-8"))["prompt_id"]
            on_progress(p_start, f"{stage_label}（加载模型中）...")

            while True:
                msg = await ws.recv()
                if isinstance(msg, bytes):
                    continue
                data = json.loads(msg)
                mtype = data.get("type")
                mdata = data.get("data", {})

                if mtype == "progress" and mdata.get("prompt_id") in (None, prompt_id):
                    val = int(mdata.get("value", 0))
                    mx = max(int(mdata.get("max", 1)), 1)
                    pct = p_start + int((val / mx) * max(p_end - p_start - 3, 1))
                    on_progress(pct, f"{stage_label} ({val}/{mx})...")
                elif mtype == "executing" and mdata.get("prompt_id") == prompt_id:
                    node = mdata.get("node")
                    if node is None:
                        break
                    if str(node) in ("9", "10"):
                        on_progress(p_end, f"{stage_label}（正在解码画面）...")
                elif mtype == "execution_error" and mdata.get("prompt_id") == prompt_id:
                    err_msg = mdata.get("exception_message") or "ComfyUI 执行出错"
                    raise RuntimeError(err_msg)

        hist_raw = await asyncio.to_thread(
            lambda: urllib.request.urlopen(f"{self.base_url}/history/{prompt_id}", timeout=15).read()
        )
        hist = json.loads(hist_raw.decode("utf-8"))
        outputs = hist.get(prompt_id, {}).get("outputs", {})
        node_out = outputs.get(output_node_id, {})
        items = node_out.get("images") or node_out.get("videos") or node_out.get("gifs") or []
        if not items:
            raise RuntimeError("未在底层输出中找到生成的媒体文件")

        return await asyncio.to_thread(self.download_view_file, items[0], download_to)


def run_face_restore(src_png: Path, dst_png: Path, visibility: float = 0.85) -> Path:
    if not COMFY_PYTHON.exists() or not FACE_RESTORE_WORKER.exists():
        shutil.copy2(src_png, dst_png)
        return dst_png
    res = subprocess.run(
        [str(COMFY_PYTHON), str(FACE_RESTORE_WORKER), str(src_png), str(dst_png), str(visibility)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if res.returncode != 0 or not dst_png.exists():
        raise RuntimeError(f"人脸精修失败: {(res.stderr or res.stdout)[-300:]}")
    return dst_png


def upscale_image_4k(src_png: Path, dst_png: Path) -> Path:
    if not ESRGAN_EXE.exists():
        shutil.copy2(src_png, dst_png)
        return dst_png
    tmp_5k = dst_png.with_suffix(".5k.png")
    try:
        subprocess.run(
            [str(ESRGAN_EXE), "-i", str(src_png), "-o", str(tmp_5k), "-n", "realesrgan-x4plus", "-s", "4", "-t", "256", "-f", "png"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(tmp_5k),
                "-vf", "scale=3840:2160:force_original_aspect_ratio=decrease:flags=lanczos",
                str(dst_png),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        if tmp_5k.exists():
            tmp_5k.unlink(missing_ok=True)
    return dst_png


def run_tela_h3_video(
    prompt: str,
    out_mp4: Path,
    aspect: str = "16:9",
    seed: int = -1,
    ref_image_path: Optional[Path] = None,
    duration: int = 5,
) -> Path:
    if not TELA_EXE.exists():
        raise FileNotFoundError(f"未找到 Tela 程序: {TELA_EXE}")

    size_map = {
        "16:9": "1280x704",
        "9:16": "768x1152",
        "1:1": "960x960",
    }
    size = size_map.get(aspect, "1280x704")
    frames_map = {3: "73", 5: "121", 10: "241"}
    frames = frames_map.get(duration, "121")

    final_prompt = prompt.strip()
    if ref_image_path and "<Picture 1>" not in final_prompt:
        final_prompt = f"The character from <Picture 1>. {final_prompt}"

    # Tela C++/ffmpeg on Windows cannot handle non-ASCII characters (e.g. Chinese username in C:\Users\...)
    # Route both --ref and -o through a pure-ASCII staging directory under TELA_MODELS_DIR, then move to out_mp4.
    ascii_tmp = TELA_MODELS_DIR / "_studio_tmp"
    ascii_tmp.mkdir(parents=True, exist_ok=True)
    tmp_out_mp4 = ascii_tmp / f"out_{uuid.uuid4().hex[:10]}.mp4"
    tmp_ref_img: Optional[Path] = None
    if ref_image_path and ref_image_path.exists():
        tmp_ref_img = ascii_tmp / f"ref_{uuid.uuid4().hex[:10]}{ref_image_path.suffix or '.png'}"
        shutil.copy2(ref_image_path, tmp_ref_img)

    cmd = [
        str(TELA_EXE),
        "render",
        "--preview", "off",
        "--checkpoint", "minimax-h3-ref2va-int4.safetensors",
        "--quant", "dit=w4a8",
        "--quant", "vae-video-dec=int8",
        "--lora", "pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch",
        "--vram-budget", "6gb",
        "--size", size,
        "--frames", frames,
        "--prompt", final_prompt,
        "-o", str(tmp_out_mp4),
    ]
    if duration >= 10:
        cmd.extend(["--window-frames", "121", "--window-overlap", "25"])
    if seed >= 0:
        cmd.extend(["--seed", str(seed)])
    if tmp_ref_img and tmp_ref_img.exists():
        cmd.extend(["--ref", str(tmp_ref_img)])

    env = os.environ.copy()
    env["TELA_MODELS"] = str(TELA_MODELS_DIR)
    try:
        res = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=900,
        )
        if res.returncode != 0 or not tmp_out_mp4.exists():
            tail = ((res.stderr or "") + "\n" + (res.stdout or ""))[-500:]
            raise RuntimeError(f"Tela (MiniMax-H3) 生成失败: {tail}")
        shutil.move(str(tmp_out_mp4), str(out_mp4))
    finally:
        if tmp_ref_img and tmp_ref_img.exists():
            tmp_ref_img.unlink(missing_ok=True)
        if tmp_out_mp4.exists():
            tmp_out_mp4.unlink(missing_ok=True)
    return out_mp4
