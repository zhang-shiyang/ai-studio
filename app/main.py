from __future__ import annotations
import asyncio
import json
import random
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .comfy_client import ComfyEngine, run_face_restore, run_tela_h3_video, upscale_image_4k
from .config import OUTPUT_DIR, STATIC_DIR
from .drama import (
    BGM_PRESETS,
    DRAMAS_DIR,
    F5_REF_PRESETS,
    VOICES,
    assemble_drama_video,
    delete_drama,
    is_f5_available,
    list_dramas,
    load_drama,
    save_drama,
)
from .loras import list_loras_by_arch
from .presets import PRESETS, PRESET_MAP, build_first_frame_workflow, build_workflow
from .prompt_bridge import (
    generate_drama_storyboard,
    list_public_models as list_po_models,
    optimize_visual_prompt,
)
from .prompt_library import add_favorite, delete_favorite, get_library_payload
from .translator import has_chinese, translate_zh_to_en

app = FastAPI(title="AI 极简创作台 (Black-Box ComfyUI + Tela Studio)", version="2.0.0")
engine = ComfyEngine()

TEMP_DIR = OUTPUT_DIR / "_tmp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)


@app.on_event("startup")
async def _prewarm_engine() -> None:
    """Pre-start local ComfyUI silently when the Studio web server boots in local mode."""
    try:
        if engine.mode == "local" and not await asyncio.to_thread(engine.is_alive):
            await asyncio.to_thread(engine.start_background)
    except Exception:
        pass


TASKS: Dict[str, Dict[str, Any]] = {}
HISTORY_FILE = OUTPUT_DIR / "history.json"


def load_history() -> List[Dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def append_history(entry: Dict[str, Any]) -> None:
    items = load_history()
    items.insert(0, entry)
    items = items[:80]
    HISTORY_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def get_status():
    alive = await asyncio.to_thread(engine.is_alive)
    info = engine.get_compute_info()
    return {
        "comfy_alive": alive,
        "busy": engine.gpu_lock.locked(),
        "presets_count": len(PRESETS),
        **info,
    }


@app.get("/api/compute")
async def get_compute():
    alive = await asyncio.to_thread(engine.is_alive)
    return {"comfy_alive": alive, **engine.get_compute_info()}


@app.post("/api/compute")
async def update_compute(payload: Dict[str, Any] = Body(...)):
    mode = str(payload.get("mode", "local"))
    cloud_url = str(payload.get("cloud_url", "") or "")
    try:
        info = engine.save_settings(mode=mode, cloud_url=cloud_url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    alive = await asyncio.to_thread(engine.is_alive)
    return {"ok": True, "comfy_alive": alive, **info}


@app.post("/api/engine/start")
async def start_engine():
    try:
        ok = await asyncio.to_thread(engine.start_background)
        return {"ok": ok, "message": "正在后台启动底层引擎，约 15～25 秒就绪"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/presets")
async def get_presets():
    return {"presets": PRESETS}


@app.get("/api/loras")
async def get_loras():
    return {"loras": list_loras_by_arch()}


@app.get("/api/history")
async def get_history():
    return {"items": load_history()}


@app.delete("/api/history/{item_id}")
async def delete_history_item(item_id: str):
    items = load_history()
    target = next((it for it in items if it.get("id") == item_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="未找到该作品记录")

    out_url = target.get("output_url", "")
    if out_url.startswith("/outputs/"):
        fname = Path(out_url).name
        fpath = (OUTPUT_DIR / fname).resolve()
        if fpath.parent == OUTPUT_DIR.resolve() and fpath.exists():
            fpath.unlink(missing_ok=True)

    new_items = [it for it in items if it.get("id") != item_id]
    HISTORY_FILE.write_text(json.dumps(new_items, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "deleted": item_id}


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str):
    task = TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


async def _execute_face_restore_only(task_id: str, src_output_url: str, visibility: float) -> None:
    task = TASKS[task_id]

    def update(pct: int, msg: str) -> None:
        task["progress"] = pct
        task["message"] = msg

    try:
        if engine.gpu_lock.locked():
            update(5, "前方有任务正在占用显卡，排队等待中...")

        async with engine.gpu_lock:
            t0 = time.time()
            task["status"] = "running"
            src_file = (OUTPUT_DIR / Path(src_output_url).name).resolve()
            if src_file.parent != OUTPUT_DIR.resolve() or not src_file.exists():
                raise FileNotFoundError("找不到要精修的原图文件")

            update(20, "正在释放显存并加载 GFPGAN v1.4 人脸精修模型...")
            await asyncio.to_thread(engine.free_vram)

            out_name = f"facerestore_{task_id[:8]}.png"
            dst_file = OUTPUT_DIR / out_name
            update(55, "正在执行高精度人脸五官精修...")
            await asyncio.to_thread(run_face_restore, src_file, dst_file, visibility)

            elapsed = round(time.time() - t0, 1)
            task["status"] = "done"
            task["progress"] = 100
            task["message"] = f"人脸精修完成（耗时 {elapsed} 秒）"
            task["elapsed"] = elapsed
            task["output_url"] = f"/outputs/{out_name}"
            task["media_type"] = "image"

            append_history({
                "id": task_id,
                "preset_id": "face_restore",
                "preset_name": "人脸精修 (GFPGAN v1.4)",
                "prompt": f"对作品 {src_file.name} 执行 GFPGAN v1.4 人脸精修",
                "translated_prompt": "",
                "aspect": "原图比例",
                "seed": 0,
                "upscale_4k": False,
                "media_type": "image",
                "output_url": task["output_url"],
                "elapsed": elapsed,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
    except Exception as e:
        task["status"] = "error"
        task["message"] = f"人脸精修失败: {e}"


@app.post("/api/face-restore")
async def standalone_face_restore(
    output_url: str = Form(...),
    visibility: float = Form(0.85),
):
    if not output_url.startswith("/outputs/"):
        raise HTTPException(status_code=400, detail="无效的图片地址")
    task_id = uuid.uuid4().hex
    TASKS[task_id] = {
        "id": task_id,
        "status": "queued",
        "progress": 5,
        "message": "正在创建人脸精修任务...",
        "preset_id": "face_restore",
        "media_type": "image",
        "output_url": None,
        "seed": 0,
        "elapsed": 0,
    }
    asyncio.create_task(_execute_face_restore_only(task_id, output_url, visibility))
    return {"task_id": task_id}


async def _execute_task(
    task_id: str,
    preset_id: str,
    prompt: str,
    negative_prompt: str,
    aspect: str,
    duration: int,
    seed: Optional[int],
    face_restore: bool,
    upscale_4k: bool,
    local_ref_path: Optional[Path],
    lora_id: str = "",
    lora_strength: Optional[float] = None,
) -> None:
    task = TASKS[task_id]

    def update(pct: int, msg: str) -> None:
        task["progress"] = pct
        task["message"] = msg

    try:
        if engine.gpu_lock.locked():
            update(2, "前方有任务正在占用显卡，排队等待中...")

        async with engine.gpu_lock:
            t0 = time.time()
            task["status"] = "running"
            preset = PRESET_MAP[preset_id]

            effective_prompt = prompt
            translated_en = ""
            if has_chinese(prompt):
                update(6, "检测到中文提示词，正在自动翻译为英文...")
                effective_prompt, did_tr = await asyncio.to_thread(translate_zh_to_en, prompt)
                if did_tr:
                    translated_en = effective_prompt
                    task["translated_prompt"] = translated_en

            effective_neg = negative_prompt
            if has_chinese(negative_prompt):
                effective_neg, _ = await asyncio.to_thread(translate_zh_to_en, negative_prompt)

            # ===== Branch A: Tela (MiniMax-H3) Native Audio-Video Engine =====
            if preset.get("engine") == "tela":
                actual_seed = seed if (seed is not None and seed >= 0) else random.randint(1, 2**31 - 1)
                task["seed"] = actual_seed
                update(10, "正在释放 ComfyUI 显存以腾出完整 8GB 给 MiniMax-H3...")
                await asyncio.to_thread(engine.stop_local_for_tela)
                await asyncio.sleep(1.5)

                out_name = f"{preset_id}_{task_id[:8]}.mp4"
                final_path = OUTPUT_DIR / out_name
                update(20, f"Tela (MiniMax-H3) 正在本地推理 {duration} 秒带配音视频...")
                await asyncio.to_thread(
                    run_tela_h3_video,
                    effective_prompt,
                    final_path,
                    aspect,
                    actual_seed,
                    local_ref_path,
                    duration,
                )
            else:
                # ===== Branch B: ComfyUI Engine (Local or Cloud) =====
                await engine.ensure_ready(update)

                uploaded_ref_name: Optional[str] = None
                if local_ref_path and local_ref_path.exists():
                    update(10, "正在上传参考首帧图至算力节点...")
                    uploaded_ref_name = await asyncio.to_thread(engine.upload_image, local_ref_path)

                two_stage_style = preset.get("two_stage_style")
                ext = ".mp4" if preset["media_type"] == "video" else ".png"
                raw_local = TEMP_DIR / f"raw_{task_id[:8]}{ext}"

                if two_stage_style and not uploaded_ref_name:
                    stage1_seed = seed if (seed is not None and seed >= 0) else random.randint(1, 2**31 - 1)
                    s1_wf, s1_out_node = build_first_frame_workflow(
                        style=two_stage_style,
                        prompt=effective_prompt,
                        aspect=aspect,
                        seed=stage1_seed,
                        duration=duration,
                        lora_id=lora_id,
                        lora_strength=lora_strength,
                    )
                    s1_label = (
                        "第 1/2 阶段：生成高精细真人首帧"
                        if two_stage_style == "photorealistic"
                        else "第 1/2 阶段：生成剧场版动画首帧"
                    )
                    s1_local = TEMP_DIR / f"s1_{task_id[:8]}.png"
                    await engine.run_workflow(
                        s1_wf, s1_out_node, update, download_to=s1_local, progress_range=(12, 34), stage_label=s1_label
                    )
                    uploaded_ref_name = await asyncio.to_thread(engine.upload_image, s1_local)
                    s1_local.unlink(missing_ok=True)
                    update(36, "高精细首帧已完成，正在释放显存并进入视频生成...")
                    await asyncio.to_thread(engine.free_vram)

                    wf, out_node, actual_seed = build_workflow(
                        preset_id=preset_id,
                        prompt=effective_prompt,
                        negative_prompt=effective_neg,
                        aspect=aspect,
                        seed=stage1_seed,
                        ref_image_name=uploaded_ref_name,
                        duration=duration,
                    )
                    task["seed"] = actual_seed
                    await engine.run_workflow(
                        wf, out_node, update, download_to=raw_local, progress_range=(38, 95), stage_label="第 2/2 阶段：高清视频动态化"
                    )
                else:
                    wf, out_node, actual_seed = build_workflow(
                        preset_id=preset_id,
                        prompt=effective_prompt,
                        negative_prompt=effective_neg,
                        aspect=aspect,
                        seed=seed,
                        ref_image_name=uploaded_ref_name,
                        duration=duration,
                        lora_id=lora_id,
                        lora_strength=lora_strength,
                    )
                    task["seed"] = actual_seed
                    await engine.run_workflow(wf, out_node, update, download_to=raw_local)

                out_name = f"{preset_id}_{task_id[:8]}{ext}"
                final_path = OUTPUT_DIR / out_name
                work_path = raw_local

                # Optional GFPGAN v1.4 Face Restore (images only)
                if face_restore and preset["media_type"] == "image":
                    update(88, "正在释放显存并执行 GFPGAN v1.4 人脸精修...")
                    await asyncio.to_thread(engine.free_vram)
                    fr_tmp = TEMP_DIR / f"fr_{task_id[:8]}.png"
                    await asyncio.to_thread(run_face_restore, work_path, fr_tmp, 0.85)
                    work_path = fr_tmp

                # Optional RealESRGAN 4K Upscale (images only)
                if upscale_4k and preset["media_type"] == "image":
                    update(93, "正在进行 RealESRGAN 4K 超清锐化...")
                    await asyncio.to_thread(engine.free_vram)
                    await asyncio.to_thread(upscale_image_4k, work_path, final_path)
                else:
                    shutil.copy2(work_path, final_path)

                # Cleanup temp files
                for tmp_f in (raw_local, TEMP_DIR / f"fr_{task_id[:8]}.png"):
                    tmp_f.unlink(missing_ok=True)

            elapsed = round(time.time() - t0, 1)
            task["status"] = "done"
            task["progress"] = 100
            task["message"] = f"生成完成（耗时 {elapsed} 秒）"
            task["elapsed"] = elapsed
            task["output_url"] = f"/outputs/{out_name}"
            task["media_type"] = preset["media_type"]

            append_history({
                "id": task_id,
                "preset_id": preset_id,
                "preset_name": preset["name"],
                "prompt": prompt,
                "translated_prompt": translated_en,
                "aspect": aspect,
                "duration": duration if preset["media_type"] == "video" else 0,
                "seed": task["seed"],
                "face_restore": face_restore,
                "upscale_4k": upscale_4k,
                "media_type": preset["media_type"],
                "output_url": task["output_url"],
                "elapsed": elapsed,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
    except Exception as e:
        task["status"] = "error"
        task["message"] = f"生成失败: {e}"
    finally:
        if local_ref_path and local_ref_path.parent == TEMP_DIR:
            local_ref_path.unlink(missing_ok=True)


@app.post("/api/generate")
async def generate(
    preset_id: str = Form(...),
    prompt: str = Form(...),
    negative_prompt: str = Form(""),
    aspect: str = Form("16:9"),
    duration: int = Form(3),
    seed: int = Form(-1),
    face_restore: bool = Form(False),
    upscale_4k: bool = Form(False),
    lora_id: str = Form(""),
    lora_strength: float = Form(-1.0),
    ref_output_url: str = Form(""),
    ref_image: Optional[UploadFile] = File(None),
):
    if preset_id not in PRESET_MAP:
        raise HTTPException(status_code=400, detail="无效的套餐类型")
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="请输入画面描述提示词")

    local_ref_path: Optional[Path] = None
    if ref_image and ref_image.filename:
        suffix = Path(ref_image.filename).suffix or ".png"
        local_ref_path = TEMP_DIR / f"upload_{uuid.uuid4().hex[:8]}{suffix}"
        local_ref_path.write_bytes(await ref_image.read())
    elif ref_output_url and ref_output_url.startswith("/outputs/"):
        src_fname = Path(ref_output_url).name
        src_file = (OUTPUT_DIR / src_fname).resolve()
        if src_file.parent == OUTPUT_DIR.resolve() and src_file.exists():
            local_ref_path = src_file

    task_id = uuid.uuid4().hex
    TASKS[task_id] = {
        "id": task_id,
        "status": "queued",
        "progress": 1,
        "message": "任务已创建，准备启动...",
        "preset_id": preset_id,
        "media_type": PRESET_MAP[preset_id]["media_type"],
        "output_url": None,
        "seed": seed,
        "elapsed": 0,
    }
    asyncio.create_task(
        _execute_task(
            task_id=task_id,
            preset_id=preset_id,
            prompt=prompt,
            negative_prompt=negative_prompt,
            aspect=aspect,
            duration=duration if duration in (3, 5, 10) else 3,
            seed=seed if seed >= 0 else None,
            face_restore=face_restore,
            upscale_4k=upscale_4k,
            local_ref_path=local_ref_path,
            lora_id=lora_id,
            lora_strength=lora_strength if lora_strength > 0 else None,
        )
    )
    return {"task_id": task_id}


# ==================== AI Short Drama Storyboard API ====================

def _resolve_output_url(url: str) -> Optional[Path]:
    if not url or not url.startswith("/outputs/"):
        return None
    rel = url[len("/outputs/"):]
    p = (OUTPUT_DIR / rel).resolve()
    try:
        p.relative_to(OUTPUT_DIR.resolve())
    except ValueError:
        return None
    return p if p.exists() else None


def _update_shot_state(drama_id: str, shot_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
    proj = load_drama(drama_id)
    if not proj:
        return None
    for s in proj.get("shots", []):
        if s.get("id") == shot_id:
            s.update(fields)
            break
    return save_drama(proj)


def _extract_last_frame(mp4_path: Path, out_png: Path) -> Optional[Path]:
    import subprocess
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-sseof", "-0.12",
                "-i", str(mp4_path), "-frames:v", "1", "-q:v", "2",
                str(out_png),
            ],
            check=True,
            timeout=20,
        )
        return out_png if out_png.exists() else None
    except Exception:
        return None


async def _run_single_drama_shot(drama_id: str, shot_id: str) -> None:
    proj = load_drama(drama_id)
    if not proj:
        return
    shot = next((s for s in proj.get("shots", []) if s.get("id") == shot_id), None)
    if not shot:
        return

    _update_shot_state(drama_id, shot_id, status="queued", message="排队等待显卡...")

    try:
        async with engine.gpu_lock:
            t0 = time.time()
            proj = load_drama(drama_id)
            if not proj:
                return
            shots_list = proj.get("shots", [])
            shot_idx = next((i for i, s in enumerate(shots_list) if s.get("id") == shot_id), -1)
            if shot_idx < 0:
                return
            shot = shots_list[shot_idx]

            preset_id = proj.get("engine", "tela_h3_audio_video")
            if preset_id not in PRESET_MAP:
                preset_id = "tela_h3_audio_video"
            preset = PRESET_MAP[preset_id]
            aspect = proj.get("aspect", "16:9")
            duration = int(shot.get("duration", 5))
            if duration not in (3, 5, 10):
                duration = 5

            prompt = (shot.get("prompt") or "").strip()
            if not prompt:
                raise ValueError("该分镜缺少画面提示词")

            _update_shot_state(drama_id, shot_id, status="running", message="正在准备提示词与引擎...")
            effective_prompt = prompt
            if has_chinese(prompt):
                _update_shot_state(drama_id, shot_id, message="正在自动翻译中文提示词...")
                effective_prompt, _ = await asyncio.to_thread(translate_zh_to_en, prompt)

            local_ref_path = _resolve_output_url(proj.get("ref_url", ""))
            # Continuous Long-Take Mode: chain previous shot's last frame as next shot's first frame
            if proj.get("continuous_mode") and shot_idx > 0:
                prev_shot = shots_list[shot_idx - 1]
                prev_clip = _resolve_output_url(prev_shot.get("clip_url", ""))
                if prev_clip:
                    _update_shot_state(drama_id, shot_id, message="一镜到底：正在提取上一镜尾帧作为首帧...")
                    lf_path = TEMP_DIR / f"lastframe_{drama_id[:6]}_{shot_id[:6]}.png"
                    extracted = await asyncio.to_thread(_extract_last_frame, prev_clip, lf_path)
                    if extracted:
                        local_ref_path = extracted
            actual_seed = random.randint(1, 2**31 - 1)

            clip_dir = DRAMAS_DIR / drama_id
            clip_dir.mkdir(parents=True, exist_ok=True)
            clip_name = f"shot_{shot_id[:6]}_{uuid.uuid4().hex[:6]}.mp4"
            final_clip_path = clip_dir / clip_name

            def _shot_progress(pct: int, msg: str) -> None:
                _update_shot_state(drama_id, shot_id, status="running", message=f"{msg} ({pct}%)")

            if preset.get("engine") == "tela":
                _update_shot_state(drama_id, shot_id, message="释放显存，启动 MiniMax-H3...")
                await asyncio.to_thread(engine.stop_local_for_tela)
                await asyncio.sleep(1.5)
                _update_shot_state(drama_id, shot_id, message=f"MiniMax-H3 正在渲染 {duration} 秒镜头...")
                await asyncio.to_thread(
                    run_tela_h3_video,
                    effective_prompt,
                    final_clip_path,
                    aspect,
                    actual_seed,
                    local_ref_path,
                    duration,
                )
            else:
                await engine.ensure_ready(_shot_progress)
                uploaded_ref_name: Optional[str] = None
                if local_ref_path and local_ref_path.exists():
                    _update_shot_state(drama_id, shot_id, message="正在上传角色参考图...")
                    uploaded_ref_name = await asyncio.to_thread(engine.upload_image, local_ref_path)

                two_stage_style = preset.get("two_stage_style")
                if two_stage_style and not uploaded_ref_name:
                    s1_wf, s1_out_node = build_first_frame_workflow(
                        style=two_stage_style,
                        prompt=effective_prompt,
                        aspect=aspect,
                        seed=actual_seed,
                        duration=duration,
                    )
                    s1_local = TEMP_DIR / f"drama_s1_{uuid.uuid4().hex[:8]}.png"
                    await engine.run_workflow(
                        s1_wf, s1_out_node, _shot_progress, download_to=s1_local,
                        progress_range=(10, 35), stage_label="第 1/2 阶段：生成分镜首帧",
                    )
                    uploaded_ref_name = await asyncio.to_thread(engine.upload_image, s1_local)
                    s1_local.unlink(missing_ok=True)
                    await asyncio.to_thread(engine.free_vram)

                wf, out_node, actual_seed = build_workflow(
                    preset_id=preset_id,
                    prompt=effective_prompt,
                    negative_prompt="",
                    aspect=aspect,
                    seed=actual_seed,
                    ref_image_name=uploaded_ref_name,
                    duration=duration,
                )
                await engine.run_workflow(
                    wf, out_node, _shot_progress, download_to=final_clip_path,
                    progress_range=(38, 98), stage_label=f"正在渲染 {duration} 秒分镜视频",
                )

            elapsed = round(time.time() - t0, 1)
            _update_shot_state(
                drama_id,
                shot_id,
                status="done",
                clip_url=f"/outputs/dramas/{drama_id}/{clip_name}",
                seed=actual_seed,
                elapsed=elapsed,
                message=f"已完成（{elapsed}s）",
            )
    except Exception as e:
        _update_shot_state(drama_id, shot_id, status="error", message=f"失败: {e}")


async def _run_all_pending_shots(drama_id: str) -> None:
    proj = load_drama(drama_id)
    if not proj:
        return
    pending_ids = [s["id"] for s in proj.get("shots", []) if s.get("status") != "done"]
    for sid in pending_ids:
        await _run_single_drama_shot(drama_id, sid)


async def _run_drama_assemble(drama_id: str) -> None:
    proj = load_drama(drama_id)
    if not proj:
        return
    use_f5 = proj.get("voice") == "f5_clone" and is_f5_available()
    proj["assemble_status"] = "running"
    proj["assemble_message"] = (
        "正在使用本地 F5-TTS 克隆真人配音、混入 BGM 并拼接完整短片..."
        if use_f5
        else "正在合成中文旁白、混入 BGM、烧录字幕并拼接完整短片..."
    )
    save_drama(proj)
    try:
        t0 = time.time()
        if use_f5:
            async with engine.gpu_lock:
                await asyncio.to_thread(engine.free_vram)
                final_path = await assemble_drama_video(drama_id)
        else:
            final_path = await assemble_drama_video(drama_id)
        elapsed = round(time.time() - t0, 1)
        proj = load_drama(drama_id)
        if not proj:
            return
        final_url = f"/outputs/{final_path.name}"
        proj["final_url"] = final_url
        proj["assemble_status"] = "done"
        proj["assemble_message"] = f"完整短片合成成功！（耗时 {elapsed}s）"
        save_drama(proj)

        append_history({
            "id": uuid.uuid4().hex,
            "preset_id": "ai_drama",
            "preset_name": f"AI 短剧 · {proj.get('title', '未命名')}",
            "prompt": f"共 {len([s for s in proj.get('shots', []) if s.get('status') == 'done'])} 个分镜拼接成片",
            "translated_prompt": "",
            "aspect": proj.get("aspect", "16:9"),
            "duration": sum(int(s.get("duration", 5)) for s in proj.get("shots", []) if s.get("status") == "done"),
            "seed": 0,
            "media_type": "video",
            "output_url": final_url,
            "elapsed": elapsed,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
    except Exception as e:
        proj = load_drama(drama_id)
        if proj:
            proj["assemble_status"] = "error"
            proj["assemble_message"] = f"合成失败: {e}"
            save_drama(proj)


@app.get("/api/dramas")
async def api_list_dramas():
    return {
        "dramas": list_dramas(),
        "voices": VOICES,
        "f5_presets": [
            {"id": p["id"], "name": p["name"], "preview_url": p["preview_url"], "ref_text": p["ref_text"]}
            for p in F5_REF_PRESETS
        ],
        "bgms": BGM_PRESETS,
        "f5_available": is_f5_available(),
    }


@app.get("/api/dramas/{drama_id}")
async def api_get_drama(drama_id: str):
    proj = load_drama(drama_id)
    if not proj:
        raise HTTPException(status_code=404, detail="未找到该短剧工程")
    return proj


@app.post("/api/dramas")
async def api_save_drama(
    drama_id: str = Form(""),
    title: str = Form("未命名短剧"),
    engine_id: str = Form("tela_h3_audio_video"),
    aspect: str = Form("16:9"),
    voice: str = Form("f5_clone"),
    ref_voice_preset: str = Form("cosy_female_gentle"),
    ref_voice_url: str = Form(""),
    ref_voice_text: str = Form(""),
    bgm_id: str = Form("guofeng_zen"),
    bgm_url: str = Form(""),
    continuous_mode: bool = Form(False),
    shots_json: str = Form("[]"),
    ref_url: str = Form(""),
    ref_image: Optional[UploadFile] = File(None),
    ref_voice_file: Optional[UploadFile] = File(None),
    bgm_file: Optional[UploadFile] = File(None),
):
    did = drama_id.strip() or uuid.uuid4().hex[:12]
    existing = load_drama(did) or {}
    existing_shots = {s["id"]: s for s in existing.get("shots", []) if "id" in s}

    try:
        raw_shots = json.loads(shots_json)
        if not isinstance(raw_shots, list):
            raise ValueError("shots_json 必须是数组")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"分镜数据格式错误: {e}")

    merged_shots: List[Dict[str, Any]] = []
    for item in raw_shots:
        sid = str(item.get("id") or uuid.uuid4().hex[:8])
        prev = existing_shots.get(sid, {})
        merged_shots.append({
            "id": sid,
            "act": str(item.get("act") or prev.get("act") or ""),
            "prompt": str(item.get("prompt") or ""),
            "narration": str(item.get("narration") or ""),
            "duration": int(item.get("duration") or 5),
            "status": prev.get("status", "idle"),
            "message": prev.get("message", "待生成"),
            "clip_url": prev.get("clip_url", ""),
            "elapsed": prev.get("elapsed", 0),
            "seed": prev.get("seed", 0),
        })

    final_ref_url = ref_url.strip()
    if ref_image and ref_image.filename:
        suffix = Path(ref_image.filename).suffix or ".png"
        d_dir = DRAMAS_DIR / did
        d_dir.mkdir(parents=True, exist_ok=True)
        ref_fname = f"ref_{uuid.uuid4().hex[:6]}{suffix}"
        (d_dir / ref_fname).write_bytes(await ref_image.read())
        final_ref_url = f"/outputs/dramas/{did}/{ref_fname}"

    final_ref_voice_url = ref_voice_url.strip()
    if ref_voice_file and ref_voice_file.filename:
        suffix = Path(ref_voice_file.filename).suffix or ".wav"
        d_dir = DRAMAS_DIR / did
        d_dir.mkdir(parents=True, exist_ok=True)
        v_fname = f"ref_voice_{uuid.uuid4().hex[:6]}{suffix}"
        (d_dir / v_fname).write_bytes(await ref_voice_file.read())
        final_ref_voice_url = f"/outputs/dramas/{did}/{v_fname}"
        ref_voice_preset = "custom"

    final_bgm_url = bgm_url.strip()
    if bgm_file and bgm_file.filename:
        suffix = Path(bgm_file.filename).suffix or ".mp3"
        d_dir = DRAMAS_DIR / did
        d_dir.mkdir(parents=True, exist_ok=True)
        b_fname = f"bgm_{uuid.uuid4().hex[:6]}{suffix}"
        (d_dir / b_fname).write_bytes(await bgm_file.read())
        final_bgm_url = f"/outputs/dramas/{did}/{b_fname}"
        bgm_id = "custom"

    project = {
        "id": did,
        "title": title.strip() or "未命名短剧",
        "engine": engine_id if engine_id in PRESET_MAP else "tela_h3_audio_video",
        "aspect": aspect if aspect in ("16:9", "9:16", "1:1") else "16:9",
        "voice": voice,
        "ref_voice_preset": ref_voice_preset,
        "ref_voice_url": final_ref_voice_url,
        "ref_voice_text": ref_voice_text.strip(),
        "bgm_id": bgm_id,
        "bgm_url": final_bgm_url,
        "continuous_mode": bool(continuous_mode),
        "ref_url": final_ref_url,
        "shots": merged_shots,
        "final_url": existing.get("final_url", ""),
        "assemble_status": existing.get("assemble_status", "idle"),
        "assemble_message": existing.get("assemble_message", ""),
        "created_at": existing.get("created_at") or time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return save_drama(project)


@app.delete("/api/dramas/{drama_id}")
async def api_delete_drama(drama_id: str):
    ok = delete_drama(drama_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该短剧工程")
    return {"ok": True, "deleted": drama_id}


@app.post("/api/dramas/{drama_id}/shots/{shot_id}/generate")
async def api_generate_drama_shot(drama_id: str, shot_id: str):
    proj = load_drama(drama_id)
    if not proj:
        raise HTTPException(status_code=404, detail="未找到该短剧工程")
    if not any(s.get("id") == shot_id for s in proj.get("shots", [])):
        raise HTTPException(status_code=404, detail="未找到该分镜")
    asyncio.create_task(_run_single_drama_shot(drama_id, shot_id))
    return {"ok": True}


@app.post("/api/dramas/{drama_id}/generate-all")
async def api_generate_all_drama_shots(drama_id: str):
    proj = load_drama(drama_id)
    if not proj:
        raise HTTPException(status_code=404, detail="未找到该短剧工程")
    asyncio.create_task(_run_all_pending_shots(drama_id))
    return {"ok": True}


@app.post("/api/dramas/{drama_id}/assemble")
async def api_assemble_drama(drama_id: str):
    proj = load_drama(drama_id)
    if not proj:
        raise HTTPException(status_code=404, detail="未找到该短剧工程")
    asyncio.create_task(_run_drama_assemble(drama_id))
    return {"ok": True}


# ==================== Prompt Optimizer Local Bridge API ====================

@app.get("/api/prompt-optimizer/status")
async def api_po_status():
    models = await asyncio.to_thread(list_po_models)
    return {"connected": len(models) > 0, "models": models}


@app.post("/api/prompt-optimizer/optimize")
async def api_po_optimize(payload: Dict[str, Any] = Body(...)):
    raw_prompt = str(payload.get("prompt") or "").strip()
    if not raw_prompt:
        raise HTTPException(status_code=400, detail="请先输入简短的画面想法")
    preset_id = str(payload.get("preset_id") or "")
    preset = PRESET_MAP.get(preset_id, {})
    preset_name = preset.get("name", "电影级创作")
    media_type = preset.get("media_type", "image")
    model_key = str(payload.get("model_key") or "")
    try:
        return await asyncio.to_thread(optimize_visual_prompt, raw_prompt, preset_name, media_type, model_key)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/prompt-optimizer/storyboard")
async def api_po_storyboard(payload: Dict[str, Any] = Body(...)):
    story_idea = str(payload.get("story") or "").strip()
    if not story_idea:
        raise HTTPException(status_code=400, detail="请先输入一句话故事梗概或长镜头想法")
    shot_count = int(payload.get("shot_count") or 5)
    duration_per_shot = int(payload.get("duration") or 3)
    engine_id = str(payload.get("engine_id") or "tela_h3_audio_video")
    has_ref = bool(payload.get("has_ref", True))
    model_key = str(payload.get("model_key") or "")
    try:
        return await asyncio.to_thread(
            generate_drama_storyboard,
            story_idea,
            shot_count,
            duration_per_shot,
            engine_id,
            has_ref,
            model_key,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/prompt-library")
async def api_get_prompt_library():
    return get_library_payload()


@app.post("/api/prompt-library/favorites")
async def api_add_prompt_favorite(payload: Dict[str, Any] = Body(...)):
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="提示词内容不能为空")
    title = str(payload.get("title") or "").strip() or (prompt[:14] + ("..." if len(prompt) > 14 else ""))
    category = str(payload.get("category") or "古风仙侠")
    target = str(payload.get("target") or "single")
    return add_favorite(title=title, prompt=prompt, category=category, target=target)


@app.delete("/api/prompt-library/favorites/{fav_id}")
async def api_delete_prompt_favorite(fav_id: str):
    ok = delete_favorite(fav_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该收藏")
    return {"ok": True}


app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
