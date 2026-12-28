"""
AI Short Drama Storyboard Engine:
- Manages multi-shot drama projects with persistent JSON state
- Supports locking a character reference portrait across all shots
- Supports single-shot regeneration & batch generation
- Supports BOTH:
    1) Local F5-TTS v1 Base zero-shot human voice cloning (CUDA, 5~15s reference audio)
    2) Free Microsoft edge-tts neural Chinese voices (zero GPU)
- Supports built-in or custom uploaded BGM mixing + clean Chinese subtitle burn-in + FFmpeg stitching
"""
from __future__ import annotations
import asyncio
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import edge_tts

from .config import COMFY_PYTHON, OUTPUT_DIR, TELA_MODELS_DIR

DRAMAS_DIR = OUTPUT_DIR / "dramas"
DRAMAS_DIR.mkdir(parents=True, exist_ok=True)

TTS_MODELS_DIR = Path(r"E:\download\tts-models")
F5_WORKER = Path(__file__).resolve().parent / "f5_tts_worker.py"
F5_CKPT = TTS_MODELS_DIR / "f5-tts" / "model_1250000.safetensors"
F5_REF_PRESETS = [
    {
        "id": "cosy_female_gentle",
        "name": "🌸 清甜温柔女声（古风女主 / 温柔旁白）",
        "file": str(TTS_MODELS_DIR / "ref_voices" / "cosy_female_gentle.wav"),
        "preview_url": "/static/ref_voices/cosy_female_gentle.wav",
        "ref_text": "希望你以后能够做的比我还好哟。",
    },
    {
        "id": "cosy_male_calm",
        "name": "🎙️ 沉稳磁性男声（电影解说 / 悬疑武侠）",
        "file": str(TTS_MODELS_DIR / "ref_voices" / "cosy_male_calm.wav"),
        "preview_url": "/static/ref_voices/cosy_male_calm.wav",
        "ref_text": "在那之后完全收购那家公司，因此保持管理层的一致性，利益与即将加入家族的资产保持一致，这就是我们有时不买下全部的原因。",
    },
    {
        "id": "f5_dramatic_male",
        "name": "⚔️ 戏感仙侠男声（国漫 / 戏剧张力）",
        "file": str(TTS_MODELS_DIR / "ref_voices" / "f5_builtin_zh.wav"),
        "preview_url": "/static/ref_voices/f5_dramatic_male.wav",
        "ref_text": "对，这就是我，万人敬仰的太乙真人。",
    },
    {
        "id": "epic_trailer_male",
        "name": "🎬 低沉史诗男声（大片预告 / 跨语种质感）",
        "file": str(TTS_MODELS_DIR / "ref_voices" / "epic_trailer_male.wav"),
        "preview_url": "/static/ref_voices/epic_trailer_male.wav",
        "ref_text": "We do not break. We never give in. We never back down.",
    },
    {
        "id": "custom",
        "name": "📁 上传我自己的参考音源（5～15 秒 MP3 / WAV）",
        "file": "",
        "preview_url": "",
        "ref_text": "",
    },
]
F5_REF_PRESET_MAP = {p["id"]: p for p in F5_REF_PRESETS}
BGM_BUILTIN_DIR = TTS_MODELS_DIR / "bgm"

VOICES = [
    {"id": "f5_clone", "name": "🎙️ 本地真人声音克隆（F5-TTS · 推荐，支持上传参考音源）"},
    {"id": "zh-CN-XiaoxiaoNeural", "name": "晓晓（微软云端女声 · 免显卡）"},
    {"id": "zh-CN-YunxiNeural", "name": "云希（微软云端男声 · 免显卡）"},
    {"id": "zh-CN-YunjianNeural", "name": "云健（微软电影解说 · 免显卡）"},
    {"id": "zh-CN-XiaoyiNeural", "name": "晓伊（微软清亮少女 · 免显卡）"},
    {"id": "none", "name": "不加中文旁白（仅保留原声）"},
]

BGM_PRESETS = [
    {"id": "none", "name": "无背景音乐"},
    {"id": "guofeng_zen", "name": "🎵 古风空灵禅意（内置）"},
    {"id": "cinema_suspense", "name": "🎵 电影悬疑氛围（内置）"},
    {"id": "warm_ambient", "name": "🎵 治愈暖调电影（内置）"},
    {"id": "custom", "name": "📁 使用我上传的自定义 BGM"},
]


def is_f5_available() -> bool:
    return F5_CKPT.exists() and COMFY_PYTHON.exists() and F5_WORKER.exists()


def _drama_dir(drama_id: str) -> Path:
    return DRAMAS_DIR / drama_id


def _project_file(drama_id: str) -> Path:
    return _drama_dir(drama_id) / "project.json"


def load_drama(drama_id: str) -> Optional[Dict[str, Any]]:
    pf = _project_file(drama_id)
    if not pf.exists():
        return None
    try:
        return json.loads(pf.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_drama(project: Dict[str, Any]) -> Dict[str, Any]:
    d = _drama_dir(project["id"])
    d.mkdir(parents=True, exist_ok=True)
    project["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _project_file(project["id"]).write_text(
        json.dumps(project, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return project


def list_dramas() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not DRAMAS_DIR.exists():
        return items
    for sub in DRAMAS_DIR.iterdir():
        if sub.is_dir():
            p = load_drama(sub.name)
            if p:
                items.append(p)
    items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return items


def delete_drama(drama_id: str) -> bool:
    d = _drama_dir(drama_id)
    if not d.exists():
        return False
    shutil.rmtree(d, ignore_errors=True)
    return True


def _resolve_local_output(url: str) -> Optional[Path]:
    if not url or not url.startswith("/outputs/"):
        return None
    rel = url[len("/outputs/"):]
    p = (OUTPUT_DIR / rel).resolve()
    try:
        p.relative_to(OUTPUT_DIR.resolve())
    except ValueError:
        return None
    return p if p.exists() else None


def _probe_has_audio(mp4_path: Path) -> bool:
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return "audio" in (res.stdout or "")
    except Exception:
        return False


def _probe_duration(mp4_path: Path) -> float:
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return max(0.5, float((res.stdout or "3.0").strip()))
    except Exception:
        return 3.0


def _fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


async def _synthesize_edge_tts(text: str, voice: str, out_mp3: Path) -> bool:
    clean = (text or "").strip()
    if not clean or voice == "none":
        return False
    communicate = edge_tts.Communicate(clean, voice=voice, rate="-6%")
    await communicate.save(str(out_mp3))
    return out_mp3.exists() and out_mp3.stat().st_size > 0


def _run_f5_batch_sync(
    ref_audio_ascii: Path,
    ref_text: str,
    jobs: List[Dict[str, str]],
    batch_json_path: Path,
) -> None:
    batch_json_path.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [
        str(COMFY_PYTHON),
        str(F5_WORKER),
        "--ref-audio", str(ref_audio_ascii),
        "--ref-text", ref_text,
        "--batch-json", str(batch_json_path),
        "--speed", "0.95",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-600:]
        raise RuntimeError(f"F5-TTS 本地声音克隆失败: {err_tail}")


async def assemble_drama_video(drama_id: str) -> Path:
    """
    Normalizes all completed shots, synthesizes narration via F5-TTS voice cloning OR edge-tts,
    burns clean Chinese subtitles, concatenates shots, and optionally mixes looping BGM with fade.
    Uses a pure-ASCII staging directory so Windows FFmpeg subtitle filters never choke on Chinese paths.
    """
    project = load_drama(drama_id)
    if not project:
        raise ValueError("未找到该短剧工程")

    done_shots = [s for s in project.get("shots", []) if s.get("status") == "done" and s.get("clip_url")]
    if not done_shots:
        raise ValueError("还没有任何已生成完成的分镜镜头，请先生成至少 1 个分镜")

    aspect = project.get("aspect", "16:9")
    voice = project.get("voice", "f5_clone")
    if aspect == "9:16":
        tw, th = 768, 1152
    elif aspect == "1:1":
        tw, th = 960, 960
    else:
        tw, th = 1280, 704

    ascii_work = TELA_MODELS_DIR / "_drama_tmp" / drama_id
    shutil.rmtree(ascii_work, ignore_errors=True)
    ascii_work.mkdir(parents=True, exist_ok=True)

    norm_clips: List[Path] = []
    try:
        # 1) Pre-synthesize all narration lines in ONE model load if using local F5-TTS voice cloning
        tts_files: Dict[int, Path] = {}
        if voice == "f5_clone" and is_f5_available():
            ref_preset_id = (project.get("ref_voice_preset") or "cosy_female_gentle").strip()
            ref_src: Optional[Path] = None
            ref_text = (project.get("ref_voice_text") or "").strip()

            if ref_preset_id == "custom":
                ref_src = _resolve_local_output(project.get("ref_voice_url", ""))
            else:
                preset_obj = F5_REF_PRESET_MAP.get(ref_preset_id) or F5_REF_PRESETS[0]
                cand = Path(preset_obj["file"])
                if cand.exists():
                    ref_src = cand
                    if not ref_text:
                        ref_text = preset_obj["ref_text"]

            # Fallback if custom selected without uploading a file yet
            if not ref_src or not ref_src.exists():
                fallback = F5_REF_PRESETS[0]
                ref_src = Path(fallback["file"])
                ref_text = fallback["ref_text"]

            if ref_src and ref_src.exists():
                ref_ascii = ascii_work / f"ref_voice{ref_src.suffix or '.wav'}"
                shutil.copy2(ref_src, ref_ascii)
                batch_jobs: List[Dict[str, str]] = []
                for idx, shot in enumerate(done_shots):
                    narr = (shot.get("narration") or "").strip()
                    if narr:
                        out_wav = ascii_work / f"tts_{idx:03d}.wav"
                        batch_jobs.append({"text": narr, "out": str(out_wav)})
                        tts_files[idx] = out_wav
                if batch_jobs:
                    await asyncio.to_thread(
                        _run_f5_batch_sync,
                        ref_ascii,
                        ref_text,
                        batch_jobs,
                        ascii_work / "f5_batch.json",
                    )

        # 2) Normalize each shot, apply narration audio + burn Chinese subtitles
        for idx, shot in enumerate(done_shots):
            src_clip = _resolve_local_output(shot["clip_url"])
            if not src_clip:
                raise FileNotFoundError(f"分镜 {idx + 1} 视频文件不存在: {shot['clip_url']}")

            local_src = ascii_work / f"src_{idx:03d}.mp4"
            shutil.copy2(src_clip, local_src)

            has_audio = await asyncio.to_thread(_probe_has_audio, local_src)
            clip_dur = await asyncio.to_thread(_probe_duration, local_src)
            narration = (shot.get("narration") or "").strip()

            tts_audio: Optional[Path] = None
            if narration and voice != "none":
                if voice == "f5_clone" and idx in tts_files and tts_files[idx].exists() and tts_files[idx].stat().st_size > 1000:
                    tts_audio = tts_files[idx]
                elif voice != "f5_clone":
                    tts_mp3 = ascii_work / f"tts_{idx:03d}.mp3"
                    try:
                        if await _synthesize_edge_tts(narration, voice, tts_mp3):
                            tts_audio = tts_mp3
                    except Exception:
                        tts_audio = None

            vf_parts = [
                f"scale={tw}:{th}:force_original_aspect_ratio=increase:flags=lanczos",
                f"crop={tw}:{th}",
                "fps=24",
                "format=yuv420p",
            ]
            if narration:
                srt_path = ascii_work / f"sub_{idx:03d}.srt"
                srt_content = f"1\n00:00:00,150 --> {_fmt_srt_time(max(clip_dur - 0.15, 0.8))}\n{narration}\n"
                srt_path.write_text(srt_content, encoding="utf-8")
                srt_esc = str(srt_path).replace("\\", "/").replace(":", "\\:")
                vf_parts.append(
                    f"subtitles='{srt_esc}':force_style='FontName=Microsoft YaHei,FontSize=20,"
                    f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,MarginV=24'"
                )
            vf_str = ",".join(vf_parts)

            norm_out = ascii_work / f"norm_{idx:03d}.mp4"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(local_src)]

            if tts_audio:
                cmd.extend(["-i", str(tts_audio)])
                if has_audio:
                    cmd.extend([
                        "-filter_complex",
                        f"[0:v]{vf_str}[v];[0:a]volume=0.30,aresample=44100[a0];[1:a]aresample=44100,volume=1.15,apad[a1];[a0][a1]amix=inputs=2:duration=first:dropout_transition=0[a]",
                        "-map", "[v]", "-map", "[a]",
                    ])
                else:
                    cmd.extend([
                        "-filter_complex",
                        f"[0:v]{vf_str}[v];[1:a]aresample=44100,volume=1.15,apad[a]",
                        "-map", "[v]", "-map", "[a]", "-shortest",
                    ])
            else:
                if has_audio:
                    cmd.extend(["-vf", vf_str, "-af", "aresample=44100"])
                else:
                    cmd.extend([
                        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                        "-vf", vf_str,
                        "-map", "0:v:0", "-map", "1:a:0", "-shortest",
                    ])

            cmd.extend([
                "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                "-movflags", "+faststart",
                str(norm_out),
            ])
            await asyncio.to_thread(subprocess.run, cmd, check=True)
            norm_clips.append(norm_out)

        # 3) Concatenate all normalized clips
        concat_list = ascii_work / "concat.txt"
        concat_lines = [f"file '{str(p).replace(chr(92), '/')}'" for p in norm_clips]
        concat_list.write_text("\n".join(concat_lines), encoding="utf-8")

        tmp_concat = ascii_work / "concat.mp4"
        concat_cmd = [
            "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy", "-movflags", "+faststart",
            str(tmp_concat),
        ]
        await asyncio.to_thread(subprocess.run, concat_cmd, check=True)

        # 4) Optional BGM mixing (looped + gentle volume + fade in/out)
        bgm_id = (project.get("bgm_id") or "none").strip()
        bgm_src: Optional[Path] = None
        if bgm_id == "custom":
            bgm_src = _resolve_local_output(project.get("bgm_url", ""))
        elif bgm_id and bgm_id != "none":
            cand = BGM_BUILTIN_DIR / f"{bgm_id}.mp3"
            if cand.exists():
                bgm_src = cand

        tmp_final = tmp_concat
        if bgm_src and bgm_src.exists():
            bgm_ascii = ascii_work / f"bgm{bgm_src.suffix or '.mp3'}"
            shutil.copy2(bgm_src, bgm_ascii)
            total_dur = await asyncio.to_thread(_probe_duration, tmp_concat)
            fade_out_st = max(0.2, total_dur - 1.5)
            tmp_bgm_out = ascii_work / "final_bgm.mp4"
            bgm_cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(tmp_concat),
                "-stream_loop", "-1", "-i", str(bgm_ascii),
                "-filter_complex",
                f"[1:a]aresample=44100,volume=0.22,afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.2f}:d=1.4[bgm];"
                f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=0[aout]",
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                "-movflags", "+faststart",
                str(tmp_bgm_out),
            ]
            await asyncio.to_thread(subprocess.run, bgm_cmd, check=True)
            tmp_final = tmp_bgm_out

        final_name = f"drama_{drama_id[:8]}_{uuid.uuid4().hex[:6]}.mp4"
        final_dst = OUTPUT_DIR / final_name
        shutil.move(str(tmp_final), str(final_dst))
        return final_dst
    finally:
        shutil.rmtree(ascii_work, ignore_errors=True)
