"""
Modular Style LoRA Registry & Auto-Scanner for ComfyUI.
Strictly separates LoRAs by base architecture (`zimage` vs `illustrious`)
so users never hit incompatible model/LoRA errors, while allowing any custom
.safetensors dropped into ComfyUI/models/loras/ to appear automatically.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import COMFY_ROOT

LORAS_DIR = COMFY_ROOT / "ComfyUI" / "models" / "loras"

CURATED_LORAS: List[Dict[str, Any]] = [
    # ===== Z-Image Turbo (写实真人底座) =====
    {
        "id": "zimage_none",
        "arch": "zimage",
        "name": "纯净原片（无 LoRA）",
        "badge": "中性百搭",
        "description": "不套任何画风滤镜，写什么就拍什么（现代、古风、科幻、人像通用）。",
        "file": "",
        "default_strength": 0.0,
        "trigger": "",
    },
    {
        "id": "zimage_realism_pro",
        "arch": "zimage",
        "name": "极致真实肌理（Realism）",
        "badge": "写实首选",
        "description": "顶级高下载量写实 LoRA，强化自然皮肤毛孔、真实发丝与相机光学景深。",
        "file": "zimage\\zimage_realism_pro.safetensors",
        "default_strength": 0.75,
        "trigger": "photorealistic raw photography, natural skin texture",
    },
    {
        "id": "zimage_ultra_clarity",
        "arch": "zimage",
        "name": "棚拍超清锐化（DeJPEG）",
        "badge": "榜首清晰",
        "description": "4.5W+ 下载榜首 LoRA，彻底去除 AI 雾蒙蒙与塑料感，画质锐利通透。",
        "file": "zimage\\zimage_ultra_clarity_dejpeg.safetensors",
        "default_strength": 0.65,
        "trigger": "ultra sharp focus, studio high detail",
    },
    {
        "id": "zimage_reversal_film",
        "arch": "zimage",
        "name": "电影反转胶片（Film）",
        "badge": "胶片人像",
        "description": "复古反转胶片色彩、微颗粒与高级电影人像光影，适合氛围感大片。",
        "file": "zimage\\zimage_reversal_film.safetensors",
        "default_strength": 0.75,
        "trigger": "reversal film photography, cinematic analog color grading",
    },
    {
        "id": "zimage_classic_oil",
        "arch": "zimage",
        "name": "古典油画厚涂（Oil Art）",
        "badge": "艺术油画",
        "description": "古典大师级油画笔触与戏剧明暗对比，适合奇幻、史诗与艺术人像。",
        "file": "zimage\\zimage_classic_oil.safetensors",
        "default_strength": 0.75,
        "trigger": "classic oil painting style, rich brushwork, dramatic lighting",
    },

    # ===== WAI-Illustrious v17 (二次元动画底座) =====
    {
        "id": "il_none",
        "arch": "illustrious",
        "name": "纯净剧场版（无 LoRA）",
        "badge": "中性百搭",
        "description": "标准高精细二次元剧场版作画，不偏向特定画师，通用百搭。",
        "file": "",
        "default_strength": 0.0,
        "trigger": "",
    },
    {
        "id": "il_anime_screencap",
        "arch": "illustrious",
        "name": "剧场版动画电影截图",
        "badge": "番剧电影",
        "description": "3.3K+ 下载热门 LoRA，纯正高预算日系动画电影原画截图质感，线条干净通透。",
        "file": "illustrious\\il_anime_screencap.safetensors",
        "default_strength": 0.80,
        "trigger": "anime screencap, theatrical anime film still",
    },
    {
        "id": "il_theobrobine_painterly",
        "arch": "illustrious",
        "name": "唯美厚涂幻想插画",
        "badge": "半写实厚涂",
        "description": "精致半写实厚涂笔触与柔美光影，适合奇幻、古风仙侠与唯美角色原画。",
        "file": "illustrious\\il_theobrobine_painterly.safetensors",
        "default_strength": 0.80,
        "trigger": "painterly illustration, luminous skin, atmospheric volumetric lighting",
    },
    {
        "id": "il_rimix_glow",
        "arch": "illustrious",
        "name": "梦幻光影唯美精绘",
        "badge": "高光氛围",
        "description": "柔和丁达尔逆光与细腻珠光色彩，人物五官与发丝质感极具视觉冲击力。",
        "file": "illustrious\\il_rimix_glow.safetensors",
        "default_strength": 0.75,
        "trigger": "dramatic rim light, glowing atmosphere, ultra detailed anime illustration",
    },
    {
        "id": "il_coldarsenal_cinema",
        "arch": "illustrious",
        "name": "暗调电影概念插画",
        "badge": "暗调史诗",
        "description": "冷暖对比强烈的电影级概念画风，非常适合雨夜武侠、赛博朋克与暗黑奇幻。",
        "file": "illustrious\\il_coldarsenal_cinema.safetensors",
        "default_strength": 0.80,
        "trigger": "cinematic dark lighting, dramatic contrast, epic concept art",
    },
]

CURATED_MAP = {item["id"]: item for item in CURATED_LORAS}


def _file_installed(rel_file: str) -> bool:
    if not rel_file:
        return True
    p = LORAS_DIR / Path(rel_file.replace("\\", "/"))
    return p.exists() and p.stat().st_size > 1_000_000


def list_loras_by_arch() -> Dict[str, List[Dict[str, Any]]]:
    by_arch: Dict[str, List[Dict[str, Any]]] = {"zimage": [], "illustrious": []}
    known_rel_lower = set()

    for item in CURATED_LORAS:
        installed = _file_installed(item["file"])
        if item["file"]:
            known_rel_lower.add(item["file"].replace("/", "\\").lower())
        by_arch[item["arch"]].append({
            **item,
            "installed": installed,
            "is_custom": False,
        })

    # Auto-discover any extra custom .safetensors placed by the user
    if LORAS_DIR.exists():
        for f in sorted(LORAS_DIR.rglob("*.safetensors")):
            if f.stat().st_size < 1_000_000:
                continue
            rel_win = str(f.relative_to(LORAS_DIR)).replace("/", "\\")
            if rel_win.lower() in known_rel_lower:
                continue
            parts = f.relative_to(LORAS_DIR).parts
            if len(parts) >= 2 and parts[0].lower() == "zimage":
                target_arches = ["zimage"]
            elif len(parts) >= 2 and parts[0].lower() == "illustrious":
                target_arches = ["illustrious"]
            else:
                # Skip known incompatible Flux/Krea LoRA from zimage/illustrious lists
                if "krea" in f.name.lower():
                    continue
                target_arches = ["illustrious"]
            for arch in target_arches:
                by_arch[arch].append({
                    "id": f"custom::{rel_win}",
                    "arch": arch,
                    "name": f.stem,
                    "badge": "本地自定义",
                    "description": f"自动扫描自 loras\\{rel_win}",
                    "file": rel_win,
                    "default_strength": 0.75,
                    "trigger": "",
                    "installed": True,
                    "is_custom": True,
                })
    return by_arch


def resolve_lora(lora_id: str, arch: str, custom_strength: Optional[float] = None) -> Optional[Dict[str, Any]]:
    if not lora_id or lora_id in ("none", "zimage_none", "il_none"):
        return None
    if lora_id.startswith("custom::"):
        rel_win = lora_id[len("custom::"):]
        if not _file_installed(rel_win):
            return None
        strength = custom_strength if (custom_strength is not None and 0.0 < custom_strength <= 1.5) else 0.75
        return {"file": rel_win, "strength": float(strength), "trigger": ""}
    item = CURATED_MAP.get(lora_id)
    if not item or item["arch"] != arch or not item["file"] or not _file_installed(item["file"]):
        return None
    strength = custom_strength if (custom_strength is not None and 0.0 < custom_strength <= 1.5) else item["default_strength"]
    return {
        "file": item["file"],
        "strength": float(strength),
        "trigger": item.get("trigger", ""),
    }
