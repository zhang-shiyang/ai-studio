"""
Black-box ComfyUI workflow presets.
Supports:
- Single-stage high-precision image generation (with optional 4K RealESRGAN upscale)
- Two-stage automatic video generation (Text -> Masterpiece First Frame -> Wan 2.2 I2V)
  so pure text-to-video never drifts into cheap cartoons or low-res AI mush.
"""
from __future__ import annotations
import random
from typing import Any, Dict, List, Optional


from .loras import resolve_lora

ASPECT_SIZES: Dict[str, Dict[str, tuple[int, int]]] = {
    "image": {
        "16:9": (1280, 704),
        "9:16": (704, 1280),
        "1:1": (1024, 1024),
        "4:3": (1152, 896),
    },
    "video_hq": {
        "16:9": (960, 544),
        "9:16": (544, 960),
        "1:1": (768, 768),
    },
    "video_long": {
        "16:9": (832, 480),
        "9:16": (480, 832),
        "1:1": (640, 640),
    },
}

DURATION_FRAMES: Dict[int, int] = {
    3: 73,
    5: 121,
    10: 241,
}


PRESETS: List[Dict[str, Any]] = [
    {
        "id": "zimage_photo",
        "name": "写实真人底座（Z-Image）",
        "badge": "生图 · 写实底座",
        "cover": "/static/covers/guofeng_real_photo.jpg",
        "media_type": "image",
        "lora_arch": "zimage",
        "default_lora": "zimage_realism_pro",
        "eta": "约 20 秒（开 4K 约 30 秒）",
        "description": "阿里通义 Z-Image Turbo 纯净写实底座，不绑定单一题材。现代、古风、胶片、油画全靠下方「风格 LoRA 芯片」自由搭配。",
        "supports_ref_image": False,
        "supports_face_restore": True,
        "supports_upscale_4k": True,
        "aspects": ["16:9", "9:16", "4:3", "1:1"],
        "default_aspect": "9:16",
        "examples": [
            "雨后夕阳下的东京街头咖啡馆窗边，身穿米色风衣的年轻女孩温柔回眸微笑，自然真实皮肤肌理，浅景深电影光影",
            "清晨云雾缭绕的青石古桥上，青衣白纱古风女剑客手握古剑凝望远方，头戴白玉发冠，自然晨光勾勒发丝",
            "霓虹闪烁的赛博雨夜街头，穿着黑色机能风衣的酷飒少女撑着透明雨伞，湿润路面反射蓝紫霓虹光影",
        ],
    },
    {
        "id": "anime_25d",
        "name": "二次元动画底座（Illustrious）",
        "badge": "生图 · 动画底座",
        "cover": "/static/covers/anime_25d.jpg",
        "media_type": "image",
        "lora_arch": "illustrious",
        "default_lora": "il_none",
        "eta": "约 25 秒（开 4K 约 35 秒）",
        "description": "WAI-Illustrious v17 纯净动画底座。可在下方自由切换《鬼刀》WLOP、陈斌国风、GUWEIZ 电影光影、剧场版截图等顶级风格 LoRA。",
        "supports_ref_image": False,
        "supports_face_restore": True,
        "supports_upscale_4k": True,
        "aspects": ["16:9", "9:16", "4:3", "1:1"],
        "default_aspect": "16:9",
        "examples": [
            "银白长发蓝眸的绝美少女，身着半透明冰蓝蕾丝长礼服站在哥特圣殿露台，丁达尔光束穿过云层，纯白羽毛飘落",
            "酒红长发黄金瞳的英气少女，深蓝金边学院制服与暗红披风，黄昏天台晚风吹动长发，漫天晚霞",
            "黑发紫眸的古风仙子立于月夜碧玉仙亭，淡紫罗纱在夜风中轻扬，满月悬于云海仙山之间",
        ],
    },
    {
        "id": "real_cinema_video",
        "name": "写实真人电影视频",
        "badge": "视频 · 真人实拍",
        "cover": "/static/covers/real_cinema_video.jpg",
        "media_type": "video",
        "lora_arch": "zimage",
        "default_lora": "zimage_realism_pro",
        "two_stage_style": "photorealistic",
        "eta": "约 2.5～3 分钟（960×544 高清）",
        "description": "纯文字时底层自动用所选「写实风格 LoRA」先出电影首帧，再由 Wan 2.2 动态化；也支持直接拖入图片锁定首帧。",
        "supports_ref_image": True,
        "supports_upscale_4k": False,
        "aspects": ["16:9", "9:16", "1:1"],
        "default_aspect": "16:9",
        "durations": [3, 5, 10],
        "default_duration": 3,
        "examples": [
            "雨后阳光咖啡馆窗边，年轻女孩面带温柔微笑，咖啡杯升起袅袅热气，浅景深电影质感",
            "金色日落海边，穿着米色风衣的年轻女子迎着海风缓缓回头微笑，发丝轻扬，海浪反光，35mm 电影胶片感",
        ],
    },
    {
        "id": "anime_movie_video",
        "name": "二次元剧场版动画视频",
        "badge": "视频 · 精品动画",
        "cover": "/static/covers/anime_movie_video.jpg",
        "media_type": "video",
        "lora_arch": "illustrious",
        "default_lora": "il_none",
        "two_stage_style": "anime_movie",
        "eta": "约 2.5～3 分钟（960×544 高清）",
        "description": "纯文字时底层自动用所选「动画风格 LoRA」先出高精细动画首帧，再由 Wan 2.2 动态化；也支持直接拖入动漫图片。",
        "supports_ref_image": True,
        "supports_upscale_4k": False,
        "aspects": ["16:9", "9:16", "1:1"],
        "default_aspect": "16:9",
        "durations": [3, 5, 10],
        "default_duration": 3,
        "examples": [
            "雨后阳光咖啡馆窗边，年轻女孩面带温柔微笑，咖啡杯升起袅袅热气，窗外光斑闪烁",
            "古风仙侠山巅晨曦，青衣白纱仙女长发与广袖随风轻扬，远方云海缓缓流动，花瓣飘落",
        ],
    },
    {
        "id": "tela_h3_audio_video",
        "name": "MiniMax-H3 角色带配音视频",
        "badge": "视频 · 原生配音",
        "cover": "/static/covers/tela_h3_audio_video.jpg",
        "media_type": "video",
        "lora_arch": "",
        "default_lora": "",
        "engine": "tela",
        "eta": "约 4～5 分钟（5 秒 · 带声音）",
        "description": "直接调用本地 Tela C++ 引擎运行 MiniMax-H3：支持原生音画同步，拖入人物照片可精准锁定长相与穿搭（运行时会自动释放 ComfyUI 显存防爆卡）。",
        "supports_ref_image": True,
        "supports_face_restore": False,
        "supports_upscale_4k": False,
        "aspects": ["16:9", "9:16", "1:1"],
        "default_aspect": "9:16",
        "durations": [3, 5, 10],
        "default_duration": 5,
        "examples": [
            "古风青衣女侠立于云雾山巅，微风吹动长发与青色广袖，她神情坚定地缓缓举剑，远山云海翻涌，伴随悠扬风声与剑鸣",
            "阳光海滩上，一只金毛犬迎着海浪欢快奔跑，电影级暖光，伴随真实的海浪拍岸声",
        ],
    },
]

PRESET_MAP = {p["id"]: p for p in PRESETS}
PRESET_MAP["guofeng_real_photo"] = PRESET_MAP["zimage_photo"]
PRESET_MAP["ghostblade_cg"] = PRESET_MAP["zimage_photo"]


def _build_zimage_graph(
    prompt: str,
    w: int,
    h: int,
    seed: int,
    filename_prefix: str,
    lora_id: str = "",
    lora_strength: Optional[float] = None,
) -> tuple[Dict[str, Any], str]:
    lora = resolve_lora(lora_id, "zimage", lora_strength)
    trigger = f"{lora['trigger']}, " if (lora and lora.get("trigger")) else ""
    full_prompt = (
        f"{trigger}{prompt}. "
        "Masterpiece high-resolution photography, authentic natural lighting and shadows, "
        "ultra-sharp focus, rich textures, no watermark, no text, no signature."
    )
    wf: Dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3_4b_fp8_scaled.safetensors", "type": "lumina2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": full_prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": filename_prefix}},
    }
    model_ref = ["1", 0]
    if lora:
        wf["11"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": lora["file"], "strength_model": lora["strength"]},
        }
        model_ref = ["11", 0]
    wf["4"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model_ref, "shift": 3.0}}
    wf["8"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
            "latent_image": ["7", 0], "seed": seed, "steps": 9, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
        },
    }
    return wf, "10"


def _build_illustrious_graph(
    prompt: str,
    negative_prompt: str,
    w: int,
    h: int,
    seed: int,
    filename_prefix: str,
    lora_id: str = "",
    lora_strength: Optional[float] = None,
) -> tuple[Dict[str, Any], str]:
    lora = resolve_lora(lora_id, "illustrious", lora_strength)
    trigger = f"{lora['trigger']}, " if (lora and lora.get("trigger")) else ""
    full_prompt = (
        "masterpiece, best quality, amazing quality, very aesthetic, absurdres, "
        f"{trigger}{prompt}"
    )
    full_neg = (
        "worst quality, low quality, normal quality, lowres, children cartoon, flat color, sketchy, "
        "bad anatomy, bad hands, extra digits, fewer digits, blurry, watermark, text, signature, jpeg artifacts"
        + (f", {negative_prompt.strip()}" if negative_prompt.strip() else "")
    )
    wf: Dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "waiIllustriousSDXL_v170.safetensors"}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": filename_prefix}},
    }
    model_ref = ["1", 0]
    clip_ref = ["1", 1]
    if lora:
        wf["11"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0], "clip": ["1", 1],
                "lora_name": lora["file"],
                "strength_model": lora["strength"],
                "strength_clip": lora["strength"],
            },
        }
        model_ref = ["11", 0]
        clip_ref = ["11", 1]
    wf["2"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": clip_ref, "stop_at_clip_layer": -2}}
    wf["3"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": full_prompt}}
    wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": full_neg}}
    wf["6"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref, "positive": ["3", 0], "negative": ["4", 0],
            "latent_image": ["5", 0], "seed": seed, "steps": 26, "cfg": 5.5,
            "sampler_name": "euler_ancestral", "scheduler": "normal", "denoise": 1.0,
        },
    }
    return wf, "8"


def build_first_frame_workflow(
    style: str,
    prompt: str,
    aspect: str,
    seed: int,
    duration: int = 3,
    lora_id: str = "",
    lora_strength: Optional[float] = None,
) -> tuple[Dict[str, Any], str]:
    """
    Stage 1 of Two-Stage Video Pipeline:
    Generates an ultra-refined first frame at exact video resolution using the chosen base + Style LoRA.
    """
    size_bucket = "video_long" if duration >= 10 else "video_hq"
    w, h = ASPECT_SIZES[size_bucket].get(aspect, (960, 544))
    user_prompt = prompt.strip()

    if style == "photorealistic":
        return _build_zimage_graph(
            prompt=f"Live-action 35mm cinema still, shot on ARRI Alexa Mini LF, {user_prompt}",
            w=w, h=h, seed=seed, filename_prefix="studio/stage1_real",
            lora_id=lora_id, lora_strength=lora_strength,
        )
    return _build_illustrious_graph(
        prompt=user_prompt, negative_prompt="",
        w=w, h=h, seed=seed, filename_prefix="studio/stage1_anime",
        lora_id=lora_id, lora_strength=lora_strength,
    )


def build_workflow(
    preset_id: str,
    prompt: str,
    negative_prompt: str = "",
    aspect: str = "16:9",
    seed: Optional[int] = None,
    ref_image_name: Optional[str] = None,
    duration: int = 3,
    lora_id: str = "",
    lora_strength: Optional[float] = None,
) -> tuple[Dict[str, Any], str, int]:
    """
    Returns (comfy_workflow_dict, output_node_id, actual_seed).
    """
    if preset_id not in PRESET_MAP:
        raise ValueError(f"Unknown preset: {preset_id}")

    actual_seed = seed if (seed is not None and seed >= 0) else random.randint(1, 2**31 - 1)
    user_prompt = prompt.strip()

    if preset_id in ("zimage_photo", "guofeng_real_photo", "ghostblade_cg"):
        w, h = ASPECT_SIZES["image"].get(aspect, (704, 1280))
        wf, out_node = _build_zimage_graph(
            prompt=user_prompt, w=w, h=h, seed=actual_seed,
            filename_prefix="studio/zimage_photo",
            lora_id=lora_id, lora_strength=lora_strength,
        )
        return wf, out_node, actual_seed

    if preset_id == "anime_25d":
        w, h = ASPECT_SIZES["image"].get(aspect, (1280, 704))
        wf, out_node = _build_illustrious_graph(
            prompt=user_prompt, negative_prompt=negative_prompt,
            w=w, h=h, seed=actual_seed, filename_prefix="studio/anime_25d",
            lora_id=lora_id, lora_strength=lora_strength,
        )
        return wf, out_node, actual_seed

    if preset_id in ("real_cinema_video", "anime_movie_video"):
        size_bucket = "video_long" if duration >= 10 else "video_hq"
        w, h = ASPECT_SIZES[size_bucket].get(aspect, (960, 544))
        frames = DURATION_FRAMES.get(duration, 73)
        is_real = preset_id == "real_cinema_video"

        if is_real:
            full_prompt = (
                "Cinematic live-action 35mm movie footage, photorealistic real human, subtle natural motion, "
                "gentle breathing, natural eye blinks, realistic skin texture, soft cinematic lighting, steady camera. "
                f"{user_prompt}. Ultra-detailed, crisp focus, natural 24fps film motion."
            )
            full_neg = (
                "anime, cartoon, 2d, illustration, drawing, painting, cel shading, children cartoon, "
                "cgi, 3d render, plastic skin, wax face, blurry, low quality, distorted face, deformed eyes, "
                "extra limbs, flickering, morphing, watermark, text"
                + (f", {negative_prompt.strip()}" if negative_prompt.strip() else "")
            )
            file_prefix = "studio/real_cinema_video"
        else:
            full_prompt = (
                "High-budget theatrical anime movie animation, crisp clean anime linework, smooth fluid 24fps anime motion, "
                "gentle breathing, natural blinking, wind softly blowing hair and clothes, luminous volumetric lighting, steady camera. "
                f"{user_prompt}. Ultra-detailed anime art, Makoto Shinkai lighting."
            )
            full_neg = (
                "children cartoon, western cartoon, flat color, sketchy, messy lines, 3d realistic, photo, "
                "blurry, low quality, distorted face, deformed eyes, extra limbs, flickering, morphing, watermark, text"
                + (f", {negative_prompt.strip()}" if negative_prompt.strip() else "")
            )
            file_prefix = "studio/anime_movie_video"

        latent_inputs: Dict[str, Any] = {"vae": ["3", 0], "width": w, "height": h, "length": frames, "batch_size": 1}
        wf: Dict[str, Any] = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp8.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
            "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
            # Tighter EasyCache (0.10) + 24 steps for crisp details without AI mush
            "12": {"class_type": "EasyCache", "inputs": {"model": ["4", 0], "reuse_threshold": 0.10, "start_percent": 0.20, "end_percent": 0.90, "verbose": False}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": full_prompt}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": full_neg}},
            "7": {"class_type": "Wan22ImageToVideoLatent", "inputs": latent_inputs},
            "8": {"class_type": "KSampler", "inputs": {"model": ["12", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": actual_seed, "steps": 24, "cfg": 5.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0}},
            "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
            "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": 24.0}},
            "11": {"class_type": "SaveVideo", "inputs": {"video": ["10", 0], "filename_prefix": file_prefix, "format": "auto", "codec": "auto"}},
        }
        if ref_image_name:
            wf["13"] = {"class_type": "LoadImage", "inputs": {"image": ref_image_name}}
            latent_inputs["start_image"] = ["13", 0]
        return wf, "11", actual_seed

    raise ValueError(f"Unsupported preset: {preset_id}")
