"""
Zero-config bridge to the user's local Prompt Optimizer desktop app.
Reads enabled LLM provider configurations (read-only) from:
  %APPDATA%\\@prompt-optimizer\\desktop\\prompt-optimizer-data.sqlite
and powers:
  1. Single-shot prompt optimization (tailored to the selected preset style)
  2. One-sentence AI Storyboard generation (auto-splitting a story idea into coherent shots + narration)
"""
from __future__ import annotations
import concurrent.futures
import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


def _default_po_db_path() -> Path:
    appdata = os.environ.get("APPDATA", "")
    return Path(appdata) / "@prompt-optimizer" / "desktop" / "prompt-optimizer-data.sqlite"


def _load_raw_models() -> List[Dict[str, Any]]:
    db = _default_po_db_path()
    if not db.exists():
        return []
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = conn.execute("SELECT value FROM storage_kv WHERE key=?", ("models",)).fetchone()
        if not row:
            return []
        data = json.loads(row[0])
        if not isinstance(data, dict):
            return []
        results: List[Dict[str, Any]] = []
        for key, item in data.items():
            if not isinstance(item, dict) or not item.get("enabled"):
                continue
            conn_cfg = item.get("connectionConfig") or {}
            prov_meta = item.get("providerMeta") or {}
            model_meta = item.get("modelMeta") or {}
            provider_id = str(item.get("providerId") or prov_meta.get("id") or "").lower()
            model_id = str(item.get("modelId") or model_meta.get("id") or "")
            base_url = str(conn_cfg.get("baseURL") or "").rstrip("/")
            api_key = str(conn_cfg.get("apiKey") or "")
            if not model_id or not base_url:
                continue
            results.append({
                "key": key,
                "name": str(item.get("name") or key),
                "provider": provider_id,
                "model_id": model_id,
                "base_url": base_url,
                "api_key": api_key,
            })
        # Prefer Gemini or models that have an API key first, then local gateways
        results.sort(key=lambda m: (0 if m["api_key"] else 1, 0 if "gemini" in m["provider"] else 1))
        return results
    finally:
        conn.close()


def list_public_models() -> List[Dict[str, Any]]:
    """Return enabled Prompt Optimizer models WITHOUT exposing api_key."""
    return [
        {
            "key": m["key"],
            "name": m["name"],
            "provider": m["provider"],
            "model_id": m["model_id"],
            "base_url": m["base_url"],
        }
        for m in _load_raw_models()
    ]


def _call_gemini_rest(model: Dict[str, Any], system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    base = model["base_url"].rstrip("/")
    model_id = model["model_id"]
    api_key = model["api_key"]
    url = f"{base}/v1beta/models/{model_id}:generateContent?key={api_key}"
    gen_cfg: Dict[str, Any] = {"temperature": 0.7, "maxOutputTokens": 8192}
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    candidates = res.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini 未返回有效内容")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise RuntimeError("Gemini 返回内容为空")
    return text


def _call_openai_compat(model: Dict[str, Any], system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    base = model["base_url"].rstrip("/")
    url = f"{base}/chat/completions" if not base.endswith("/chat/completions") else base
    headers = {"Content-Type": "application/json"}
    if model["api_key"]:
        headers["Authorization"] = f"Bearer {model['api_key']}"
    body: Dict[str, Any] = {
        "model": model["model_id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.7,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    choices = res.get("choices") or []
    if not choices:
        raise RuntimeError("模型未返回有效内容")
    return str((choices[0].get("message") or {}).get("content") or "").strip()


def call_po_llm(
    system_prompt: str,
    user_prompt: str,
    model_key: str = "",
    json_mode: bool = False,
) -> tuple[str, str]:
    """Call the selected (or auto-fallback) Prompt Optimizer LLM. Returns (text, model_display_name)."""
    models = _load_raw_models()
    if not models:
        raise RuntimeError("未在本地 Prompt Optimizer 中检测到已启用的文本模型，请先在 Prompt Optimizer 中启用至少一个模型")

    ordered = models
    if model_key:
        picked = [m for m in models if m["key"] == model_key]
        rest = [m for m in models if m["key"] != model_key]
        ordered = picked + rest

    last_err: Optional[Exception] = None
    for m in ordered:
        try:
            if "gemini" in m["provider"] or "generativelanguage.googleapis.com" in m["base_url"]:
                out = _call_gemini_rest(m, system_prompt, user_prompt, json_mode=json_mode)
            else:
                out = _call_openai_compat(m, system_prompt, user_prompt, json_mode=json_mode)
            return out, f"{m['name']} ({m['model_id']})"
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"调用 Prompt Optimizer 模型失败: {last_err}")


def optimize_visual_prompt(raw_prompt: str, preset_name: str, media_type: str, model_key: str = "") -> Dict[str, str]:
    sys_prompt = (
        "你是顶级电影摄影师兼 AI 绘画/视频提示词大师（集成自 Prompt Optimizer）。\n"
        "用户会给你一句简短的中文画面想法，请将其扩写润色为一段极具画面感、细节丰富、可直接用于 AI 生成的高质量中文提示词。\n"
        "要求：\n"
        "1. 保留用户的核心主体和剧情意图，补充人物神态、服饰材质、光影氛围、景别构图与镜头运动（如果是视频）。\n"
        "2. 严格契合用户当前所选套餐的画风。\n"
        "3. 直接输出润色后的中文提示词纯文本，不要输出解释、前缀、引号或 Markdown 列表，字数控制在 60～140 字。"
    )
    user_msg = f"当前创作套餐：{preset_name}（类型：{'视频' if media_type == 'video' else '图片'}）\n用户原始想法：{raw_prompt}"
    text, used_model = call_po_llm(sys_prompt, user_msg, model_key=model_key, json_mode=False)
    cleaned = text.strip().strip('"').strip("“”")
    return {"optimized_prompt": cleaned, "model": used_model}


def _extract_json_block(text: str) -> Dict[str, Any]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            s = s[start : end + 1]
    return json.loads(s)


def generate_drama_storyboard(
    story_idea: str,
    shot_count: int = 5,
    duration_per_shot: int = 3,
    engine_id: str = "tela_h3_audio_video",
    has_ref_image: bool = True,
    model_key: str = "",
) -> Dict[str, Any]:
    shot_count = max(2, min(40, int(shot_count)))
    duration_per_shot = duration_per_shot if duration_per_shot in (3, 5, 10) else 3
    max_chars = 15 if duration_per_shot <= 3 else (26 if duration_per_shot <= 5 else 45)
    ref_hint = (
        "全剧已锁定主角定妆照，因此每个镜头的 prompt 中请自然保留主角的统一外貌与服装描述（若使用英文请包含 'the character from <Picture 1>'，若用中文请写明「与定妆照一致的主角」）。"
        if has_ref_image
        else "请为全剧设定统一的主角外貌与服装特征，并在每个镜头中保持一致。"
    )
    style_hint = {
        "tela_h3_audio_video": "电影级实拍质感（MiniMax-H3 原生音画同步），重点描述动作、表情、环境氛围与声音线索",
        "real_cinema_video": "电影级真人实拍质感（Wan 2.2），强调自然电影布光、浅景深与流畅运镜",
        "anime_movie_video": "剧场版精细动画质感（新海诚/鬼灭级光影），强调唯美色彩、动态发丝与电影构图",
    }.get(engine_id, "电影级高精细画面质感")

    # Fast single-pass mode for short dramas (<= 10 shots)
    if shot_count <= 10:
        sys_prompt = (
            "你是专业微短剧导演与分镜编剧。\n"
            "请根据用户的故事想法，拆分为一套有完整「起—承—转—高潮—尾声」剧情闭环的连贯分镜脚本。\n"
            f"画风要求：{style_hint}。\n"
            f"角色一致性要求：{ref_hint}\n"
            "严格返回合法 JSON 对象，不要包含任何额外说明文字，结构如下：\n"
            "{\n"
            '  "title": "短剧剧名（4～12个中文字符）",\n'
            '  "shots": [\n'
            "    {\n"
            '      "act": "所属阶段（如：第一幕·起）",\n'
            '      "prompt": "该镜头的详细画面描述（中文，包含景别、人物动作神态、场景光影与运镜，60～110字）",\n'
            f'      "narration": "该镜头的中文旁白或台词（富有戏剧张力，严格不超过 {max_chars} 个汉字，以便在 {duration_per_shot} 秒内念完）",\n'
            f'      "duration": {duration_per_shot}\n'
            "    }\n"
            "  ]\n"
            "}\n"
            f"shots 数组长度必须严格等于 {shot_count}。"
        )
        user_msg = f"故事梗概：{story_idea}\n请拆分为 {shot_count} 个连贯分镜，每镜 {duration_per_shot} 秒。"
        raw_text, used_model = call_po_llm(sys_prompt, user_msg, model_key=model_key, json_mode=True)
        parsed = _extract_json_block(raw_text)

        shots_out: List[Dict[str, Any]] = []
        for idx, item in enumerate(parsed.get("shots") or []):
            if not isinstance(item, dict):
                continue
            shots_out.append({
                "id": f"auto_{idx + 1}",
                "act": str(item.get("act") or "").strip(),
                "prompt": str(item.get("prompt") or "").strip(),
                "narration": str(item.get("narration") or "").strip(),
                "duration": int(item.get("duration") or duration_per_shot),
            })
        if not shots_out:
            raise RuntimeError("模型未能生成有效的分镜数组，请重试")

        return {
            "title": str(parsed.get("title") or "AI 自动分镜短剧").strip(),
            "shots": shots_out,
            "acts_count": 1,
            "model": used_model,
        }

    # Multi-Act Long Drama Mode (> 10 shots, e.g., 12 / 24 / 36 shots = 1~3 minutes)
    act_num = 3 if shot_count <= 18 else 4
    base_per_act = shot_count // act_num
    rem = shot_count % act_num
    act_counts = [base_per_act + (1 if i < rem else 0) for i in range(act_num)]

    outline_sys = (
        "你是资深电影与短剧总编剧。请把用户的故事梗概扩写为完整的分幕剧情大纲（起—承—转—合），\n"
        "保证节奏紧凑、人物动机清晰、前后呼应、没有水词。\n"
        "严格返回合法 JSON 对象，结构如下：\n"
        "{\n"
        '  "title": "剧名（4～12个中文字符）",\n'
        '  "protagonist_anchor": "全剧统一的主角外貌与服装核心设定（30～50字）",\n'
        '  "acts": [\n'
        "    {\n"
        '      "act_title": "第一幕 · 幕名（4～10字）",\n'
        '      "summary": "本幕详细剧情与视觉场景推进（60～120字）"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        f"acts 数组长度必须严格等于 {act_num}。"
    )
    outline_user = (
        f"故事梗概：{story_idea}\n"
        f"目标总镜头数：{shot_count} 镜（约 {shot_count * duration_per_shot} 秒），请规划为 {act_num} 幕。"
    )
    outline_raw, used_model = call_po_llm(outline_sys, outline_user, model_key=model_key, json_mode=True)
    outline = _extract_json_block(outline_raw)
    drama_title = str(outline.get("title") or "AI 长剧情短剧").strip()
    protagonist_anchor = str(outline.get("protagonist_anchor") or "").strip()
    acts = outline.get("acts") or []
    if not isinstance(acts, list) or len(acts) == 0:
        raise RuntimeError("生成长剧情分幕大纲失败，请重试")

    # Normalize acts list length to match act_counts
    while len(acts) < act_num:
        acts.append({"act_title": f"第{len(acts) + 1}幕", "summary": story_idea})
    acts = acts[:act_num]

    # Build full outline summary so each act can be expanded in parallel while staying tightly coherent
    full_outline_text = "\n".join(
        f"- 第{i + 1}幕《{str(a.get('act_title') or f'第{i + 1}幕').strip()}》：{str(a.get('summary') or '').strip()}"
        for i, a in enumerate(acts)
    )

    def _expand_act(args: tuple[int, Dict[str, Any], int]) -> tuple[int, List[Dict[str, Any]], str]:
        act_idx, act_obj, n_shots = args
        act_title = str(act_obj.get("act_title") or f"第{act_idx + 1}幕").strip()
        act_summary = str(act_obj.get("summary") or "").strip()
        act_sys = (
            "你是专业电影分镜导演。现在正在为一部多幕长剧情短剧拆分其中一幕的分镜。\n"
            f"画风要求：{style_hint}。\n"
            f"角色一致性要求：{ref_hint} 主角核心设定：{protagonist_anchor}\n"
            "镜头景别要交替变化（远景/中景/近景/特写/动作跟拍），避免相邻镜头重复呆板，并自然衔接前后幕。\n"
            "严格返回合法 JSON 对象：\n"
            "{\n"
            '  "shots": [\n'
            "    {\n"
            '      "prompt": "该镜头的详细画面描述（中文，60～110字，包含景别、人物动作神态、场景光影与运镜）",\n'
            f'      "narration": "该镜头的中文旁白或台词（严格不超过 {max_chars} 个汉字，可在 {duration_per_shot} 秒内念完）",\n'
            f'      "duration": {duration_per_shot}\n'
            "    }\n"
            "  ]\n"
            "}\n"
            f"shots 数组长度必须严格等于 {n_shots}。"
        )
        act_user = (
            f"全剧剧名：《{drama_title}》\n"
            f"全剧分幕总览：\n{full_outline_text}\n\n"
            f"当前请只拆分第 {act_idx + 1}/{act_num} 幕【{act_title}】：{act_summary}\n"
            f"严格输出 {n_shots} 个连贯分镜，每镜 {duration_per_shot} 秒。"
        )
        act_raw, m_name = call_po_llm(act_sys, act_user, model_key=model_key, json_mode=True)
        act_parsed = _extract_json_block(act_raw)
        items: List[Dict[str, Any]] = []
        for s in (act_parsed.get("shots") or []):
            if not isinstance(s, dict):
                continue
            items.append({
                "act": act_title,
                "prompt": str(s.get("prompt") or "").strip(),
                "narration": str(s.get("narration") or "").strip(),
                "duration": int(s.get("duration") or duration_per_shot),
            })
        return act_idx, items, m_name

    tasks = [(i, acts[i], act_counts[i]) for i in range(act_num)]
    act_results: List[tuple[int, List[Dict[str, Any]], str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=act_num) as ex:
        for res_tuple in ex.map(_expand_act, tasks):
            act_results.append(res_tuple)
    act_results.sort(key=lambda x: x[0])

    all_shots: List[Dict[str, Any]] = []
    for _, items, m_name in act_results:
        used_model = m_name
        for s in items:
            s["id"] = f"auto_{len(all_shots) + 1}"
            all_shots.append(s)

    if not all_shots:
        raise RuntimeError("长剧情分幕拆镜未生成有效分镜，请重试")

    return {
        "title": drama_title,
        "shots": all_shots,
        "acts_count": act_num,
        "model": used_model,
    }
