from __future__ import annotations
import json
import re
import urllib.parse
import urllib.request


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def has_chinese(text: str) -> bool:
    return bool(text and _CJK_RE.search(text))


def translate_zh_to_en(text: str, timeout: int = 8) -> tuple[str, bool]:
    """
    Translates Chinese text to English using free public endpoints.
    Returns (result_text, did_translate).
    Falls back gracefully to original text if offline or no Chinese detected.
    """
    src = (text or "").strip()
    if not src or not has_chinese(src):
        return src, False

    # 1. Google Translate GTX endpoint (fast & accurate)
    try:
        url = (
            "https://translate.googleapis.com/translate_a/single"
            "?client=gtx&sl=zh-CN&tl=en&dt=t&q=" + urllib.parse.quote(src)
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        translated = "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()
        if translated:
            return translated, True
    except Exception:
        pass

    # 2. Fallback: MyMemory free API
    try:
        url = (
            "https://api.mymemory.translated.net/get?langpair=zh-CN|en&q="
            + urllib.parse.quote(src)
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        translated = (data.get("responseData", {}).get("translatedText") or "").strip()
        if translated:
            return translated, True
    except Exception:
        pass

    return src, False
