"""
Standalone F5-TTS v1 Base Zero-Shot Voice Cloning Worker.
Executed with ComfyUI's CUDA-enabled embedded Python so ai-studio's web venv stays lightweight.
Supports both batch JSON mode (loads model ONCE for all shots in a drama!) and single-line mode.
"""
from __future__ import annotations
import argparse
import importlib.machinery
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

# Lightweight stubs for training-only dependencies not needed for inference
for _mod in ("wandb", "gradio", "datasets"):
    if _mod not in sys.modules:
        _m = types.ModuleType(_mod)
        _m.__spec__ = importlib.machinery.ModuleSpec(_mod, None)
        _m.Dataset = object
        _m.load_from_disk = lambda *a, **k: None
        _m.load_dataset = lambda *a, **k: None
        sys.modules[_mod] = _m

TTS_ROOT = Path(r"E:\download\tts-models\f5-tts")
VOCOS_DIR = Path(r"E:\download\tts-models\vocos-mel-24khz")
CKPT_FILE = TTS_ROOT / "model_1250000.safetensors"
VOCAB_FILE = TTS_ROOT / "vocab.txt"


def _normalize_ref_audio(src: Path, work_dir: Path) -> Path:
    """Convert any mp3/m4a/wav/ogg reference audio to clean 24kHz mono WAV (max 14s)."""
    dst = work_dir / "ref_norm_24k.wav"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src),
        "-t", "14",
        "-ac", "1", "-ar", "24000",
        "-af", "loudnorm=I=-18:TP=-1.5:LRA=11",
        str(dst),
    ]
    subprocess.run(cmd, check=True, timeout=30)
    return dst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-audio", required=True)
    parser.add_argument("--ref-text", default="")
    parser.add_argument("--gen-text", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--batch-json", default="", help="JSON list of {text, out} to synthesize in one model load")
    parser.add_argument("--speed", type=float, default=0.95)
    args = parser.parse_args()

    if not CKPT_FILE.exists():
        raise FileNotFoundError(f"F5-TTS weights not found: {CKPT_FILE}")

    # Patch torchaudio.load to use soundfile (avoids torchcodec requirement in torchaudio >= 2.10)
    import soundfile as sf
    import torch
    import torchaudio

    def _sf_load(uri, *a, **kw):
        data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sr)

    torchaudio.load = _sf_load

    from f5_tts.api import F5TTS

    vocos_local = str(VOCOS_DIR) if (VOCOS_DIR / "pytorch_model.bin").exists() else None
    tts = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=str(CKPT_FILE),
        vocab_file=str(VOCAB_FILE) if VOCAB_FILE.exists() else "",
        vocoder_local_path=vocos_local,
        device="cuda",
    )

    if args.batch_json:
        jobs = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
    else:
        if not args.gen_text or not args.out:
            raise ValueError("Provide --batch-json or both --gen-text and --out")
        jobs = [{"text": args.gen_text, "out": args.out}]

    with tempfile.TemporaryDirectory(prefix="f5tts_") as td:
        ref_norm = _normalize_ref_audio(Path(args.ref_audio).resolve(), Path(td))
        ref_text = (args.ref_text or "").strip()

        for idx, job in enumerate(jobs):
            txt = (job.get("text") or "").strip()
            out_path = str(Path(job["out"]).resolve())
            if not txt:
                continue
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            tts.infer(
                ref_file=str(ref_norm),
                ref_text=ref_text,
                gen_text=txt,
                file_wave=out_path,
                speed=args.speed,
                remove_silence=False,
            )
            print(f"F5_TTS_OK {idx + 1}/{len(jobs)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
