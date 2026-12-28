from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_FILE = OUTPUT_DIR / "settings.json"

COMFY_HOST = os.getenv("COMFY_HOST", "127.0.0.1")
COMFY_PORT = int(os.getenv("COMFY_PORT", "8188"))
DEFAULT_LOCAL_COMFY_URL = f"http://{COMFY_HOST}:{COMFY_PORT}"

COMFY_ROOT = Path(os.getenv("COMFY_ROOT", r"E:\download\Projects\ComfyUI_windows_portable"))
COMFY_PYTHON = COMFY_ROOT / "python_embeded" / "python.exe"
COMFY_MAIN = COMFY_ROOT / "ComfyUI" / "main.py"
COMFY_INPUT_DIR = COMFY_ROOT / "ComfyUI" / "input"
COMFY_OUTPUT_DIR = COMFY_ROOT / "ComfyUI" / "output"

ESRGAN_EXE = Path(os.getenv("ESRGAN_EXE", r"E:\download\video-tools\realesrgan\realesrgan-ncnn-vulkan.exe"))
FACE_RESTORE_WORKER = BASE_DIR / "app" / "face_restore_worker.py"

TELA_EXE = Path(os.getenv("TELA_EXE", os.path.expandvars(r"%LOCALAPPDATA%\tela\bin\tela.exe")))
TELA_MODELS_DIR = Path(os.getenv("TELA_MODELS", r"E:\download\tela-models"))

STUDIO_HOST = os.getenv("STUDIO_HOST", "127.0.0.1")
STUDIO_PORT = int(os.getenv("STUDIO_PORT", "8000"))
