"""
Standalone GFPGANv1.4 face restoration worker invoked via ComfyUI's embedded Python.
Reuses the user's pre-installed GFPGANv1.4.pth and RetinaFace/ParseNet models with zero extra downloads.
Usage:
    python.exe face_restore_worker.py <input.png> <output.png> [visibility=0.85]
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

COMFY_ROOT = Path(os.getenv("COMFY_ROOT", r"E:\download\Projects\ComfyUI_windows_portable"))
COMFY_DIR = COMFY_ROOT / "ComfyUI"
REACTOR_DIR = COMFY_DIR / "custom_nodes" / "ComfyUI-ReActor"

for p in (str(COMFY_DIR), str(REACTOR_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import numpy as np
import torch
from torchvision.transforms.functional import normalize

import comfy.utils
from r_chainner import model_loading
from r_facelib.utils.face_restoration_helper import FaceRestoreHelper
from reactor_utils import img2tensor, tensor2img


def restore_faces(src_path: str, dst_path: str, visibility: float = 0.85) -> None:
    model_path = COMFY_DIR / "models" / "facerestore_models" / "GFPGANv1.4.pth"
    det_dir = COMFY_DIR / "models" / "facedetection"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing GFPGAN model: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_bgr = cv2.imdecode(np.fromfile(src_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Failed to read image: {src_path}")

    face_helper = FaceRestoreHelper(
        upscale_factor=1,
        face_size=512,
        crop_ratio=(1, 1),
        det_model="retinaface_resnet50",
        save_ext="png",
        use_parse=True,
        device=device,
    )
    face_helper.read_image(img_bgr)
    num_faces = face_helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
    if num_faces == 0:
        # No face detected; copy original untouched
        ok, buf = cv2.imencode(".png", img_bgr)
        if ok:
            buf.tofile(dst_path)
        print("NO_FACE_DETECTED", flush=True)
        return

    face_helper.align_warp_face()

    sd = comfy.utils.load_torch_file(str(model_path), safe_load=True)
    net = model_loading.load_state_dict(sd).eval().to(device)

    with torch.no_grad():
        for cropped_face in face_helper.cropped_faces:
            cropped_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
            normalize(cropped_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            cropped_t = cropped_t.unsqueeze(0).to(device)
            out = net(cropped_t)[0]
            restored = tensor2img(out, rgb2bgr=True, min_max=(-1, 1))
            restored = restored.astype("uint8")
            face_helper.add_restored_face(restored)

    face_helper.get_inverse_affine(None)
    restored_img = face_helper.paste_faces_to_input_image()

    # Blend with original for natural skin texture (avoid overly plastic look)
    vis = max(0.0, min(1.0, visibility))
    if vis < 1.0:
        restored_img = cv2.addWeighted(restored_img, vis, img_bgr, 1.0 - vis, 0)

    ok, buf = cv2.imencode(".png", restored_img)
    if not ok:
        raise RuntimeError("Failed to encode restored PNG")
    buf.tofile(dst_path)
    print(f"RESTORED_FACES={num_faces}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: face_restore_worker.py <src> <dst> [visibility]")
    vis_arg = float(sys.argv[3]) if len(sys.argv) >= 4 else 0.85
    restore_faces(sys.argv[1], sys.argv[2], vis_arg)
