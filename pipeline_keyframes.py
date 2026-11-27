"""Stage 3: Anchor Generation (EasyColab Cloud Image / SDXL fallback)
+ Matched-Angle Keyframes via Cloud/Local MiniMax H3 Ref2VA or FL2VA Still Mode."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from PIL import Image

try:
    import cv2
    import numpy as np
except Exception:
    cv2 = None
    np = None

_YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def detect_faces_xywh(im: Image.Image, score_thresh: float = 0.62) -> list[tuple[int, int, int, int]]:
    """Detect faces as [(x, y, w, h), ...] using OpenCV YuNet (OpenCV 4.8+/5.0+) with Haar fallback."""
    if cv2 is None or np is None:
        return []
    rgb = np.array(im.convert("RGB"))
    orig_h, orig_w = rgb.shape[:2]
    scale = 1.0
    if max(orig_h, orig_w) > 1280:
        scale = 1280.0 / max(orig_h, orig_w)
        rgb = cv2.resize(rgb, (int(round(orig_w * scale)), int(round(orig_h * scale))))
    h, w = rgb.shape[:2]

    # 1. YuNet neural face detector (works on night, angled, and OpenCV 5.0)
    if hasattr(cv2, "FaceDetectorYN"):
        try:
            local_onnx = STUDIO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
            ascii_onnx = Path(tempfile.gettempdir()) / "h3_studio_yunet_2023mar.onnx"
            if not local_onnx.is_file():
                local_onnx.parent.mkdir(parents=True, exist_ok=True)
                req = urllib.request.Request(_YUNET_URL, headers={"User-Agent": "H3DramaStudio/2.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    local_onnx.write_bytes(resp.read())
            if local_onnx.is_file() and (not ascii_onnx.is_file() or ascii_onnx.stat().st_size != local_onnx.stat().st_size):
                shutil.copy2(local_onnx, ascii_onnx)
            if ascii_onnx.is_file():
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                det = cv2.FaceDetectorYN.create(str(ascii_onnx), "", (w, h), score_thresh, 0.3, 15)
                _, faces = det.detect(bgr)
                if faces is not None and len(faces) > 0:
                    inv = 1.0 / scale
                    return [
                        (int(round(f[0] * inv)), int(round(f[1] * inv)), int(round(f[2] * inv)), int(round(f[3] * inv)))
                        for f in faces
                        if float(f[-1]) >= score_thresh and f[2] >= 24 and f[3] >= 24
                    ]
        except Exception:
            pass

    # 2. Classic OpenCV 4.x Haar Cascade fallback
    if hasattr(cv2, "CascadeClassifier"):
        try:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            for xml_name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
                xml_path = str(Path(cv2.data.haarcascades) / xml_name)
                if not Path(xml_path).is_file():
                    continue
                det = cv2.CascadeClassifier(xml_path)
                found = det.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(40, 40))
                if len(found):
                    inv = 1.0 / scale
                    return [(int(round(x * inv)), int(round(y * inv)), int(round(fw * inv)), int(round(fh * inv))) for x, y, fw, fh in found]
        except Exception:
            pass
    return []

STUDIO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDIO_ROOT))
import cloud_comfy as cc

CFG = cc.load_cfg()
FFMPEG = CFG.get("ffmpeg") or shutil.which("ffmpeg") or "ffmpeg"


def center_crop_resize(src: Path, dst: Path, w: int, h: int):
    im = Image.open(src).convert("RGB")
    sw, sh = im.size
    tar = w / h
    if sw / sh > tar:
        nw = int(round(sh * tar))
        x0 = (sw - nw) // 2
        im = im.crop((x0, 0, x0 + nw, sh))
    else:
        nh = int(round(sw / tar))
        y0 = (sh - nh) // 2
        im = im.crop((0, y0, sw, y0 + nh))
    im.resize((w, h), Image.Resampling.LANCZOS).save(dst)


def ensure_main_anchor(project_dir: Path, meta: dict):
    anchors_dir = project_dir / "anchors"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    main_anchor = anchors_dir / "main.png"
    if main_anchor.is_file():
        print(f"[Anchor] Using existing anchor: {main_anchor}", flush=True)
        return

    prompt = (
        f"Unretouched 35mm documentary cinema portrait still, {meta.get('character_look', '')} in {meta.get('scene_look', '')}, "
        f"{meta.get('style', '')}, natural human skin pores and imperfections, motivated practical lighting, "
        "realistic fabric weight, natural depth of field, zero CGI plastic sheen, zero beauty filter, strictly zero text, zero watermark"
    )
    if CFG.get("compute_mode") == "easycolab_cloud":
        print("[Anchor] Trying EasyColab cloud image gateway for photorealistic anchor...", flush=True)
        if cc.generate_cloud_image_via_easycolab(CFG, prompt, 1344, 768, main_anchor):
            return

    print("[Anchor] No anchors/main.png found; generating 16:9 photorealistic anchor via ComfyUI...", flush=True)
    ckpt = cc.resolve_model_name("checkpoint", [CFG.get("sdxl_checkpoint", "sd_xl_turbo_1.0_fp16.safetensors")], CFG.get("sdxl_checkpoint", "sd_xl_turbo_1.0_fp16.safetensors"), cfg=CFG)
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "text, watermark, subtitle, anime, cartoon, cgi, 3d render, plastic skin, blurry, deformed", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 576, "batch_size": 1}},
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 88001, "steps": 6, "cfg": 1.8, "sampler_name": "euler_ancestral",
                "scheduler": "normal", "denoise": 1.0,
                "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            },
        },
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": f"studio_anchor/{project_dir.name}"}},
    }
    pid = cc.enqueue(g, cfg=CFG)
    res = cc.wait_job(pid, timeout=300, cfg=CFG)
    imgs = cc.download_artifacts(res, ".png", cache_dir=project_dir / "keyframes" / "_dl", cfg=CFG)
    if not imgs:
        raise RuntimeError("Anchor generation returned no PNG")
    shutil.copy2(imgs[0], main_anchor)
    print(f"[Anchor] Generated -> {main_anchor}", flush=True)


def _build_face_id_crop(src: Path, cache_dir: Path) -> Path:
    """Create a tight face+hair-only anchor crop from a full/half-body reference photo.

    Prevents MiniMax-H3-Image's VAE conditioning from leaking the reference photo's
    original clothing onto <Subject 1> when a new target wardrobe is requested.
    """
    if not src.is_file():
        return src
    digest = _file_sha256(src)[:10]
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"_face_id_{src.stem}_{digest}.png"
    if out.is_file():
        return out

    im = Image.open(src).convert("RGB")
    img_w, img_h = im.size
    crop_box = None

    faces = detect_faces_xywh(im, score_thresh=0.60)
    if faces:
        # Pick largest detected face
        x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        if (fh / max(1, img_h)) >= 0.44:
            # Already a tight close-up headshot; no crop needed
            return src
        # Tight head + hair + upper neck ONLY (cuts cleanly above clothing!)
        top = max(0, int(y - fh * 0.52))
        bottom = min(img_h, int(y + fh * 1.16))
        cx = x + fw / 2.0
        half_w = max(fw * 0.90, (bottom - top) * 0.44)
        left = max(0, int(cx - half_w))
        right = min(img_w, int(cx + half_w))
        if (right - left) >= 80 and (bottom - top) >= 80:
            crop_box = (left, top, right, bottom)

    if crop_box is None and img_h >= img_w * 1.12:
        # Fallback for full/half-body vertical portrait when face is side-profile
        ch = int(img_h * 0.42)
        cw = min(img_w, int(ch * 1.1))
        x0 = max(0, (img_w - cw) // 2)
        crop_box = (x0, 0, x0 + cw, ch)

    if crop_box is None:
        return src

    cropped = im.crop(crop_box)
    if min(cropped.size) < 512:
        scale = 512.0 / max(1, min(cropped.size))
        cropped = cropped.resize(
            (int(round(cropped.size[0] * scale)), int(round(cropped.size[1] * scale))),
            Image.Resampling.LANCZOS,
        )
    cropped.save(out)
    print(f"[Anchor] Face-ID crop created ({img_w}x{img_h} -> {cropped.size[0]}x{cropped.size[1]}, stripped old outfit): {out.name}", flush=True)
    return out


def _compute_h3_image_size(w: int, h: int) -> tuple[int, int]:
    """Compute crisp ~4MP area (multiple of 32, MiniMax-H3-Image official 4MP-20MP sweet spot)."""
    ratio = (w / h) if (w and h) else (16.0 / 9.0)
    if ratio >= 1.55:
        return (2688, 1504)
    if ratio <= 0.65:
        return (1504, 2688)
    target_area = 2688 * 1504
    img_w = max(512, int(round(((target_area * ratio) ** 0.5) / 32.0)) * 32)
    img_h = max(512, int(round(((target_area / ratio) ** 0.5) / 32.0)) * 32)
    return (img_w, img_h)


def _strip_leading_identity_boilerplate(text: str) -> str:
    """Remove redundant identity-preservation preamble so wardrobe & scene come first without duplication."""
    s = (text or "").strip()
    s = re.sub(r"^Subject\s+Outfit\s+Lock\s*:\s*", "", s, flags=re.I).strip()
    s = re.sub(
        r"^<Subject\s*1>\s+is\s+the\s+person\s+in\s+<Picture\s*1>\.\s*",
        "",
        s,
        flags=re.I,
    ).strip()
    s = re.sub(
        r"^(?:<Subject\s*1>'s|His|Her|Their)\s+(?:exact\s+)?facial\s+identity[^.]*\.\s*",
        "",
        s,
        flags=re.I,
    ).strip()
    return s


def build_h3_image_graph(
    proj_name: str,
    sid: str,
    uploaded_refs: list[str],
    w: int,
    h: int,
    seed: int,
    prompt: str,
    style: str,
    wardrobe_lock: str = "",
):
    """Official Comfy-Org MiniMax-H3-Image 6-step native CFG=1.0 multi-reference 4MP PNG workflow."""
    img_w, img_h = _compute_h3_image_size(w, h)
    p_clean = (prompt or "").strip()
    for neg_pat in (
        "Strictly zero written text, zero subtitles, zero watermarks.",
        "Zero written text, zero subtitles, zero watermarks.",
    ):
        p_clean = p_clean.replace(neg_pat, "").strip()

    style_clean = (style or "").strip()
    style_en = style_clean if (style_clean and all(ord(c) < 128 for c in style_clean)) else ""
    style_tail = f" Photographic look: {style_en}." if style_en else ""

    wardrobe_clean = (wardrobe_lock or "").strip().rstrip(".")
    # Only inject English wardrobe lock directly (MiniMax-H3-Image prompt works best in unified English)
    ascii_ratio = (sum(1 for c in wardrobe_clean if ord(c) < 128) / max(1, len(wardrobe_clean))) if wardrobe_clean else 0.0
    wardrobe_en = wardrobe_clean[:260].rstrip(" .;,") if ascii_ratio >= 0.75 else ""

    extra_ref_clause = ""
    if len(uploaded_refs) >= 2:
        extra_pics = ", ".join(f"<Picture {i}>" for i in range(2, len(uploaded_refs) + 1))
        extra_ref_clause = (
            f" Use {extra_pics} strictly for background atmosphere, architectural surface patina, and lighting color temperature only; "
            "keep <Subject 1>'s clothing, pose, and body 100% faithful to the wardrobe and scene described above."
        )

    if uploaded_refs:
        body = _strip_leading_identity_boilerplate(p_clean)
        wardrobe_lead = (
            f"MANDATORY OUTFIT FOR <Subject 1>: {wardrobe_en}. "
            if wardrobe_en
            else ""
        )
        ref_intro = (
            "<Subject 1> is the person in <Picture 1>. "
            "Keep ONLY <Subject 1>'s face, eyes, and hair likeness from <Picture 1>; completely replace clothing, pose, framing, lighting, and setting. "
        )
        full_prompt = f"{ref_intro}{wardrobe_lead}{body}{extra_ref_clause}{style_tail}"
    else:
        wardrobe_lead = f"MANDATORY OUTFIT: {wardrobe_en}. " if wardrobe_en else ""
        full_prompt = (
            f"{wardrobe_lead}{p_clean}{style_tail} "
            "Captured as an authentic unretouched 35mm live-action film photograph with sharp optical focus and grounded shadows."
        )

    unet_name = cc.resolve_model_name(
        "unet",
        ["minimax_h3_image_pruned_w4a8.safetensors", "minimax_h3_image_pruned_int8_convrot.safetensors"],
        "minimax_h3_image_pruned_w4a8.safetensors",
        cfg=CFG,
    )
    clip_name = cc.resolve_model_name(
        "clip",
        ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"],
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        cfg=CFG,
    )
    vae_name = cc.resolve_model_name(
        "vae",
        ["minimax_h3_image_vae_fp16.safetensors"],
        "minimax_h3_image_vae_fp16.safetensors",
        cfg=CFG,
    )

    cond_inputs = {
        "clip": ["10", 0],
        "vae": ["17", 0],
        "prompt": full_prompt,
        "width": img_w,
        "height": img_h,
    }
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "10": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"}},
        "17": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "32": {"class_type": "MiniMaxH3ImageConditioning", "inputs": cond_inputs},
        "33": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["32", 0]}},
        "38": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": 6,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["32", 0],
                "negative": ["33", 0],
                "latent_image": ["32", 1],
            },
        },
        "42": {"class_type": "VAEDecode", "inputs": {"samples": ["38", 0], "vae": ["17", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["42", 0], "filename_prefix": f"studio_kf/{proj_name}_{sid}"}},
    }
    for i, ref_rel in enumerate(uploaded_refs, 1):
        g[f"ref_{i}"] = {"class_type": "LoadImage", "inputs": {"image": ref_rel}}
        g["32"]["inputs"][f"images.image_{i}"] = [f"ref_{i}", 0]
    return g, (img_w, img_h)


def build_ref2va_still_graph(proj_name: str, sid: str, uploaded_refs: list[str], w: int, h: int, seed: int, prompt: str, style: str):
    ref_hint = (
        "Reference ONLY the person's facial identity and bone structure from <Picture 1>; "
        "STRICTLY REPLACE the clothing, outfit, body pose, camera angle, and background with the exact description above — do NOT copy the outfit or pose from <Picture 1>."
        if len(uploaded_refs) == 1
        else "Reference ONLY the person's facial identity from <Picture 1> and lighting realism from <Picture 2>; STRICTLY follow the exact wardrobe, outfit, pose, and scene described above."
    )
    style_clean = (style or "").strip()
    style_en = style_clean if (style_clean and all(ord(c) < 128 for c in style_clean)) else ""
    style_tail = f" Style: {style_en}." if style_en else ""
    full_prompt = (
        f"integrated_multimodal_description: {prompt.strip()} "
        f"{ref_hint}{style_tail} "
        "Photorealistic live-action 35mm cinema still, physically plausible anatomy and weight, authentic contact shadows and natural reflections, unretouched skin texture and crisp fabric weave, natural depth of field, zero CGI sheen, strictly ZERO written text, zero subtitles, zero watermarks."
    )

    use_ref2va = cc.has_model("unet", "ref2va", cfg=CFG)
    clip_name = cc.resolve_model_name("clip", ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"], "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", cfg=CFG)
    vae_name = cc.resolve_model_name("vae", ["minimax_h3_video_vae_int8_convrot.safetensors"], "minimax_h3_video_vae_int8_convrot.safetensors", cfg=CFG)

    if use_ref2va:
        unet_name = cc.resolve_model_name("unet", ["minimax_h3_ref2va_pruned_int8_convrot.safetensors"], "minimax_h3_ref2va_pruned_int8_convrot.safetensors", cfg=CFG)
        has_ref_lora = cc.has_model("lora", "ref2v_turbo", cfg=CFG)
        lora_name = cc.resolve_model_name(
            "lora",
            ["minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", CFG.get("cloud_lora_8step", ""), CFG.get("lora_8step", "")],
            "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
            cfg=CFG,
        )
        steps = 4 if has_ref_lora else 8
        use_lora = cc.has_model("lora", Path(lora_name).stem[:18], cfg=CFG)
        node16 = {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {"clip": ["10", 0], "vae": ["17", 0], "prompt": full_prompt, "width": w, "height": h, "length": 5, "ref_image_size": "match"},
        }
    else:
        # EasyColab default preset installs FL2VA rather than Ref2VA; generate clean 5-frame still from anchor via FL2VA.
        unet_name = cc.resolve_model_name("unet", ["minimax_h3_fl2va_pruned_int8_convrot.safetensors"], "minimax_h3_fl2va_pruned_int8_convrot.safetensors", cfg=CFG)
        lora_name = cc.resolve_model_name(
            "lora",
            [CFG.get("cloud_lora_8step", ""), CFG.get("lora_8step", ""), CFG.get("lora_4step", "")],
            CFG.get("cloud_lora_8step", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"),
            cfg=CFG,
        )
        use_lora = cc.has_model("lora", Path(lora_name).stem[:18], cfg=CFG)
        steps = 8 if use_lora else 16
        node16 = {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {"clip": ["10", 0], "vae": ["17", 0], "prompt": full_prompt, "width": w, "height": h, "length": 5, "first_frame": ["ref_0", 0]},
        }

    model_tail = ["7", 0] if use_lora else ["6", 0]
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "3": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"shift_video": 12.0, "shift_audio": 3.0, "model": ["1", 0]}},
        "6": {"class_type": "ModelAttentionBackend", "inputs": {"attention": "comfy kitchen attention", "model": ["3", 0]}},
        "10": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"}},
        "17": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "16": node16,
        "8": {"class_type": "BasicGuider", "inputs": {"model": model_tail, "conditioning": ["16", 0]}},
        "20": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "21": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "22": {"class_type": "BasicScheduler", "inputs": {"model": model_tail, "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "23": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["20", 0], "guider": ["8", 0], "sampler": ["21", 0], "sigmas": ["22", 0], "latent_image": ["16", 1]}},
        "30": {"class_type": "VAEDecode", "inputs": {"samples": ["23", 0], "vae": ["17", 0]}},
        "32": {"class_type": "CreateVideo", "inputs": {"images": ["30", 0], "fps": 24.0, "bit_depth": 8}},
        "92": {"class_type": "SaveVideo", "inputs": {"video": ["32", 0], "filename_prefix": f"studio_kf/{proj_name}_{sid}", "format": "mp4", "format.codec": "h264", "format.codec.encoding": "auto"}},
    }
    if use_lora:
        g["7"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": lora_name, "strength_model": 1.0, "model": ["6", 0]}}

    if use_ref2va:
        for i, ref_rel in enumerate(uploaded_refs):
            g[f"ref_{i}"] = {"class_type": "LoadImage", "inputs": {"image": ref_rel}}
            g["16"]["inputs"][f"ref_images.ref_image_{i}"] = [f"ref_{i}", 0]
    else:
        g["ref_0"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_refs[0]}}
    return g


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_kf_hash(payload: dict, anchors_dir: Path, ref_names: list[str]) -> str:
    ref_hashes = {
        r: (_file_sha256(anchors_dir / r) if (anchors_dir / r).is_file() else "missing")
        for r in ref_names
    }
    blob = json.dumps({"payload": payload, "ref_hashes": ref_hashes}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_keyframes(project_dir: Path, force: bool = False):
    meta = json.loads((project_dir / "project_meta.json").read_text(encoding="utf-8"))
    storyboard = json.loads((project_dir / "storyboard.json").read_text(encoding="utf-8"))
    kf_dir = project_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    wait_ready = lambda timeout=180: cc.wait_ready(timeout=timeout, cfg=CFG)
    wait_ready(timeout=180)
    ensure_main_anchor(project_dir, meta)

    anchors_dir = project_dir / "anchors"
    face_cache_dir = anchors_dir / "_face_id"
    uploaded_cache: dict[str, str] = {}
    params = meta.get("params") or {}
    use_face_crop = params.get("face_crop_anchor", True) is not False
    wardrobe_lock = str((meta.get("visual_bible") or {}).get("character_wardrobe_lock") or "").strip()

    def _stage_ref(fname: str, is_primary_subject: bool = False) -> tuple[str, Path]:
        local_src = anchors_dir / fname
        if is_primary_subject and use_face_crop and local_src.is_file():
            local_src = _build_face_id_crop(local_src, face_cache_dir)
        cache_key = str(local_src)
        if cache_key not in uploaded_cache:
            uploaded_cache[cache_key] = cc.upload_input(local_src, f"studio_refs_{project_dir.name}", cfg=CFG)
        return uploaded_cache[cache_key], local_src

    log_dir = project_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    st_file = log_dir / "status.json"
    st = {
        "stage": "keyframes", "state": "running", "total_shots": len(storyboard),
        "done_shots": 0, "current_shot": None,
        "shot_states": {r["shot_id"]: ("done" if (kf_dir / f"{r['shot_id']}_first.png").is_file() else "pending") for r in storyboard},
    }
    st_file.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

    has_h3_image = cc.has_model("unet", "minimax_h3_image", cfg=CFG) and cc.has_model("vae", "minimax_h3_image_vae", cfg=CFG)
    kf_engine = "minimax_h3_image" if has_h3_image else "ref2va_still"
    print(f"[Keyframes] Engine: {kf_engine}", flush=True)

    for idx, row in enumerate(storyboard, 1):
        sid = row["shot_id"]
        w, h = row["size"]
        out_png = kf_dir / f"{sid}_first.png"
        stamp_file = kf_dir / f"{sid}.kf.json"

        # Chained shots automatically inherit the exact last frame of the previous rendered video during FL2VA stage!
        if idx > 1 and row.get("continuity") == "chain":
            print(f"  [{idx}/{len(storyboard)}] {sid} is CHAIN (inherits last frame of prev shot), skip static keyframe.", flush=True)
            st["shot_states"][sid] = "done"
            st["done_shots"] = sum(1 for v in st["shot_states"].values() if v == "done")
            st_file.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
            continue

        direct = row.get("kf_direct")
        img_size = (w, h)
        if direct and (anchors_dir / direct).is_file():
            refs = [direct]
            kf_hash = compute_kf_hash({"direct": direct, "size": [w, h]}, anchors_dir, refs)
            g = None
        else:
            direct = None
            refs = [r for r in row.get("kf_refs", ["main.png"]) if (anchors_dir / r).is_file()] or ["main.png"]
            staged_pairs = [_stage_ref(r, is_primary_subject=(i == 0)) for i, r in enumerate(refs)]
            uploaded_refs = [u for u, _ in staged_pairs]
            staged_local_paths = [p for _, p in staged_pairs]
            if has_h3_image:
                g, img_size = build_h3_image_graph(
                    project_dir.name, sid, uploaded_refs, w, h, int(row["seed"]),
                    row["kf_prompt"], meta.get("style", ""), wardrobe_lock=wardrobe_lock,
                )
            else:
                g = build_ref2va_still_graph(project_dir.name, sid, uploaded_refs, w, h, int(row["seed"]), row["kf_prompt"], meta.get("style", ""))
            ref_digests = {p.name: (_file_sha256(p) if p.is_file() else "missing") for p in staged_local_paths}
            kf_hash = hashlib.sha256(
                json.dumps({"engine": kf_engine, "graph": g, "ref_digests": ref_digests}, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()

        prev_stamp = json.loads(stamp_file.read_text(encoding="utf-8")) if stamp_file.is_file() else {}
        if out_png.is_file() and not force and prev_stamp.get("hash") == kf_hash:
            print(f"  [{idx}/{len(storyboard)}] {sid}_first.png exact hash match ({kf_engine}), skip.", flush=True)
            st["shot_states"][sid] = "done"
            st["done_shots"] = sum(1 for v in st["shot_states"].values() if v == "done")
            st_file.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
            continue

        if out_png.is_file() and not force:
            print(f"  [{idx}/{len(storyboard)}] {sid} prompt/anchor/engine changed -> regenerating keyframe...", flush=True)

        st["current_shot"] = sid
        st["shot_states"][sid] = "running"
        st_file.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

        if direct:
            center_crop_resize(anchors_dir / direct, out_png, w, h)
            stamp_file.write_text(json.dumps({"hash": kf_hash, "direct": direct, "refs": refs, "size": [w, h]}, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [{idx}/{len(storyboard)}] {sid}_first.png ({w}x{h}) direct anchor OK.", flush=True)
            st["shot_states"][sid] = "done"
            st["done_shots"] = sum(1 for v in st["shot_states"].values() if v == "done")
            st_file.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
            continue

        t0 = time.monotonic()
        res = None
        last_err = None
        for attempt in range(2):
            try:
                pid = cc.enqueue(g, cfg=CFG)
                res = cc.wait_job(pid, timeout=600, cfg=CFG)
                break
            except Exception as exc:
                last_err = exc
                print(f"  [Warn] {sid} keyframe attempt {attempt + 1} failed ({exc}), freeing VRAM & retrying...", flush=True)
                cc.free_comfy_vram(CFG)
                if has_h3_image and attempt == 0 and img_size[0] > 2048:
                    # Graceful OOM fallback from 4MP to 2K if tight VRAM
                    g["32"]["inputs"]["width"] = 2048 if w >= h else 1152
                    g["32"]["inputs"]["height"] = 1152 if w >= h else 2048
                    img_size = (g["32"]["inputs"]["width"], g["32"]["inputs"]["height"])
                time.sleep(3)
        if res is None:
            raise RuntimeError(f"{sid} keyframe failed after retries: {last_err}")
        if has_h3_image:
            imgs = cc.download_artifacts(res, ".png", cache_dir=kf_dir / "_dl", cfg=CFG)
            if not imgs:
                raise RuntimeError(f"{sid}: MiniMax-H3-Image returned no PNG")
            tmp_png = out_png.with_suffix(".tmp.png")
            shutil.copy2(imgs[0], tmp_png)
            tmp_png.replace(out_png)
        else:
            vids = cc.download_artifacts(res, ".mp4", cache_dir=kf_dir / "_dl", cfg=CFG)
            if not vids:
                raise RuntimeError(f"{sid}: no video returned")
            tmp_png = out_png.with_suffix(".tmp.png")
            subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(vids[0]), "-vf", "select=eq(n\\,3)", "-frames:v", "1", str(tmp_png)], check=True)
            tmp_png.replace(out_png)
        stamp_file.write_text(json.dumps({
            "hash": kf_hash,
            "engine": kf_engine,
            "prompt": row["kf_prompt"],
            "refs": refs,
            "size": list(img_size),
            "seed": int(row["seed"]),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        st["shot_states"][sid] = "done"
        st["done_shots"] = sum(1 for v in st["shot_states"].values() if v == "done")
        st_file.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [{idx}/{len(storyboard)}] {sid}_first.png ({img_size[0]}x{img_size[1]}, {kf_engine}) DONE in {time.monotonic()-t0:.1f}s", flush=True)

    # Free ComfyUI VRAM cleanly before downstream FL2VA video stage loads
    cc.free_comfy_vram(CFG)
    st.update(state="stage_done", current_shot=None)
    st_file.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save contact sheet of generated non-chained keyframes
    tiles = []
    for r in storyboard:
        p = kf_dir / f"{r['shot_id']}_first.png"
        if p.is_file():
            tiles.append(Image.open(p).convert("RGB").resize((480, 270), Image.Resampling.LANCZOS))
    if tiles:
        cols = min(4, max(1, len(tiles)))
        rows = (len(tiles) + cols - 1) // cols
        grid = Image.new("RGB", (480 * cols, 270 * rows), (12, 14, 18))
        for i, im in enumerate(tiles):
            grid.paste(im, ((i % cols) * 480, (i // cols) * 270))
        grid.save(project_dir / "kf_contact_sheet.jpg", quality=92)
        print(f"[OK] Saved keyframe grid -> {project_dir / 'kf_contact_sheet.jpg'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-dir", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run_keyframes(args.project_dir, force=args.force)


if __name__ == "__main__":
    main()
