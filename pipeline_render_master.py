"""Stage 4: Resumable, Duplicate-Safe FL2VA Renderer with:
  - Seamless CHAIN continuity (auto-extracts exact last frame of prev shot as next shot's first_frame!)
  - Adaptive per-shot duration/frames (56f..158f)
  - Rich per-shot Environmental SFX & Soundscape mixer + optional FL2VA native audio mixing
  - 1080p Lanczos CRF mastering with optional title card & ASS subtitles.
"""

import argparse
import atexit
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import wave
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STUDIO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDIO_ROOT))
import cloud_comfy as cc

CFG = cc.load_cfg()
FFMPEG = CFG.get("ffmpeg") or shutil.which("ffmpeg") or "ffmpeg"

import audio_mixer as mix
mix.FFMPEG = FFMPEG

import prompt_expander as pe

FPS = 24
RATE = 48000

_SFX_RAW = str(CFG.get("sfx_dir") or "").strip()
SFX_DIR = Path(_SFX_RAW) if _SFX_RAW else None
WIND_MP3 = (SFX_DIR / "wind.mp3") if SFX_DIR else Path("__none__")
CLOCK_WAV = (SFX_DIR / "clock_ticking.wav") if SFX_DIR else Path("__none__")


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def is_pid_alive(pid: int) -> bool:
    if pid <= 0 or os.name != "nt":
        return False
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)) and code.value == 259)
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_hashed(path: Path, ns: str) -> str:
    return cc.upload_input(path, ns, cfg=CFG)


def get_queue_ids():
    q = cc.request("/queue", cfg=CFG)
    r = [x[1] for x in q.get("queue_running", []) if isinstance(x, list) and len(x) > 1]
    p = [x[1] for x in q.get("queue_pending", []) if isinstance(x, list) and len(x) > 1]
    return r, p


def extract_last_frame(mp4_path: Path, out_png: Path, target_w: int, target_h: int):
    """Extract the exact final frame of a rendered MP4 cleanly for seamless CHAIN continuity."""
    tmp_raw = out_png.with_suffix(".raw.png")
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-sseof", "-0.12", "-i", str(mp4_path), "-update", "1", "-frames:v", "1", str(tmp_raw)],
        check=True,
    )
    im = Image.open(tmp_raw).convert("RGB")
    if im.size != (target_w, target_h):
        im = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    im.save(out_png)
    tmp_raw.unlink(missing_ok=True)


def make_fl2va_graph(project_dir: Path, row: dict, vm: dict | None, params: dict, first_frame_path: Path):
    sid = row["shot_id"]
    steps = int(params.get("steps", CFG["default_steps"]))
    shift_video = float(params.get("shift_video", 12.0))
    use_sol = bool(params.get("use_sol", False))
    is_cloud = CFG.get("compute_mode") == "easycolab_cloud"
    res_mode = params.get("res_mode", "cloud_max" if is_cloud else "smart")

    if res_mode == "cloud_max" or (is_cloud and res_mode == "smart"):
        w, h = 1344, 768
    elif res_mode == "cloud_720p":
        w, h = 1280, 720
    elif res_mode == "all_1024":
        w, h = 1024, 576
    elif res_mode == "all_1152":
        w, h = 1152, 640
    else:
        w, h = row["size"]

    has_sync = bool(vm and (vm.get("text") or "").strip() and not row.get("is_vo"))
    frames = int(vm["recommended_frames"]) if has_sync else int(row.get("frames") or (vm["recommended_frames"] if vm else 90))
    ns = f"studio_cache_{project_dir.name}"

    _graph_p = Path(CFG["fl2va_base_graph"])
    if not _graph_p.is_absolute():
        _graph_p = STUDIO_ROOT / _graph_p
    g = json.loads(_graph_p.read_text(encoding="utf-8-sig"))
    unet_candidates = (
        [
            "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
            "minimax_h3_fl2va_pruned_w6a8.safetensors",
            "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            g["1"]["inputs"].get("unet_name", ""),
        ]
        if CFG.get("compute_mode") == "easycolab_cloud"
        else [g["1"]["inputs"].get("unet_name", ""), "minimax_h3_fl2va_pruned_int8_convrot.safetensors"]
    )
    g["1"]["inputs"]["unet_name"] = cc.resolve_model_name(
        "unet", unet_candidates, "minimax_h3_fl2va_pruned_int8_convrot.safetensors", cfg=CFG,
    )
    g["10"]["inputs"]["clip_name"] = cc.resolve_model_name(
        "clip", [g["10"]["inputs"].get("clip_name", ""), "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", cfg=CFG,
    )
    g["17"]["inputs"]["vae_name"] = cc.resolve_model_name(
        "vae", [g["17"]["inputs"].get("vae_name", ""), "minimax_h3_video_vae_int8_convrot.safetensors"],
        "minimax_h3_video_vae_int8_convrot.safetensors", cfg=CFG,
    )
    g["3"]["inputs"]["shift_video"] = shift_video

    disable_turbo = bool(
        params.get("disable_turbo_lora", CFG.get("cloud_defaults", {}).get("disable_turbo_lora_at_high_steps", True))
    )
    if steps <= 4:
        lora_candidates = [CFG.get("lora_4step", ""), CFG.get("cloud_lora_8step", ""), CFG.get("lora_8step", "")]
    else:
        lora_candidates = [CFG.get("cloud_lora_8step", ""), CFG.get("lora_8step", ""), CFG.get("lora_4step", "")]

    avail_loras = cc.discover_models(cfg=CFG).get("lora") or []
    chosen_lora = cc.resolve_model_name("lora", lora_candidates, lora_candidates[0] if lora_candidates else "", cfg=CFG)
    use_lora = not (steps >= 20 and disable_turbo)
    if avail_loras and chosen_lora not in avail_loras:
        use_lora = False

    if use_lora and chosen_lora:
        g["7"]["inputs"]["lora_name"] = chosen_lora
        g["8"]["inputs"]["model"] = ["7", 0]
        g["22"]["inputs"]["model"] = ["7", 0]
    else:
        g.pop("7", None)
        g["8"]["inputs"]["model"] = ["6", 0]
        g["22"]["inputs"]["model"] = ["6", 0]

    g["22"]["inputs"]["steps"] = steps

    # Supersample 4MP/2K lossless keyframes smoothly down to exact target w×h for crisp FL2VA Frame-0 conditioning
    upload_frame_path = first_frame_path
    try:
        with Image.open(first_frame_path) as im:
            if im.size != (w, h):
                im_rgb = im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
                stage_dir = project_dir / "keyframes" / "_staged"
                stage_dir.mkdir(parents=True, exist_ok=True)
                staged = stage_dir / f"{sid}_{w}x{h}.png"
                im_rgb.save(staged)
                upload_frame_path = staged
    except Exception:
        upload_frame_path = first_frame_path
    g["first_img"]["inputs"]["image"] = stage_hashed(upload_frame_path, ns)

    ref_prefix = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    motion_strength = str(params.get("motion_strength", "realistic")).lower()
    if motion_strength == "subtle":
        motion_directive = "Measured, physically grounded micro-motion and a steady camera preserve the exact subject likeness, natural skin pores, and wardrobe from <Picture 1>."
    elif motion_strength == "normal":
        motion_directive = "Clear, believable real-world human biomechanics and smooth documentary camera movement preserve the exact face and unretouched wardrobe textures from <Picture 1>."
    elif motion_strength == "realistic":
        motion_directive = "Physically grounded human biomechanics with real weight, momentum, subtle breathing, natural eye blinks, and authentic camera inertia strictly preserve the subject's likeness, natural skin texture, and exact wardrobe from <Picture 1>."
    else:
        motion_directive = "Full-range, unmistakable physical action with real limb and torso inertia, vivid environmental reaction, and decisive cinema camera motion cleanly execute every described beat while preserving the subject identity and exact wardrobe from <Picture 1>."

    quality_tail = (
        "Shot as continuous 35mm live-action cinema footage with physically plausible anatomy, real-world gravity, "
        "natural fabric and hair inertia, consistent contact shadows, stable practical lighting, and unretouched natural textures."
    )
    motion = (row.get("video_prompt") or "").strip()
    amb_en = (
        (row.get("soundscape_en") or "").strip()
        or (row.get("ambient_prompt") or pe.SFX_CATALOG.get(row.get("sfx_type", "room_tone"), pe.SFX_CATALOG["room_tone"])[1]).strip()
    )
    music_en = (row.get("music_en") or "N/A").strip() or "N/A"
    shot_prefix = "" if motion.lower().startswith("live-action") or motion.lower().startswith("cinematic") else "Live-action, cinematic, "

    if has_sync:
        wav_path = Path(vm["file"])
        with wave.open(str(wav_path)) as wf:
            vdur = wf.getnframes() / wf.getframerate()
            while frames / FPS < vdur + 0.08 and frames < 158:
                frames += 17
        g["audio_ref"]["inputs"]["audio"] = stage_hashed(wav_path, ns)
        g["audio_vae_dry"]["inputs"]["vae_name"] = cc.resolve_model_name(
            "vae", [g["audio_vae_dry"]["inputs"].get("vae_name", ""), "minimax_h3_audio_vae_fp32.safetensors"],
            "minimax_h3_audio_vae_fp32.safetensors", cfg=CFG,
        )
        spoken_line = str(vm.get("text") or "").strip()
        dialogue_clause = (
            f"The on-screen speaker (S1) says: <d>[Chinese] {spoken_line}</d> "
            "with clear, natural lip, jaw, and cheek articulation timed to the supplied audio."
        )
        prompt = (
            f"{ref_prefix}\n\n"
            f"integrated_multimodal_description: [Shot 1] {shot_prefix}{motion} {dialogue_clause} {motion_directive} {quality_tail}\n\n"
            f"overall_soundscape: {amb_en}.\n\n"
            f"non_diegetic_music: {music_en}"
        )
    else:
        for node in ("audio_ref", "audio_vae_dry", "audio_guide"):
            g.pop(node, None)
        g["8"]["inputs"]["conditioning"] = ["16", 0]
        prompt = (
            f"{ref_prefix}\n\n"
            f"integrated_multimodal_description: [Shot 1] {shot_prefix}{motion} {motion_directive} {quality_tail}\n\n"
            f"overall_soundscape: {amb_en}.\n\n"
            f"non_diegetic_music: {music_en}"
        )

    seed_offset = int(params.get("base_seed", 500)) % 10000
    g["16"]["inputs"].update(width=w, height=h, length=frames, prompt=prompt)
    g["20"]["inputs"]["noise_seed"] = int(row.get("seed", 83000)) + seed_offset
    g["92"]["inputs"]["filename_prefix"] = f"studio_fl2va/{project_dir.name}_{sid}"

    if use_sol:
        model_ref = ["7", 0] if "7" in g else ["6", 0]
        g["sol_attn"] = {
            "class_type": "BlockSparseAttention",
            "inputs": {
                "model": model_ref, "selection": "sol-attn", "selection.tau": 1.25,
                "start_percent": 0.25, "end_percent": 0.90, "dense_blocks": "0, 1, 48, 49",
                "min_tokens": 4096, "extra_tokens": 256, "sink_conditioning": "exact_kv_and_rows", "verbose": False,
            },
        }
        g["8"]["inputs"]["model"] = ["sol_attn", 0]
        g["22"]["inputs"]["model"] = ["sol_attn", 0]

    return g, frames, [w, h]


def probe_frames(mp4: Path) -> int:
    r = subprocess.run([FFMPEG, "-hide_banner", "-i", str(mp4), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.findall(r"frame=\s*(\d+)", r.stderr)
    if m:
        return int(m[-1])
    dm = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", r.stderr)
    if dm:
        sec = int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))
        return max(1, round(sec * FPS))
    raise RuntimeError(f"Could not probe frames for {mp4}")


def has_audio_stream(mp4: Path) -> bool:
    r = subprocess.run([FFMPEG, "-hide_banner", "-i", str(mp4), "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return "Audio:" in r.stderr


def tc(sec: float) -> str:
    ticks = max(0, round(sec * 100))
    return f"{ticks // 360000}:{ticks // 6000 % 60:02d}:{ticks // 100 % 60:02d}.{ticks % 100:02d}"


def soft_limit(arr: np.ndarray, knee: float = 0.74, ceiling: float = 0.83) -> np.ndarray:
    peak = float(np.max(np.abs(arr)))
    if peak <= knee:
        return arr
    if peak > 1.15:
        arr = arr * (1.15 / peak)
    mag = np.abs(arr)
    over = np.maximum(0.0, mag - knee)
    span = ceiling - knee
    return np.sign(arr) * np.where(mag > knee, knee + span * np.tanh(over / span), mag)


def _pinkish_noise(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n, 2)).astype(np.float32)
    # Smooth simple 1-pole lowpass via cumulative weighted decay in frequency domain (fast & clean)
    freqs = np.fft.rfftfreq(n, d=1.0 / RATE)
    scale = 1.0 / np.maximum(1.0, (freqs / 180.0) ** 0.75)
    out = np.zeros_like(white)
    for ch in range(2):
        spec = np.fft.rfft(white[:, ch]) * scale
        out[:, ch] = np.fft.irfft(spec, n=n).astype(np.float32)
    out /= max(float(np.max(np.abs(out))), 1e-5)
    return out


def render_shot_sfx(sfx_type: str, dur_sec: float, seed: int) -> np.ndarray:
    """Generate clean, realistic stereo environmental foley/ambience for silent or dialogue shots."""
    n = max(100, int(round(dur_sec * RATE)))
    if sfx_type == "none":
        return np.zeros((n, 2), dtype=np.float32)

    if sfx_type == "wind" and WIND_MP3.is_file():
        w = mix.decode(WIND_MP3, start=4.0 + (seed % 15), length=dur_sec, filtered="highpass=f=80,lowpass=f=2400")
        return mix.fade(w, 0.25, 0.35) * (0.014 / max(mix.rms(w), 1e-5))

    if sfx_type == "clock" and CLOCK_WAV.is_file():
        c = mix.decode(CLOCK_WAV, start=0.0, length=dur_sec, filtered="highpass=f=380,lowpass=f=5600")
        return mix.fade(c, 0.15, 0.20) * (0.018 / max(mix.rms(c), 1e-5))

    tt = np.arange(n, dtype=np.float32) / RATE
    pink = _pinkish_noise(n, seed)

    if sfx_type == "rain":
        # Soft steady drizzle + gentle high-freq pattering droplets
        rng = np.random.default_rng(seed + 11)
        white = rng.standard_normal((n, 2)).astype(np.float32) * 0.14
        sig = pink * 0.028 + white * 0.010
        # Gentle rhythmic rainfall swell
        mod = 0.85 + 0.15 * np.sin(2 * np.pi * 0.22 * tt)[:, None]
        return mix.fade(sig * mod, 0.25, 0.35)

    if sfx_type == "ocean":
        # Rolling stereo ocean waves (~0.14 Hz swell)
        wave_env = (0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.16 * tt - 0.6)) ** 1.8)[:, None]
        return mix.fade(pink * 0.038 * wave_env, 0.30, 0.40)

    if sfx_type == "kitchen_steam":
        # Warm boiling/simmering low bubble rumble + soft steam hiss
        rng = np.random.default_rng(seed + 23)
        hiss = rng.standard_normal((n, 2)).astype(np.float32) * 0.008
        sig = pink * 0.022 + hiss
        # Occasional gentle pot/bowl clink
        for cl_t in (dur_sec * 0.28, dur_sec * 0.72):
            s0 = int(cl_t * RATE)
            cn = min(int(0.18 * RATE), n - s0)
            if cn > 10:
                ct = np.arange(cn, dtype=np.float32) / RATE
                clink = np.sin(2 * np.pi * 2450 * ct) * np.exp(-ct / 0.035) * 0.018
                sig[s0:s0 + cn, 0] += clink * 0.8
                sig[s0:s0 + cn, 1] += clink * 1.0
        return mix.fade(sig, 0.25, 0.30)

    if sfx_type == "city_night":
        # Deep distant urban hum + subtle passing car whoosh
        hum = (np.sin(2 * np.pi * 58 * tt) * 0.006 + np.sin(2 * np.pi * 116 * tt) * 0.003)[:, None]
        pass_env = np.exp(-((tt - dur_sec * 0.55) / 1.1) ** 2)[:, None]
        sig = pink * (0.012 + 0.014 * pass_env) + hum
        return mix.fade(sig, 0.25, 0.35)

    if sfx_type == "forest":
        # Gentle breeze + 2-3 delicate distant bird chirps
        sig = pink * 0.014
        rng = np.random.default_rng(seed + 31)
        for bt in np.linspace(0.7, max(1.0, dur_sec - 0.7), 3):
            s0 = int(bt * RATE)
            bn = min(int(0.14 * RATE), n - s0)
            if bn > 20:
                ct = np.arange(bn, dtype=np.float32) / RATE
                f0 = float(rng.uniform(2600, 3800))
                chirp = np.sin(2 * np.pi * (f0 + 450 * np.sin(2 * np.pi * 9 * ct)) * ct) * np.sin(np.pi * ct / (bn / RATE)) * 0.014
                pan = float(rng.uniform(0.2, 0.8))
                sig[s0:s0 + bn, 0] += chirp * pan
                sig[s0:s0 + bn, 1] += chirp * (1.0 - pan)
        return mix.fade(sig, 0.25, 0.35)

    if sfx_type == "footsteps":
        sig = pink * 0.008
        step_interval = 0.62
        t_step = 0.35
        idx = 0
        while t_step < dur_sec - 0.3:
            s0 = int(t_step * RATE)
            sn = min(int(0.11 * RATE), n - s0)
            if sn > 10:
                ct = np.arange(sn, dtype=np.float32) / RATE
                thud = (np.sin(2 * np.pi * 95 * ct) * 0.6 + pink[s0:s0 + sn, 0] * 0.4) * np.exp(-ct / 0.025) * 0.045
                sig[s0:s0 + sn, 0] += thud * (0.95 if idx % 2 == 0 else 0.75)
                sig[s0:s0 + sn, 1] += thud * (0.75 if idx % 2 == 0 else 0.95)
            t_step += step_interval
            idx += 1
        return mix.fade(sig, 0.20, 0.25)

    if sfx_type == "crowd":
        # Warm muffled distant chatter murmur
        mod = (0.7 + 0.3 * np.sin(2 * np.pi * 0.7 * tt + 0.4))[:, None]
        return mix.fade(pink * 0.024 * mod, 0.25, 0.35)

    # Default: warm subtle room_tone
    return mix.fade(pink * 0.007, 0.25, 0.30)


def synth_ambient_bed(total_samples: int, level: float = 0.65) -> np.ndarray:
    buf = np.zeros((total_samples, 2), dtype=np.float32)
    if level <= 0.01:
        return buf
    chords = [[48, 55, 60, 64], [45, 52, 57, 60], [41, 48, 53, 57], [43, 50, 55, 59]]
    t, ci = 0.2, 0
    total_s = total_samples / RATE
    while t < total_s - 0.5:
        ch = chords[ci % len(chords)]
        seg = min(3.4, total_s - t)
        s0, n = int(t * RATE), min(int(seg * RATE), total_samples - int(t * RATE))
        if n <= 10:
            break
        tt = np.arange(n, dtype=np.float32) / RATE
        env = np.clip(tt / 0.8, 0, 1) * np.clip((seg - tt) / 0.8, 0, 1)
        for j, m in enumerate(ch):
            f = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
            det = 1.0015 if j % 2 == 0 else 0.9985
            buf[s0:s0 + n, 0] += np.sin(2 * np.pi * f * tt) * env * 0.014 * level
            buf[s0:s0 + n, 1] += np.sin(2 * np.pi * f * det * tt + 0.3) * env * 0.014 * level
        t += 3.0
        ci += 1
    return buf


def make_title_card(out_mp4: Path, title: str, subtitle: str, crf: int = 15, dur: float = 3.2):
    arr = np.zeros((1080, 1920, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:1080, 0:1920]
    dist = np.sqrt(((xx - 960.0) / 960.0) ** 2 + ((yy - 520.0) / 620.0) ** 2)
    vign = np.clip(1.0 - dist * 0.72, 0.14, 1.0)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = 10 * vign, 13 * vign, 19 * vign
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    font_candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    fp = next((p for p in font_candidates if Path(p).exists()), None)
    if fp:
        f_main, f_sub = ImageFont.truetype(fp, 80), ImageFont.truetype(fp, 36)
    else:
        f_main = ImageFont.load_default()
        f_sub = ImageFont.load_default()
    draw.rectangle([620, 446, 1300, 449], fill=(56, 189, 248))
    for y, txt, fnt, col in ((486, title, f_main, (244, 244, 248)), (620, subtitle, f_sub, (161, 161, 178))):
        bb = draw.textbbox((0, 0), txt, font=fnt)
        draw.text(((1920 - (bb[2] - bb[0])) // 2, y), txt, font=fnt, fill=col)
    png = out_mp4.with_suffix(".png")
    img.save(png)
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-loop", "1", "-t", f"{dur:.3f}", "-i", str(png),
         "-vf", f"fade=t=in:st=0:d=0.4,fade=t=out:st={dur-0.45:.3f}:d=0.45,format=yuv420p",
         "-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-an", str(out_mp4)],
        check=True,
    )


def run_render_and_master(project_dir: Path, steps: int | None = None, force: bool = False, master_only: bool = False, only_shot: str | None = None):
    log_dir = project_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    lock_file = log_dir / "batch.lock"
    status_file = log_dir / "status.json"
    inflight_file = log_dir / "inflight_job.json"
    main_log = log_dir / "batch.log"

    if lock_file.is_file():
        old_pid = int(json.loads(lock_file.read_text(encoding="utf-8")).get("pid", 0))
        if old_pid != os.getpid() and is_pid_alive(old_pid):
            print(f"ABORT: batch already running (PID={old_pid})", flush=True)
            sys.exit(2)
    lock_file.write_text(json.dumps({"pid": os.getpid(), "started_at": now_str()}, indent=2), encoding="utf-8")
    atexit.register(lambda: lock_file.unlink(missing_ok=True))

    def log(msg: str):
        line = f"[{now_str()}] {msg}"
        print(line, flush=True)
        with main_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_st(st: dict):
        st["updated_at"] = now_str()
        st["pid"] = os.getpid()
        tmp = status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(status_file)

    meta = json.loads((project_dir / "project_meta.json").read_text(encoding="utf-8"))
    params = dict(meta.get("params", {}))
    if steps is not None:
        params["steps"] = int(steps)
    used_steps = int(params.get("steps", CFG["default_steps"]))

    storyboard = json.loads((project_dir / "storyboard.json").read_text(encoding="utf-8"))
    voice_meta = json.loads((project_dir / "voices" / "selected" / "selected_voices.json").read_text(encoding="utf-8")) if (project_dir / "voices" / "selected" / "selected_voices.json").is_file() else {}
    shots_dir = project_dir / "shots"
    kf_dir = project_dir / "keyframes"
    shots_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    shot_states = {r["shot_id"]: ("done" if (shots_dir / f"{r['shot_id']}.mp4").is_file() else "pending") for r in storyboard}
    st = {
        "stage": "master" if master_only else "render",
        "state": "running",
        "started_epoch": time.time(),
        "steps": used_steps,
        "total_shots": len(storyboard),
        "done_shots": sum(1 for v in shot_states.values() if v == "done"),
        "current_shot": None,
        "current_prompt_id": None,
        "avg_shot_s": 220.0 if used_steps >= 8 else 115.0,
        "shot_states": shot_states,
        "shot_times": [],
    }
    save_st(st)

    try:
        if not master_only:
            cc.wait_ready(timeout=180, cfg=CFG)
            log(f"START FL2VA {used_steps}-step render ({len(storyboard)} shots, only_shot={only_shot})")
            prev_mp4: Path | None = None
            for idx, row in enumerate(storyboard, 1):
                sid = row["shot_id"]
                raw = shots_dir / f"{sid}.mp4"
                if only_shot and sid != only_shot:
                    if raw.is_file():
                        prev_mp4 = raw
                    continue

                vm = voice_meta.get(sid)
                stamp = shots_dir / f"{sid}.render.json"

                # Resolve first frame: CHAIN uses exact last frame of previous rendered shot!
                w_target, h_target = row["size"]
                is_cloud = CFG.get("compute_mode") == "easycolab_cloud"
                rm = params.get("res_mode", "cloud_max" if is_cloud else "smart")
                if rm == "cloud_max" or (is_cloud and rm == "smart"):
                    w_target, h_target = 1344, 768
                elif rm == "cloud_720p":
                    w_target, h_target = 1280, 720
                elif rm == "all_1024":
                    w_target, h_target = 1024, 576
                elif rm == "all_1152":
                    w_target, h_target = 1152, 640

                if idx > 1 and row.get("continuity") == "chain" and prev_mp4 and prev_mp4.is_file():
                    chained_png = kf_dir / f"{sid}_first.png"
                    extract_last_frame(prev_mp4, chained_png, w_target, h_target)
                    first_frame_path = chained_png
                    log(f"[{idx}/{len(storyboard)}] {sid} CHAIN: extracted exact last frame of {prev_mp4.name} -> {chained_png.name}")
                else:
                    first_frame_path = kf_dir / f"{sid}_first.png"
                    if not first_frame_path.is_file():
                        fallback = project_dir / "anchors" / "main.png"
                        if fallback.is_file():
                            first_frame_path = fallback
                        else:
                            raise FileNotFoundError(f"Missing keyframe for {sid}: {first_frame_path}")

                graph, used_f, used_sz = make_fl2va_graph(project_dir, row, vm, params, first_frame_path)
                g_hash = hashlib.sha256(json.dumps(graph, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

                cur = json.loads(stamp.read_text(encoding="utf-8")) if stamp.is_file() else {}
                if raw.is_file() and raw.stat().st_size > 40_000 and cur.get("state") == "done" and cur.get("graph") == graph and not force:
                    log(f"[{idx}/{len(storyboard)}] {sid} exact cache hit, skip.")
                    st["shot_states"][sid] = "done"
                    st["done_shots"] = sum(1 for v in st["shot_states"].values() if v == "done")
                    save_st(st)
                    prev_mp4 = raw
                    continue

                while True:
                    r_ids, p_ids = get_queue_ids()
                    if not r_ids and not p_ids:
                        break
                    time.sleep(4)

                t0 = time.monotonic()
                res = None
                last_render_err = None
                pid = ""
                for attempt in range(2):
                    try:
                        if attempt == 0 and idx == 1:
                            cc.free_comfy_vram(CFG)
                        pid = cc.enqueue(graph, cfg=CFG)
                        inflight_file.write_text(json.dumps({"shot_id": sid, "prompt_id": pid, "graph_hash": g_hash}), encoding="utf-8")
                        cont_tag = "CHAIN" if (idx > 1 and row.get("continuity") == "chain") else "CUT"
                        log(f"[{idx}/{len(storyboard)}] SUBMIT {sid} ({used_sz[0]}x{used_sz[1]} {used_f}f {cont_tag} steps={used_steps}) -> {pid}")
                        st["shot_states"][sid] = "running"
                        st.update(stage="render", state="running", current_shot=sid, current_prompt_id=pid, current_shot_started_epoch=time.time(), current_spec=f"{used_sz[0]}×{used_sz[1]} · {used_f}f · {cont_tag}")
                        save_st(st)
                        res = cc.wait_job(pid, timeout=2400, cfg=CFG)
                        break
                    except Exception as exc:
                        last_render_err = exc
                        log(f"[{idx}/{len(storyboard)}] WARN {sid} attempt {attempt + 1} failed ({exc}); freeing VRAM & retrying...")
                        cc.free_comfy_vram(CFG)
                        time.sleep(3)
                if res is None:
                    raise RuntimeError(f"{sid} render failed after retry: {last_render_err}")
                vids = cc.download_artifacts(res, ".mp4", cache_dir=shots_dir / "_dl", cfg=CFG)
                if not vids:
                    raise RuntimeError(f"{sid}: no MP4 returned")
                tmp = raw.with_suffix(".mp4.tmp")
                shutil.copy2(vids[0], tmp)
                tmp.replace(raw)
                dt = time.monotonic() - t0
                stamp.write_text(json.dumps({"job": pid, "state": "done", "steps": used_steps, "continuity": cont_tag, "size": used_sz, "frames": used_f, "elapsed_s": round(dt, 1), "graph": graph}, ensure_ascii=False, indent=2), encoding="utf-8")
                inflight_file.unlink(missing_ok=True)
                st["shot_states"][sid] = "done"
                st["done_shots"] = sum(1 for v in st["shot_states"].values() if v == "done")
                st["shot_times"].append(round(dt, 1))
                st["avg_shot_s"] = round(sum(st["shot_times"]) / len(st["shot_times"]), 1)
                save_st(st)
                prev_mp4 = raw
                log(f"[{idx}/{len(storyboard)}] DONE {sid}.mp4 in {dt:.1f}s ({raw.stat().st_size//1024} KB)")

        if only_shot:
            st.update(state="completed", current_shot=None, current_prompt_id=None)
            save_st(st)
            log(f"SINGLE SHOT COMPLETE: {only_shot}")
            return

        # ==================== MASTER 1080p FILM + SMART SFX ====================
        st.update(stage="master", state="running", current_shot="1080p 母带合成", current_prompt_id=None)
        save_st(st)
        mw = project_dir / "master_work"
        mw.mkdir(parents=True, exist_ok=True)

        crf = int(params.get("crf", 14 if CFG.get("compute_mode") == "easycolab_cloud" else 15))
        enable_card = bool(params.get("enable_title_card", True))
        enable_subs = bool(params.get("enable_subtitles", True))
        enable_sfx = params.get("enable_sfx", True) is not False
        use_native_audio = bool(params.get("use_native_audio", False))
        sub_size = int(params.get("subtitle_size", 54))
        bgm_level = float(params.get("bgm_level", 65)) / 100.0
        voice_rms = float(params.get("voice_rms", 0.125))

        timeline = []
        cur_f = 0
        if enable_card:
            card = mw / "title_card.mp4"
            make_title_card(card, meta.get("title", project_dir.name), meta.get("subtitle", "LOCAL FL2VA STUDIO"), crf=crf, dur=3.2)
            timeline.append({"shot": "card", "path": card, "src_f": round(3.2 * FPS), "out_f": round(3.2 * FPS), "slowmo": 1.0, "at": 0, "is_card": True, "voice": None, "sfx_type": "none"})
            cur_f += round(3.2 * FPS)

        for row in storyboard:
            sid = row["shot_id"]
            mp4 = shots_dir / f"{sid}.mp4"
            af = probe_frames(mp4)
            vm = voice_meta.get(sid)
            sm, of = 1.0, af
            if vm and vm.get("is_vo") and vm.get("duration"):
                need = 0.15 + vm["duration"] + 0.30
                if of / FPS < need:
                    of = int(np.ceil(need * FPS))
                    sm = of / af
            timeline.append({
                "shot": sid, "path": mp4, "src_f": af, "out_f": of, "slowmo": sm, "at": cur_f,
                "is_card": False, "voice": vm, "sfx_type": row.get("sfx_type") or "room_tone", "seed": int(row.get("seed", 100)),
            })
            cur_f += of

        total_samples = cur_f * RATE // FPS
        dlg = np.zeros((total_samples, 2), dtype=np.float32)
        sfx_bus = np.zeros((total_samples, 2), dtype=np.float32)
        ev = []
        speech_wins = []

        for r in timeline:
            if r["is_card"]:
                continue
            shot_start = r["at"] / FPS
            shot_dur = r["out_f"] / FPS
            end_s = shot_start + shot_dur

            # Mix environmental SFX for every shot (stronger presence on silent shots, subtle bed under dialogue!)
            if enable_sfx:
                sfx_arr = render_shot_sfx(r["sfx_type"], shot_dur, r.get("seed", 100))
                gain = 1.0 if not r["voice"] else 0.45
                mix.place(sfx_bus, sfx_arr * gain, shot_start)

            # Optionally blend native MiniMax H3 FL2VA generated audio on non-dialogue shots
            if use_native_audio and not r["voice"] and has_audio_stream(r["path"]):
                try:
                    nat = mix.decode(r["path"], length=shot_dur, filtered="highpass=f=60,lowpass=f=9000")
                    if mix.rms(nat) > 1e-4:
                        nat *= min(0.032 / mix.rms(nat), 0.35 / max(float(np.max(np.abs(nat))), 1e-5))
                        mix.place(sfx_bus, mix.fade(nat, 0.15, 0.20), shot_start)
                except Exception:
                    pass

            if not r["voice"]:
                continue
            vm = r["voice"]
            at_s = shot_start + (0.15 if vm["is_vo"] else 0.0)
            sp = mix.decode(Path(vm["file"]), filtered="highpass=f=72,lowpass=f=10500")
            a, b = mix.speech_range(sp)
            core = sp[round(a * RATE):round(b * RATE)]
            sp *= min(voice_rms / max(mix.rms(core if len(core) > 100 else sp), 1e-5), 0.74 / max(float(np.max(np.abs(sp))), 1e-5))
            mix.place(dlg, sp, at_s)
            sa, sb = at_s + a, at_s + b
            speech_wins.append((sa, sb))
            if enable_subs and vm.get("text"):
                ev.append(f"Dialogue: 0,{tc(max(0, sa - 0.04))},{tc(min(end_s - 0.05, sb + 0.25))},Dialogue,,0,0,0,,{vm['text']}")

        bed = synth_ambient_bed(total_samples, level=bgm_level)
        t_arr = np.arange(total_samples, dtype=np.float32) / RATE
        env = np.ones(total_samples, dtype=np.float32)
        for sa, sb in speech_wins:
            np.minimum(env, np.interp(t_arr, [sa - 0.2, sa - 0.05, sb + 0.15, sb + 0.45], [1.0, 0.35, 0.35, 1.0]), out=env)
        master_arr = soft_limit(dlg + sfx_bus + mix.fade(bed * env[:, None], 0.35, 0.9))

        wav_out = mw / "master_audio.wav"
        with wave.open(str(wav_out), "wb") as wf:
            wf.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
            wf.writeframes((np.clip(master_arr, -1, 1) * 32767).astype("<i2").tobytes())

        has_subs = enable_subs and len(ev) > 0
        if has_subs:
            ass_hdr = (
                "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
                "[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
                f"Style: Dialogue,Microsoft YaHei,{sub_size},&H00F9F8F0,&H00F9F8F0,&H0012161E,&H88000000,-1,0,0,0,100,100,1,0,1,3.2,1.2,2,110,110,68,1\n\n"
                "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
            )
            (mw / "master_sub.ass").write_text(ass_hdr + "\n".join(ev) + "\n", encoding="utf-8-sig")

        is_cloud_master = CFG.get("compute_mode") == "easycolab_cloud"
        cc.free_comfy_vram(CFG)
        geom = (
            "crop='trunc(min(iw,ih*16/9)/2)*2':'trunc(min(ih,iw*9/16)/2)*2',"
            "scale=1920:1080:flags=lanczos:param0=3,unsharp=5:5:0.42:3:3:0.12,setsar=1"
            if is_cloud_master
            else "crop='trunc(min(iw,ih*16/9)/2)*2':'trunc(min(ih,iw*9/16)/2)*2',scale=1920:1080:flags=lanczos:param0=3,setsar=1"
        )
        master_crf = min(int(crf), 13) if is_cloud_master else int(crf)
        master_preset = "slow" if is_cloud_master else "medium"
        inputs, filters = [], []
        for i, r in enumerate(timeline):
            inputs.extend(["-i", str(r["path"])])
            if r["is_card"]:
                filters.append(f"[{i}:v]trim=start_frame=0:end_frame={r['out_f']},setpts=PTS-STARTPTS,fps={FPS},format=yuv420p[v{i}]")
            else:
                pts = f"(PTS-STARTPTS)*{r['slowmo']:.6f}" if abs(r["slowmo"] - 1.0) > 1e-4 else "PTS-STARTPTS"
                filters.append(f"[{i}:v]trim=start_frame=0:end_frame={r['src_f']},setpts={pts},fps={FPS},trim=start_frame=0:end_frame={r['out_f']},setpts=PTS-STARTPTS,{geom}[v{i}]")
        tail_filter = ",ass=master_sub.ass[out]" if has_subs else "[out]"
        filters.append("".join(f"[v{i}]" for i in range(len(timeline))) + f"concat=n={len(timeline)}:v=1:a=0{tail_filter}")

        safe_title = re.sub(r'[\\/:*?"<>|]', "_", meta.get("title", project_dir.name))
        out_mp4 = project_dir / f"{safe_title}_成片.mp4"
        subprocess.run(
            [FFMPEG, "-y", "-v", "error", *inputs, "-i", str(wav_out),
             "-filter_complex", ";".join(filters), "-map", "[out]", "-map", f"{len(timeline)}:a:0",
             "-r", str(FPS), "-c:v", "libx264", "-preset", master_preset, "-crf", str(master_crf),
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-ar", str(RATE), "-movflags", "+faststart", str(out_mp4)],
            cwd=mw, check=True,
        )
        log(f"MASTER DONE: {out_mp4} ({cur_f/FPS:.2f}s, {out_mp4.stat().st_size/1024**2:.2f} MB)")
        st.update(stage="done", state="completed", current_shot=None, current_prompt_id=None, final_video=str(out_mp4))
        save_st(st)
    except Exception as exc:
        if st.get("current_shot") in st.get("shot_states", {}):
            st["shot_states"][st["current_shot"]] = "error"
        st.update(state="failed", error=str(exc))
        save_st(st)
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-dir", type=Path, required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--force", action="store_true")
    p.add_argument("--master-only", action="store_true")
    p.add_argument("--only-shot", type=str)
    args = p.parse_args()
    run_render_and_master(args.project_dir, steps=args.steps, force=args.force, master_only=args.master_only, only_shot=args.only_shot)


if __name__ == "__main__":
    main()
