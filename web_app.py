"""H3 Studio · 本地/云端 AI 短片自动化工坊 (Flask Web Service on http://127.0.0.1:7868)."""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image

STUDIO_ROOT = Path(__file__).resolve().parent
PROJECTS_ROOT = STUDIO_ROOT / "projects"
CONFIG_PATH = STUDIO_ROOT / "studio_config.json"
EXAMPLE_CONFIG_PATH = STUDIO_ROOT / "studio_config.example.json"

sys.path.insert(0, str(STUDIO_ROOT))
import cloud_comfy as cc
import pipeline_prepare as pp
import prompt_expander as pe
import plan_script as ps
import ref_retriever as rr

app = Flask(__name__, template_folder=str(STUDIO_ROOT / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload cap

ACTIVE_PROCS: dict[str, subprocess.Popen] = {}
_MODEL_PROBE_CACHE: dict[str, tuple[float, bool, bool]] = {}


def load_cfg() -> dict:
    if not CONFIG_PATH.is_file() and EXAMPLE_CONFIG_PATH.is_file():
        shutil.copy2(EXAMPLE_CONFIG_PATH, CONFIG_PATH)
    p = CONFIG_PATH if CONFIG_PATH.is_file() else EXAMPLE_CONFIG_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def save_cfg(cfg: dict):
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_proj_name(name: str) -> str:
    clean = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", (name or "").strip()).strip("_")
    return clean or "magic_story"


def get_proj_dir(name: str) -> Path:
    d = PROJECTS_ROOT / safe_proj_name(name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "anchors").mkdir(exist_ok=True)
    return d


def is_proc_running(proj_name: str) -> tuple[bool, int | None]:
    p = ACTIVE_PROCS.get(proj_name)
    if p is not None and p.poll() is None:
        return True, p.pid
    # Also check lockfile from independent run
    lock = PROJECTS_ROOT / proj_name / "logs" / "batch.lock"
    if lock.is_file():
        try:
            pid = int(json.loads(lock.read_text(encoding="utf-8")).get("pid", 0))
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if h:
                try:
                    c = ctypes.c_ulong()
                    if ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(c)) and c.value == 259:
                        return True, pid
                finally:
                    ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            pass
    return False, None


@app.route("/")
def index():
    return render_template("index.html")


def _probe_comfy_capabilities(cfg: dict, mode: str, comfy_ok: bool) -> tuple[bool, bool]:
    """30s-cached probe for (lora4_exists, has_h3_image) to keep /api/health snappy."""
    active_url = cc.normalize_url((cfg.get("easycolab") or {}).get("comfy_url") or cfg.get("comfy_url") or "")
    cache_key = f"{mode}:{active_url}:{comfy_ok}"
    now = time.monotonic()
    cached = _MODEL_PROBE_CACHE.get(cache_key)
    if cached and (now - cached[0]) < 30.0:
        return cached[1], cached[2]
    if mode == "easycolab_cloud" and comfy_ok:
        lora4_exists = cc.has_model("lora", "4step", cfg=cfg)
        has_h3_image = cc.has_model("unet", "minimax_h3_image", cfg=cfg)
    else:
        comfy_root = Path(cfg.get("comfy_root") or "")
        lora4_exists = (comfy_root / "models" / "loras" / cfg.get("lora_4step", "")).is_file() if comfy_root.is_dir() else False
        has_h3_image = any((comfy_root / "models" / "diffusion_models").glob("*minimax_h3_image*")) if (comfy_root / "models" / "diffusion_models").is_dir() else False
    _MODEL_PROBE_CACHE[cache_key] = (now, lora4_exists, has_h3_image)
    return lora4_exists, has_h3_image


def _compute_recommended_defaults(mode: str, gpu: dict, comfy_ok: bool, has_h3_image: bool) -> dict:
    """Compute hardware- and model-aware maxed-out defaults for the workbench."""
    vram_gb = float(gpu.get("vram_total") or 0) / 1024.0
    gpu_name = str(gpu.get("name") or "")
    kf_engine = "MiniMax-H3-Image 4MP (2688×1504)" if has_h3_image else "Ref2VA 高清关键帧"

    if mode == "easycolab_cloud":
        if vram_gb >= 38.0 or any(k in gpu_name.upper() for k in ("A100", "H100", "G4", "L40", "A6000")):
            return {
                "profile_id": "cloud_flagship",
                "profile_label": f"云端旗舰显存满血拉满 ({gpu_name or 'A100/G4'})",
                "kf_engine": kf_engine,
                "res_mode": "cloud_max",
                "steps": 24,
                "motion_strength": "realistic",
                "shift_video": 12.0,
                "crf": 13,
                "use_sol": False,
                "disable_turbo_lora": True,
                "face_crop_anchor": True,
                "auto_web_refs": False,
                "auto_enhance_oneclick": True,
                "enable_sfx": True,
            }
        return {
            "profile_id": "cloud_l4_max",
            "profile_label": f"云端 {gpu_name or 'L4'} 高精满配 (4MP关键帧 + 1344×768 12步+sol加速)",
            "kf_engine": kf_engine,
            "res_mode": "cloud_max",
            "steps": 12,
            "motion_strength": "realistic",
            "shift_video": 12.0,
            "crf": 13,
            "use_sol": True,
            "disable_turbo_lora": True,
            "face_crop_anchor": True,
            "auto_web_refs": False,
            "auto_enhance_oneclick": True,
            "enable_sfx": True,
        }

    if vram_gb >= 15.0:
        return {
            "profile_id": "local_high_vram",
            "profile_label": f"本机大显存高清满配 ({gpu_name or f'{vram_gb:.0f}G'})",
            "kf_engine": kf_engine,
            "res_mode": "cloud_720p",
            "steps": 12,
            "motion_strength": "realistic",
            "shift_video": 12.0,
            "crf": 14,
            "use_sol": True,
            "disable_turbo_lora": False,
            "face_crop_anchor": True,
            "auto_web_refs": False,
            "auto_enhance_oneclick": True,
            "enable_sfx": True,
        }

    return {
        "profile_id": "local_8g_balanced",
        "profile_label": f"本机轻量显存极限稳态 ({gpu_name or '8G GPU'})",
        "kf_engine": kf_engine,
        "res_mode": "smart",
        "steps": 8,
        "motion_strength": "realistic",
        "shift_video": 12.0,
        "crf": 15,
        "use_sol": True,
        "disable_turbo_lora": False,
        "face_crop_anchor": True,
        "auto_web_refs": False,
        "auto_enhance_oneclick": True,
        "enable_sfx": True,
    }


def _attach_web_refs_if_enabled(proj_dir: Path, meta: dict, shots: list[dict], force: bool = False, custom_queries: list[str] | None = None) -> list[dict]:
    """Fetch real-world open-license reference photographs ONLY when explicitly enabled; otherwise strip stale web_ref_*.jpg."""
    params = meta.get("params") or {}
    if not force and not bool(params.get("auto_web_refs", False)):
        for s in shots:
            if not s.get("kf_direct"):
                s["kf_refs"] = [r for r in (s.get("kf_refs") or ["main.png"]) if not str(r).startswith("web_ref_")] or ["main.png"]
        return []
    vb = meta.get("visual_bible") or {}
    queries = list(custom_queries or vb.get("ref_search_queries") or [])
    if not queries:
        seed_en = str(vb.get("setting_environment_lock") or meta.get("scene_look") or "").strip()
        if seed_en:
            words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", seed_en)
            if words:
                queries = [" ".join(words[:6])]
    if not queries:
        return []
    try:
        refs = rr.fetch_real_references(proj_dir, queries, max_refs=2)
    except Exception as e:
        print(f"[WebRefs] Fetch failed safely: {e}", flush=True)
        return []
    if not refs:
        return []
    meta["web_refs"] = refs
    primary = refs[0]["filename"]
    for s in shots:
        if s.get("kf_direct"):
            continue
        cur = [r for r in (s.get("kf_refs") or ["main.png"]) if not str(r).startswith("web_ref_")]
        if not cur:
            cur = ["main.png"]
        if primary not in cur:
            cur.append(primary)
        s["kf_refs"] = cur
    return refs


@app.route("/api/health")
def api_health():
    cfg = load_cfg()
    mode = cfg.get("compute_mode", "easycolab_cloud")
    ec_summary = {}
    if mode == "easycolab_cloud" and (cfg.get("easycolab") or {}).get("auto_sync", True):
        prev_comfy = (cfg.get("easycolab") or {}).get("comfy_url", "")
        prev_srv = (cfg.get("easycolab") or {}).get("server_url", "")
        cfg, ec_summary = cc.sync_easycolab_into_cfg(cfg, timeout=6.0)
        if (
            (cfg.get("easycolab") or {}).get("comfy_url", "") != prev_comfy
            or (cfg.get("easycolab") or {}).get("server_url", "") != prev_srv
        ):
            save_cfg(cfg)

    comfy_ok = False
    q_run, q_pend = 0, 0
    client = cc.get_client(cfg)
    for t_out in (8, 6):
        try:
            q = client.request("/queue", timeout=t_out)
            comfy_ok = True
            q_run = len(q.get("queue_running", []))
            q_pend = len(q.get("queue_pending", []))
            break
        except Exception:
            pass
    if (
        not comfy_ok
        and mode == "easycolab_cloud"
        and ec_summary.get("server_online")
        and ec_summary.get("comfy_running")
        and (cfg.get("easycolab") or {}).get("comfy_url")
    ):
        comfy_ok = True
        q_run = int(ec_summary.get("comfy_queue_running") or 0)
        q_pend = int(ec_summary.get("comfy_queue_pending") or 0)

    gpu = {"name": "GPU", "util": 0, "vram_used": 0, "vram_total": 0, "temp": 0, "cloud": mode == "easycolab_cloud"}
    if mode == "easycolab_cloud":
        if ec_summary.get("server_online"):
            gpu = {
                "name": ec_summary.get("gpu_name") or "Colab Cloud GPU",
                "util": 100 if (q_run > 0 or ec_summary.get("comfy_queue_running", 0) > 0) else 0,
                "vram_used": round(float(ec_summary.get("vram_used_gb") or 0.0) * 1024),
                "vram_total": round(float(ec_summary.get("vram_total_gb") or 0.0) * 1024),
                "temp": 0,
                "cloud": True,
            }
        else:
            gpu = {"name": "EasyColab 未连接", "util": 0, "vram_used": 0, "vram_total": 0, "temp": 0, "cloud": True}
    else:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
                text=True, timeout=3,
            ).strip().splitlines()[0]
            parts = [x.strip() for x in out.split(",")]
            gpu = {"name": parts[0], "util": int(parts[1]), "vram_used": int(parts[2]), "vram_total": int(parts[3]), "temp": int(parts[4]), "cloud": False}
        except Exception:
            pass

    lora4_exists, has_h3_image = _probe_comfy_capabilities(cfg, mode, comfy_ok)
    recommended_defaults = _compute_recommended_defaults(mode, gpu, comfy_ok, has_h3_image)

    llm_models = pe.list_ollama_models(cfg)
    has_api = bool(cfg.get("llm", {}).get("openai_base_url") and (cfg.get("llm", {}).get("openai_api_key") or os.environ.get("OPENAI_API_KEY")))
    qwen_cloud_loaded = bool(ec_summary.get("qwen_loaded"))
    llm_backend = cfg.get("llm", {}).get("backend", "auto")
    if mode == "easycolab_cloud" and has_api and llm_backend != "ollama":
        model_lbl = cfg.get("llm", {}).get("openai_model", "Qwen/Qwen3.8-27B")
        llm_active = f"cloud:{model_lbl}" if qwen_cloud_loaded else f"cloud:{model_lbl}(自动唤醒)"
    elif has_api and (qwen_cloud_loaded or llm_backend == "openai_compat" or not llm_models):
        llm_active = f"api:{cfg.get('llm', {}).get('openai_model', 'api')}"
    elif llm_models:
        llm_active = f"ollama:{llm_models[0]}"
    elif has_api:
        llm_active = f"api:{cfg.get('llm', {}).get('openai_model', 'api')}"
    else:
        llm_active = "offline"

    return jsonify({
        "compute_mode": mode,
        "easycolab_connected": bool(ec_summary.get("server_online")),
        "easycolab_settings_found": bool(ec_summary.get("easycolab_settings_found")),
        "cloud_comfy_url": cc.normalize_url((cfg.get("easycolab") or {}).get("comfy_url") or ""),
        "qwen_cloud_loaded": qwen_cloud_loaded,
        "comfy_ok": comfy_ok,
        "queue_running": q_run,
        "queue_pending": q_pend,
        "gpu": gpu,
        "lora4_available": lora4_exists,
        "has_h3_image": has_h3_image,
        "recommended_defaults": recommended_defaults,
        "llm_ok": bool(llm_models or has_api),
        "llm_active": llm_active,
        "llm_models": llm_models,
        "style_presets": list(pe.STYLE_PRESETS.keys()),
        "sfx_catalog": {k: v[0] for k, v in pe.SFX_CATALOG.items()},
    })


def is_comfy_online(cfg: dict) -> bool:
    try:
        cc.get_client(cfg).request("/queue", timeout=3)
        return True
    except Exception:
        return False


def ensure_comfy_started(cfg: dict) -> bool:
    if is_comfy_online(cfg):
        return True
    if cfg.get("compute_mode") == "easycolab_cloud":
        ok, _ = cc.start_easycolab_comfyui(cfg)
        return ok
    ps1 = Path(cfg["comfy_root"]) / "StartComfy.ps1"
    if not ps1.is_file():
        return False
    subprocess.Popen(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1), "-NoBrowser"],
        cwd=str(ps1.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return True


@app.route("/api/easycolab/sync", methods=["POST"])
def api_easycolab_sync():
    cfg = load_cfg()
    cfg, summary = cc.sync_easycolab_into_cfg(cfg, timeout=5)
    save_cfg(cfg)
    return jsonify({"ok": True, **summary})


@app.route("/api/easycolab/start_comfy", methods=["POST"])
def api_easycolab_start_comfy():
    cfg = load_cfg()
    cfg, _ = cc.sync_easycolab_into_cfg(cfg, timeout=4)
    ok, msg = cc.start_easycolab_comfyui(cfg)
    cfg, summary = cc.sync_easycolab_into_cfg(cfg, timeout=4)
    save_cfg(cfg)
    return jsonify({"ok": ok, "msg": msg, **summary})


@app.route("/api/comfy/start", methods=["POST"])
def api_comfy_start():
    cfg = load_cfg()
    if is_comfy_online(cfg):
        label = "云端 ComfyUI" if cfg.get("compute_mode") == "easycolab_cloud" else "ComfyUI 8188"
        return jsonify({"ok": True, "msg": f"{label} 已在线"})
    if cfg.get("compute_mode") == "easycolab_cloud":
        ok, msg = cc.start_easycolab_comfyui(cfg)
        save_cfg(cfg)
        return jsonify({"ok": ok, "msg": msg})
    if ensure_comfy_started(cfg):
        return jsonify({"ok": True, "msg": "正在后台拉起 ComfyUI 8188，请稍候约 10-20 秒..."})
    return jsonify({"ok": False, "msg": "未找到 StartComfy.ps1"}), 404


@app.route("/api/comfy/free", methods=["POST"])
def api_comfy_free():
    cfg = load_cfg()
    try:
        cc.get_client(cfg).free_vram()
        return jsonify({"ok": True, "msg": "已卸载 ComfyUI 模型并释放显存与内存"})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    cfg = load_cfg()
    if request.method == "GET":
        ec = cfg.get("easycolab") or {}
        llm = cfg.get("llm") or {}
        return jsonify({
            "compute_mode": cfg.get("compute_mode", "easycolab_cloud"),
            "default_steps": cfg.get("default_steps", 20),
            "easycolab": {
                "auto_sync": bool(ec.get("auto_sync", True)),
                "server_url": ec.get("server_url", ""),
                "comfy_url": ec.get("comfy_url", ""),
                "comfy_username": ec.get("comfy_username", "easycolab"),
                "preferred_gpu": ec.get("preferred_gpu", "G4"),
                "has_comfy_password": bool(ec.get("comfy_password")),
                "has_api_key": bool(ec.get("api_key")),
            },
            "llm": {
                "backend": llm.get("backend", "auto"),
                "ollama_url": llm.get("ollama_url", "http://127.0.0.1:11434/api/chat"),
                "ollama_model": llm.get("ollama_model", "qwen3.5:4b"),
                "openai_base_url": llm.get("openai_base_url", ""),
                "openai_model": llm.get("openai_model", "Qwen/Qwen3.8-27B"),
                "has_api_key": bool(llm.get("openai_api_key") or os.environ.get("OPENAI_API_KEY")),
            },
        })
    body = request.get_json(force=True)
    if body.get("compute_mode") in ("easycolab_cloud", "local"):
        cfg["compute_mode"] = body["compute_mode"]
    if "default_steps" in body:
        cfg["default_steps"] = int(body["default_steps"])
    if isinstance(body.get("easycolab"), dict):
        ec_in = body["easycolab"]
        ec = cfg.setdefault("easycolab", {})
        if "auto_sync" in ec_in:
            ec["auto_sync"] = bool(ec_in["auto_sync"])
        for k in ("server_url", "comfy_url", "comfy_username", "preferred_gpu"):
            if k in ec_in:
                val = str(ec_in[k]).strip()
                ec[k] = val.rstrip("/") if k.endswith("_url") else val
        if ec_in.get("comfy_password"):
            ec["comfy_password"] = str(ec_in["comfy_password"]).strip()
        if ec_in.get("api_key"):
            ec["api_key"] = str(ec_in["api_key"]).strip()
        if cfg.get("compute_mode") == "easycolab_cloud" and ec.get("comfy_url"):
            cfg["comfy_url"] = ec["comfy_url"]
    if cfg.get("compute_mode") == "local":
        cfg["comfy_url"] = "http://127.0.0.1:8188"
    llm = cfg.setdefault("llm", {})
    for k in ("backend", "ollama_url", "ollama_model", "openai_base_url", "openai_model"):
        if k in body.get("llm", {}):
            llm[k] = str(body["llm"][k]).strip()
    if body.get("llm", {}).get("openai_api_key"):
        llm["openai_api_key"] = str(body["llm"]["openai_api_key"]).strip()
    save_cfg(cfg)
    return jsonify({"ok": True})


@app.route("/api/projects")
def api_projects():
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    items = []
    for d in sorted(PROJECTS_ROOT.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if d.is_dir():
            meta = {}
            mp = d / "project_meta.json"
            if mp.is_file():
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    pass
            running, pid = is_proc_running(d.name)
            items.append({
                "name": d.name,
                "title": meta.get("title", d.name),
                "running": running,
                "pid": pid,
            })
    return jsonify({"projects": items})


@app.route("/api/projects/<proj>")
def api_project_detail(proj):
    d = get_proj_dir(proj)
    meta = json.loads((d / "project_meta.json").read_text(encoding="utf-8")) if (d / "project_meta.json").is_file() else {
        "title": d.name,
        "subtitle": "H3 Studio · AI 短片工坊",
        "style_preset": "都市写实微电影",
        "style": "",
        "target_duration": 60,
        "speaker": "林川",
        "character_dna": "二十八岁普通中国青年演员现场同期声，普通话自然松弛带生活气，绝不播音腔。",
        "character_look": "",
        "scene_look": "",
        "image_requirements": "",
        "story": "",
    }
    sb = json.loads((d / "storyboard.json").read_text(encoding="utf-8")) if (d / "storyboard.json").is_file() else []
    annotations = json.loads((d / "annotations.json").read_text(encoding="utf-8")) if (d / "annotations.json").is_file() else []
    voices = {}
    vp = d / "voices" / "selected" / "selected_voices.json"
    if vp.is_file():
        voices = json.loads(vp.read_text(encoding="utf-8"))

    anchors = [p.name for p in sorted((d / "anchors").glob("*")) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    kf_map = {}
    if (d / "keyframes").is_dir():
        for p in (d / "keyframes").glob("*_first.png"):
            kf_map[p.name.replace("_first.png", "")] = f"/media/{d.name}/keyframes/{p.name}?t={int(p.stat().st_mtime)}"
    shot_map = {}
    if (d / "shots").is_dir():
        for p in (d / "shots").glob("*.mp4"):
            shot_map[p.stem] = f"/media/{d.name}/shots/{p.name}?t={int(p.stat().st_mtime)}"
    voice_urls = {}
    for sid, v in voices.items():
        if v and v.get("file") and Path(v["file"]).is_file():
            fn = Path(v["file"]).name
            voice_urls[sid] = {"url": f"/media/{d.name}/voices/selected/{fn}?t={int(Path(v['file']).stat().st_mtime)}", "duration": v.get("duration", 0)}

    final_mp4s = sorted(d.glob("*_成片.mp4"), key=lambda x: x.stat().st_mtime, reverse=True)
    final_video = None
    if final_mp4s:
        f = final_mp4s[0]
        final_video = {"name": f.name, "size_mb": round(f.stat().st_size / 1024**2, 2), "url": f"/media/{d.name}/{f.name}?t={int(f.stat().st_mtime)}"}

    status = json.loads((d / "logs" / "status.json").read_text(encoding="utf-8")) if (d / "logs" / "status.json").is_file() else {}
    running, pid = is_proc_running(d.name)
    return jsonify({
        "name": d.name,
        "meta": meta,
        "annotations": annotations,
        "storyboard": sb,
        "anchors": [{"name": a, "url": f"/media/{d.name}/anchors/{a}?t={int((d/'anchors'/a).stat().st_mtime)}"} for a in anchors],
        "keyframes": kf_map,
        "shots": shot_map,
        "voices": voice_urls,
        "final_video": final_video,
        "status": status,
        "running": running,
        "pid": pid,
    })


@app.route("/api/projects/<proj>/upload_anchor", methods=["POST"])
def api_upload_anchor(proj):
    d = get_proj_dir(proj)
    if "file" not in request.files:
        return jsonify({"ok": False, "msg": "未收到图片文件"}), 400
    f = request.files["file"]
    role = request.form.get("role", "main")
    if role == "main":
        out = d / "anchors" / "main.png"
    else:
        stem = re.sub(r"[^\w\-]+", "_", Path(f.filename or "ref").stem) or "ref"
        out = d / "anchors" / f"{stem}.png"
    im = Image.open(f.stream).convert("RGB")
    im.save(out)
    return jsonify({"ok": True, "name": out.name, "url": f"/media/{d.name}/anchors/{out.name}?t={int(out.stat().st_mtime)}"})


@app.route("/api/projects/<proj>/anchor/<filename>", methods=["DELETE"])
def api_delete_anchor(proj, filename):
    d = get_proj_dir(proj)
    fname = Path(filename).name
    target = (d / "anchors" / fname)
    target.unlink(missing_ok=True)
    # Also remove deleted anchor from any shot's kf_refs in storyboard.json cleanly
    sb_path = d / "storyboard.json"
    if sb_path.is_file():
        try:
            sb = json.loads(sb_path.read_text(encoding="utf-8"))
            changed = False
            for s in sb:
                if fname in (s.get("kf_refs") or []):
                    s["kf_refs"] = [r for r in s["kf_refs"] if r != fname] or ["main.png"]
                    changed = True
            if changed:
                sb_path.write_text(json.dumps(sb, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return jsonify({"ok": True})


@app.route("/api/projects/<proj>/analyze_prompt", methods=["POST"])
def api_analyze_prompt(proj):
    d = get_proj_dir(proj)
    body = request.get_json(force=True)
    meta = {
        "title": (body.get("title") or d.name).strip(),
        "subtitle": (body.get("subtitle") or "LOCAL FL2VA STUDIO").strip(),
        "style_preset": body.get("style_preset") or "超写实纪录电影",
        "style": (body.get("style") or "").strip(),
        "target_duration": int(body.get("target_duration") or 60),
        "speaker": (body.get("speaker") or "主角").strip(),
        "character_dna": (body.get("character_dna") or "二十八岁普通中国青年演员现场同期声，普通话自然松弛，绝不播音腔。").strip(),
        "character_look": (body.get("character_look") or "").strip(),
        "scene_look": (body.get("scene_look") or "").strip(),
        "image_requirements": (body.get("image_requirements") or "").strip(),
        "story": (body.get("story") or "").strip(),
        "params": body.get("params") or {},
    }
    segments, backend_used = pe.analyze_raw_prompt(meta)
    (d / "project_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "annotations.json").write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    return jsonify({"ok": True, "backend": backend_used, "annotations": segments, "meta": meta})


@app.route("/api/projects/<proj>/build_smart_storyboard", methods=["POST"])
def api_build_smart_storyboard(proj):
    d = get_proj_dir(proj)
    body = request.get_json(force=True)
    saved_meta = json.loads((d / "project_meta.json").read_text(encoding="utf-8")) if (d / "project_meta.json").is_file() else {}
    in_meta = body.get("meta") or {}
    meta = {
        "title": d.name,
        "subtitle": "LOCAL FL2VA STUDIO",
        "style_preset": "都市写实微电影",
        "style": "",
        "target_duration": 60,
        "speaker": "主角",
        "character_dna": "二十八岁普通中国青年演员现场同期声，普通话自然松弛，绝不播音腔。",
        "character_look": "",
        "scene_look": "",
        "image_requirements": "",
        "story": "",
        "params": {},
        **saved_meta,
        **in_meta,
    }
    segments = body.get("annotations") or body.get("segments") or []
    (d / "annotations.json").write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    shots, backend_used = pe.build_smart_storyboard_from_annotations(meta, segments)
    web_refs = _attach_web_refs_if_enabled(d, meta, shots)
    meta["enhance_fingerprint"] = pp.compute_enhance_fingerprint(meta, segments, shots)
    (d / "project_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "storyboard.json").write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
    ps.write_markdown_script(d, meta, shots, backend_used)
    return jsonify({"ok": True, "backend": backend_used, "storyboard": shots, "meta": meta, "web_refs": web_refs})


@app.route("/api/projects/<proj>/magic_plan", methods=["POST"])
def api_magic_plan(proj):
    d = get_proj_dir(proj)
    body = request.get_json(force=True)
    params = body.get("params") or {}
    pace = float(params.get("shot_pace", 5.0))
    meta = {
        "title": (body.get("title") or d.name).strip(),
        "subtitle": (body.get("subtitle") or "LOCAL FL2VA STUDIO").strip(),
        "style_preset": body.get("style_preset") or "超写实纪录电影",
        "style": (body.get("style") or "").strip(),
        "target_duration": int(body.get("target_duration") or 60),
        "speaker": (body.get("speaker") or "主角").strip(),
        "character_dna": (body.get("character_dna") or "二十八岁普通中国青年演员现场同期声，普通话自然松弛，绝不播音腔。").strip(),
        "character_look": (body.get("character_look") or "").strip(),
        "scene_look": (body.get("scene_look") or "").strip(),
        "image_requirements": (body.get("image_requirements") or "").strip(),
        "story": (body.get("story") or "").strip(),
        "params": params,
    }
    # Apply pace to target_duration calculation
    meta_calc = dict(meta)
    if pace > 0 and pace != 5.0:
        meta_calc["target_duration"] = max(15, round(meta["target_duration"] * (5.0 / pace)))
    shots, backend_used = pe.magic_generate_storyboard(meta_calc)
    # Apply resolution mode override cleanly
    res_mode = params.get("res_mode", "cloud_max")
    if res_mode == "cloud_max":
        for s in shots:
            s["size"] = [1344, 768]
    elif res_mode == "cloud_720p":
        for s in shots:
            s["size"] = [1280, 720]
    elif res_mode == "all_1024":
        for s in shots:
            s["size"] = [1024, 576]
    elif res_mode == "all_1152":
        for s in shots:
            s["size"] = [1152, 640]
    web_refs = _attach_web_refs_if_enabled(d, meta, shots)
    (d / "project_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "storyboard.json").write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
    ps.write_markdown_script(d, meta, shots, backend_used)
    return jsonify({"ok": True, "backend": backend_used, "storyboard": shots, "meta": meta, "web_refs": web_refs})


def _load_directives(d: Path) -> list[str]:
    ap = d / "annotations.json"
    if not ap.is_file():
        return []
    try:
        segs = json.loads(ap.read_text(encoding="utf-8"))
        return [str(s.get("text", "")).strip() for s in segs if s.get("type") == "DIRECTIVE" and str(s.get("text", "")).strip()]
    except Exception:
        return []


@app.route("/api/projects/<proj>/expand_shot", methods=["POST"])
def api_expand_shot(proj):
    d = get_proj_dir(proj)
    body = request.get_json(force=True)
    meta = json.loads((d / "project_meta.json").read_text(encoding="utf-8")) if (d / "project_meta.json").is_file() else {}
    meta["_directives"] = _load_directives(d)
    all_shots = body.get("storyboard") or (json.loads((d / "storyboard.json").read_text(encoding="utf-8")) if (d / "storyboard.json").is_file() else [])
    expanded, backend = pe.expand_single_shot(body["shot"], meta, all_shots)
    return jsonify({"ok": True, "shot": expanded, "backend": backend})


@app.route("/api/projects/<proj>/enhance_all_prompts", methods=["POST"])
def api_enhance_all_prompts(proj):
    d = get_proj_dir(proj)
    body = request.get_json(force=True)
    saved_meta = json.loads((d / "project_meta.json").read_text(encoding="utf-8")) if (d / "project_meta.json").is_file() else {}
    meta = {**saved_meta, **(body.get("meta") or {})}
    meta["_directives"] = _load_directives(d)
    segments = json.loads((d / "annotations.json").read_text(encoding="utf-8")) if (d / "annotations.json").is_file() else []
    all_shots = body.get("storyboard") or (json.loads((d / "storyboard.json").read_text(encoding="utf-8")) if (d / "storyboard.json").is_file() else [])
    if not all_shots:
        return jsonify({"ok": False, "msg": "当前没有分镜可增强"}), 400
    try:
        enhanced, backend = pe.enhance_all_shots_exhaustive(meta, all_shots, segments)
        web_refs = _attach_web_refs_if_enabled(d, meta, enhanced)
        meta.pop("_directives", None)
        meta["enhance_fingerprint"] = pp.compute_enhance_fingerprint(meta, segments, enhanced)
        (d / "project_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        (d / "storyboard.json").write_text(json.dumps(enhanced, ensure_ascii=False, indent=2), encoding="utf-8")
        ps.write_markdown_script(d, meta, enhanced, backend)
        return jsonify({"ok": True, "storyboard": enhanced, "meta": meta, "backend": backend, "web_refs": web_refs})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500


@app.route("/api/projects/<proj>/fetch_web_refs", methods=["POST"])
def api_fetch_web_refs(proj):
    d = get_proj_dir(proj)
    body = request.get_json(silent=True) or {}
    saved_meta = json.loads((d / "project_meta.json").read_text(encoding="utf-8")) if (d / "project_meta.json").is_file() else {}
    meta = {**saved_meta, **(body.get("meta") or {})}
    shots = body.get("storyboard") or (json.loads((d / "storyboard.json").read_text(encoding="utf-8")) if (d / "storyboard.json").is_file() else [])
    custom_q = body.get("queries")
    if isinstance(custom_q, str) and custom_q.strip():
        custom_q = [x.strip() for x in re.split(r"[;,\n]+", custom_q) if x.strip()]
    if not custom_q and not ((meta.get("visual_bible") or {}).get("ref_search_queries")):
        # Ask LLM to synthesize real-world photographic reference queries from story/scene
        style_key = meta.get("style_preset", "超写实纪录电影")
        style_en = pe.STYLE_PRESETS.get(style_key, pe.STYLE_PRESETS["超写实纪录电影"])["en"]
        seed = [{"type": "SCENE", "text": meta.get("scene_look") or meta.get("story") or meta.get("title") or "cinematic scene"}]
        vb = pe.extract_visual_bible(load_cfg(), meta, seed, meta.get("style") or "", style_key, style_en)
        meta["visual_bible"] = vb
    refs = _attach_web_refs_if_enabled(d, meta, shots, force=True, custom_queries=custom_q if isinstance(custom_q, list) else None)
    (d / "project_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if shots:
        (d / "storyboard.json").write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
    return jsonify({"ok": True, "web_refs": refs, "storyboard": shots, "meta": meta})


@app.route("/api/projects/<proj>/ai_add_shot", methods=["POST"])
def api_ai_add_shot(proj):
    d = get_proj_dir(proj)
    body = request.get_json(force=True)
    meta = body.get("meta") or (json.loads((d / "project_meta.json").read_text(encoding="utf-8")) if (d / "project_meta.json").is_file() else {})
    meta = dict(meta)
    meta["_directives"] = _load_directives(d)
    all_shots = body.get("storyboard") or []
    hint = (body.get("hint") or "").strip()
    try:
        new_shot, backend = pe.generate_next_shot(meta, all_shots, hint)
        return jsonify({"ok": True, "shot": new_shot, "backend": backend})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500


@app.route("/api/projects/<proj>/save_storyboard", methods=["POST"])
def api_save_storyboard(proj):
    d = get_proj_dir(proj)
    body = request.get_json(force=True)
    meta = body.get("meta")
    shots = body.get("storyboard", [])
    if meta:
        (d / "project_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "storyboard.json").write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
    if meta:
        ps.write_markdown_script(d, meta, shots, "manual_edited")
    return jsonify({"ok": True, "count": len(shots)})


@app.route("/api/projects/<proj>/run", methods=["POST"])
def api_run(proj):
    d = get_proj_dir(proj)
    running, pid = is_proc_running(d.name)
    if running:
        return jsonify({"ok": False, "msg": f"该项目正在后台运行中 (PID={pid})，请等待或先停止。"}), 409

    cfg = load_cfg()
    body = request.get_json(force=True)
    stage = body.get("stage", "all")
    default_steps = cfg.get("default_steps", 20 if cfg.get("compute_mode") == "easycolab_cloud" else 8)
    steps = int(body.get("steps") or default_steps)
    force = bool(body.get("force", False))
    only_shot = body.get("only_shot")

    log_dir = d / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    run_log = log_dir / "web_run.log"
    extra_only = ["--only-shot", str(only_shot)] if only_shot else []

    if stage == "all":
        runner_code = (
            f"import subprocess\n"
            f"py_sys = {sys_py!r}\n"
            f"py_vo = {voice_py!r}\n"
            f"root = {str(STUDIO_ROOT)!r}\n"
            f"pdir = {str(d)!r}\n"
            f"force = ['--force'] if {force!r} else []\n"
            f"subprocess.run([py_sys, '-u', root + '/pipeline_prepare.py', '--project-dir', pdir, *force], check=True)\n"
            f"subprocess.run([py_vo, '-u', root + '/pipeline_voices.py', '--project-dir', pdir, *force], check=True)\n"
            f"subprocess.run([py_sys, '-u', root + '/pipeline_keyframes.py', '--project-dir', pdir, *force], check=True)\n"
            f"subprocess.run([py_sys, '-u', root + '/pipeline_render_master.py', '--project-dir', pdir, '--steps', str({steps}), *force], check=True)\n"
        )
        cmd = [sys_py, "-u", "-c", runner_code]
    elif stage == "voices":
        cmd = [voice_py, "-u", str(STUDIO_ROOT / "pipeline_voices.py"), "--project-dir", str(d), *extra_only] + (["--force"] if force else [])
    elif stage == "keyframes":
        cmd = [sys_py, "-u", str(STUDIO_ROOT / "pipeline_keyframes.py"), "--project-dir", str(d)] + (["--force"] if force else [])
    elif stage == "render":
        cmd = [sys_py, "-u", str(STUDIO_ROOT / "pipeline_render_master.py"), "--project-dir", str(d), "--steps", str(steps), *extra_only] + (["--force"] if force else [])
    elif stage == "master":
        cmd = [sys_py, "-u", str(STUDIO_ROOT / "pipeline_render_master.py"), "--project-dir", str(d), "--steps", str(steps), "--master-only"]
    else:
        return jsonify({"ok": False, "msg": f"未知阶段: {stage}"}), 400

    # For stage=="all", pipeline_prepare.py uses cloud LLM first and then cleanly unloads it before media generation!
    if stage in ("voices", "keyframes", "render"):
        pe.unload_ollama(cfg)
    if stage in ("keyframes", "render") and cfg.get("compute_mode") == "easycolab_cloud":
        cc.unload_easycolab_models(cfg)
    if stage in ("all", "keyframes", "render") and not is_comfy_online(cfg):
        ensure_comfy_started(cfg)

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    f_log = run_log.open("w", encoding="utf-8")
    f_log.write(f"=== [WEB LAUNCH] stage={stage} steps={steps} force={force} ===\n")
    f_log.flush()
    p = subprocess.Popen(cmd, cwd=str(STUDIO_ROOT), stdout=f_log, stderr=subprocess.STDOUT, env=env)
    ACTIVE_PROCS[d.name] = p
    return jsonify({"ok": True, "pid": p.pid, "stage": stage})


@app.route("/api/projects/<proj>/stop", methods=["POST"])
def api_stop(proj):
    d = get_proj_dir(proj)
    _stop_project_proc(d)
    return jsonify({"ok": True})


def _stop_project_proc(d: Path):
    p = ACTIVE_PROCS.get(d.name)
    if p and p.poll() is None:
        try:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        except Exception:
            p.terminate()
    ACTIVE_PROCS.pop(d.name, None)
    lock = d / "logs" / "batch.lock"
    if lock.is_file():
        try:
            pid = int(json.loads(lock.read_text(encoding="utf-8")).get("pid", 0))
            if pid > 0:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        except Exception:
            pass
        lock.unlink(missing_ok=True)


@app.route("/api/projects/<proj>/reset", methods=["POST"])
def api_reset_project(proj):
    d = get_proj_dir(proj)
    body = request.get_json(silent=True) or {}
    mode = (body.get("mode") or "keep_prompt").strip()
    _stop_project_proc(d)

    # Remove generated media, logs, and mastered outputs
    for sub in ("voices", "keyframes", "shots", "logs"):
        shutil.rmtree(d / sub, ignore_errors=True)
        (d / sub).mkdir(parents=True, exist_ok=True)
    for pat in ("*_成片.mp4", "*_剧本分镜.md", "*.ass"):
        for f in d.glob(pat):
            f.unlink(missing_ok=True)

    if mode in ("keep_prompt", "full"):
        (d / "annotations.json").unlink(missing_ok=True)
        (d / "storyboard.json").unlink(missing_ok=True)

    if mode == "full":
        shutil.rmtree(d / "anchors", ignore_errors=True)
        (d / "anchors").mkdir(parents=True, exist_ok=True)
        meta_p = d / "project_meta.json"
        if meta_p.is_file():
            try:
                old = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                old = {}
            old.update({
                "title": d.name,
                "story": "",
                "style": "",
                "character_look": "",
                "scene_look": "",
                "image_requirements": "",
            })
            meta_p.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")

    return jsonify({"ok": True, "mode": mode})


@app.route("/api/projects/<proj>/logs")
def api_logs(proj):
    d = get_proj_dir(proj)
    lines = []
    for lf in (d / "logs" / "web_run.log", d / "logs" / "batch.log"):
        if lf.is_file():
            txt = lf.read_text(encoding="utf-8", errors="replace").splitlines()
            lines.extend(txt[-40:])
    status = json.loads((d / "logs" / "status.json").read_text(encoding="utf-8")) if (d / "logs" / "status.json").is_file() else {}
    running, pid = is_proc_running(d.name)
    return jsonify({"running": running, "pid": pid, "status": status, "lines": lines[-60:]})


@app.route("/api/projects/<proj>/open_folder", methods=["POST"])
def api_open_folder(proj):
    d = get_proj_dir(proj)
    subprocess.Popen(["explorer", str(d)])
    return jsonify({"ok": True})


@app.route("/media/<proj>/<path:subpath>")
def serve_media(proj, subpath):
    d = get_proj_dir(proj)
    return send_from_directory(str(d), subpath, conditional=True)


if __name__ == "__main__":
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    print("✦ H3 Studio · AI 短片工坊已启动 -> http://127.0.0.1:7868", flush=True)
    app.run(host="127.0.0.1", port=7868, debug=False, threaded=True)
