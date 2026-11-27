"""Stage 0 (One-Click Auto-Prepare): Semantic Analysis + Smart Storyboard + Visual Bible
+ User-Primary Prompt Enhancement + Face-Free Web References + Clean LLM VRAM Handoff.

Runs automatically at the start of 1-click production (`stage="all"`) so the user never has
to manually trigger semantic parsing, prompt enhancement, or real-reference retrieval first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDIO_ROOT))

import cloud_comfy as cc
import plan_script as ps
import prompt_expander as pe
import ref_retriever as rr

ENHANCE_SCHEMA_VERSION = "v5_literal_anchor_additive_h3"


def compute_enhance_fingerprint(meta: dict, annotations: list[dict], shots: list[dict]) -> str:
    """Hash all user-authored creative inputs so any edit triggers automatic re-enhancement."""
    params = meta.get("params") or {}
    payload = {
        "ver": ENHANCE_SCHEMA_VERSION,
        "title": meta.get("title", ""),
        "style_preset": meta.get("style_preset", ""),
        "style": meta.get("style", ""),
        "character_look": meta.get("character_look", ""),
        "scene_look": meta.get("scene_look", ""),
        "image_requirements": meta.get("image_requirements", ""),
        "story": meta.get("story", ""),
        "target_duration": meta.get("target_duration", 60),
        "duration_mode": params.get("duration_mode", "auto"),
        "res_mode": params.get("res_mode", "cloud_max"),
        "auto_web_refs": bool(params.get("auto_web_refs", False)),
        "annotations": annotations,
        "shot_ids": [s.get("shot_id") for s in shots],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _attach_web_refs(project_dir: Path, meta: dict, shots: list[dict]) -> list[dict]:
    params = meta.get("params") or {}
    if not bool(params.get("auto_web_refs", False)):
        # Strip any stale web_ref_*.jpg from kf_refs so irrelevant stock photos never pollute keyframes
        for s in shots:
            if not s.get("kf_direct"):
                s["kf_refs"] = [r for r in (s.get("kf_refs") or ["main.png"]) if not str(r).startswith("web_ref_")] or ["main.png"]
        return []
    vb = meta.get("visual_bible") or {}
    queries = list(vb.get("ref_search_queries") or [])
    if not queries:
        seed_en = str(vb.get("setting_environment_lock") or meta.get("scene_look") or "").strip()
        words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", seed_en)
        if words:
            queries = [" ".join(words[:6])]
    if not queries:
        return []
    try:
        refs = rr.fetch_real_references(project_dir, queries, max_refs=2)
    except Exception as exc:
        print(f"[Prepare] Web ref fetch skipped safely: {exc}", flush=True)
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


def run_prepare(project_dir: Path, force: bool = False):
    cfg = cc.load_cfg()
    meta_path = project_dir / "project_meta.json"
    ann_path = project_dir / "annotations.json"
    sb_path = project_dir / "storyboard.json"
    log_dir = project_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    st_file = log_dir / "status.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    annotations = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.is_file() else []
    shots = json.loads(sb_path.read_text(encoding="utf-8")) if sb_path.is_file() else []
    params = meta.get("params") or {}

    auto_enhance = params.get("auto_enhance_oneclick", True) is not False
    if not auto_enhance and shots:
        print("[Prepare] auto_enhance_oneclick=False and storyboard exists -> skipping auto-enhancement.", flush=True)
        pe.unload_ollama(cfg)
        if cfg.get("compute_mode") == "easycolab_cloud":
            cc.unload_easycolab_models(cfg)
        return

    cur_fp = compute_enhance_fingerprint(meta, annotations, shots)
    needs_build = not shots
    needs_enhance = bool(force or needs_build or meta.get("enhance_fingerprint") != cur_fp)

    st = {
        "stage": "prepare",
        "state": "running",
        "started_epoch": time.time(),
        "total_shots": len(shots) or 1,
        "done_shots": 0,
        "current_shot": "AI增强",
        "current_spec": "语义解析与提示词增强",
        "shot_states": {},
    }
    st_file.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

    if not needs_enhance:
        print("[Prepare] Storyboard & prompts already enhanced for current inputs (fingerprint match) -> proceeding directly.", flush=True)
    else:
        if cfg.get("compute_mode") == "easycolab_cloud":
            print("[Prepare] Ensuring cloud Qwen3.8-27B is loaded for automatic enhancement...", flush=True)
            ok_llm = cc.ensure_easycolab_llm_loaded(cfg, timeout=180)
            print(f"[Prepare] Cloud LLM ready={ok_llm}", flush=True)

        t0 = time.monotonic()
        if needs_build:
            if not annotations and (meta.get("story") or "").strip():
                print("[Prepare] Step 1/3: Running semantic prompt analysis...", flush=True)
                annotations, ann_backend = pe.analyze_raw_prompt(meta)
                ann_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[Prepare] Analyzed {len(annotations)} semantic segments ({ann_backend}).", flush=True)
            print("[Prepare] Step 2/3: Building smart storyboard + 10D visual bible (user-primary)...", flush=True)
            shots, backend = pe.build_smart_storyboard_from_annotations(meta, annotations)
        else:
            print(f"[Prepare] Running automatic user-primary prompt enhancement across {len(shots)} shots...", flush=True)
            directives = [str(s.get("text", "")).strip() for s in annotations if s.get("type") == "DIRECTIVE" and str(s.get("text", "")).strip()]
            meta["_directives"] = directives
            shots, backend = pe.enhance_all_shots_exhaustive(meta, shots, annotations)
            meta.pop("_directives", None)

        web_refs = _attach_web_refs(project_dir, meta, shots)
        meta["enhance_fingerprint"] = compute_enhance_fingerprint(meta, annotations, shots)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        sb_path.write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
        ps.write_markdown_script(project_dir, meta, shots, backend)
        print(
            f"[Prepare] DONE in {time.monotonic() - t0:.1f}s | shots={len(shots)} | backend={backend} | web_refs={len(web_refs)}",
            flush=True,
        )

    # Release LLM VRAM cleanly BEFORE downstream voices / 4MP keyframes / FL2VA render!
    print("[Prepare] Releasing LLM VRAM before ComfyUI media generation...", flush=True)
    pe.unload_ollama(cfg)
    if cfg.get("compute_mode") == "easycolab_cloud":
        unloaded = cc.unload_easycolab_models(cfg)
        if unloaded:
            print(f"[Prepare] Unloaded cloud LLM(s): {unloaded}", flush=True)

    st.update(state="stage_done", done_shots=len(shots), total_shots=len(shots) or 1, current_shot=None)
    st_file.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-dir", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run_prepare(args.project_dir, force=args.force)


if __name__ == "__main__":
    main()
