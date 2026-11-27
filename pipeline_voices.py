"""Stage 2: Automatic 1.0x Natural-Read Qwen3-TTS Voice Synthesis (skips model load instantly if project is pure visual/SFX!)."""

import argparse
import hashlib
import json
import math
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDIO_ROOT))
import cloud_comfy as cc
CFG = cc.load_cfg()

if CFG.get("minimax_site") and Path(CFG["minimax_site"]).exists() and CFG["minimax_site"] not in sys.path:
    sys.path.append(CFG["minimax_site"])

import numpy as np
import soundfile as sf


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_status(project_dir: Path, st: dict):
    log_dir = project_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    st["updated_at"] = now_str()
    tmp = log_dir / "status.json.tmp"
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(log_dir / "status.json")


def free_comfy_vram():
    if CFG.get("compute_mode") == "easycolab_cloud":
        return
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            f"{CFG['comfy_url']}/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        opener.open(req, timeout=5)
        print("[OK] Freed local ComfyUI VRAM before Qwen3-TTS.", flush=True)
    except Exception as e:
        print(f"[Note] ComfyUI free skipped: {e}", flush=True)


def prepare_natural(samples: np.ndarray, sr: int, pre_pad: float = 0.16, post_pad: float = 0.20) -> np.ndarray:
    wave = np.asarray(samples, dtype=np.float32).reshape(-1)
    block = max(1, sr // 50)
    n_blk = len(wave) // block
    if n_blk == 0:
        raise RuntimeError("Synthesized audio too short")
    vals = np.sqrt(np.mean(wave[: n_blk * block].reshape(-1, block) ** 2, axis=1))
    thresh = max(0.0020, float(vals.max()) * 0.020)
    audible = np.flatnonzero(vals > thresh)
    if not len(audible):
        raise RuntimeError("Synthesized audio is silent")
    start = max(0, audible[0] * block - int(sr * 0.10))
    end = min(len(wave), (audible[-1] + 1) * block + int(sr * 0.16))
    clean = np.pad(wave[start:end], (round(pre_pad * sr), round(post_pad * sr)))
    clean *= 0.82 / max(float(np.max(np.abs(clean))), 0.05)
    return clean


def snap_h3(sec: float) -> int:
    raw = max(73, int(math.ceil(sec * 24.0)))
    n = max(4, math.ceil((raw - 5) / 17))
    return min(158, 17 * n + 5)


def pick_best_take(takes: list[dict], text: str, is_vo: bool) -> dict:
    clean_len = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    ideal_dur = max(2.0, clean_len / 4.5 + 0.50)

    def score(tk):
        d = tk["duration"]
        pen = abs(d - ideal_dur)
        if not is_vo and d > 6.30:
            pen += (d - 6.30) * 10.0
        if d < max(1.4, clean_len / 7.2):
            pen += 5.0
        return pen

    return min(takes, key=score)


def run_voices(project_dir: Path, force: bool = False, only_shot: str | None = None):
    meta = json.loads((project_dir / "project_meta.json").read_text(encoding="utf-8"))
    storyboard = json.loads((project_dir / "storyboard.json").read_text(encoding="utf-8"))
    params = meta.get("params", {})
    tts_temp = float(params.get("tts_temp", 0.72))
    tts_top_p = float(params.get("tts_top_p", 0.90))
    base_seed = int(params.get("base_seed", 52000))
    dna = meta.get("character_dna", "二十八岁中国青年演员现场同期声，普通话自然松弛，绝不播音腔。")

    aud_dir = project_dir / "voices" / "auditions"
    sel_dir = project_dir / "voices" / "selected"
    aud_dir.mkdir(parents=True, exist_ok=True)
    sel_dir.mkdir(parents=True, exist_ok=True)

    sel_json = sel_dir / "selected_voices.json"
    selected = json.loads(sel_json.read_text(encoding="utf-8")) if sel_json.is_file() else {}

    targets = [r for r in storyboard if (not only_shot or r["shot_id"] == only_shot)]
    spoken_targets = [r for r in targets if (r.get("text") or "").strip()]

    # If there is NO spoken dialogue or narration at all, skip loading Qwen3-TTS completely!
    if not spoken_targets:
        for r in targets:
            selected[r["shot_id"]] = None
        sel_json.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
        st = {"stage": "voices", "state": "stage_done", "total_shots": len(storyboard), "done_shots": len(storyboard), "current_shot": None, "shot_states": {r["shot_id"]: "done" for r in storyboard}}
        write_status(project_dir, st)
        print("[Voices] Pure visual/SFX project (0 spoken lines) — skipped Qwen3-TTS instantly!", flush=True)
        return

    if not force and not only_shot:
        if all(r["shot_id"] in selected and selected[r["shot_id"]] and Path(selected[r["shot_id"]]["file"]).is_file() for r in spoken_targets):
            for r in targets:
                if not (r.get("text") or "").strip():
                    selected[r["shot_id"]] = None
            sel_json.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[Voices] All {len(spoken_targets)} spoken voices cached, skip.", flush=True)
            return

    import torch
    from qwen_tts import Qwen3TTSModel

    st = {"stage": "voices", "state": "running", "total_shots": len(storyboard), "done_shots": 0, "current_shot": None, "shot_states": {}}
    write_status(project_dir, st)

    free_comfy_vram()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda:0" else torch.float32
    print(f"[TTS] Loading Qwen3-TTS-12Hz-1.7B-VoiceDesign on {device} ({len(spoken_targets)} spoken shots)...", flush=True)
    vd = Qwen3TTSModel.from_pretrained(CFG["qwen_tts_model"], device_map=device, dtype=dtype, attn_implementation="sdpa")

    for idx, row in enumerate(storyboard, 1):
        sid = row["shot_id"]
        if only_shot and sid != only_shot:
            continue
        text = (row.get("text") or "").strip()
        is_vo = bool(row.get("is_vo", False))
        spk = row.get("speaker", "主角")
        st["current_shot"] = sid
        st["shot_states"][sid] = "running"
        write_status(project_dir, st)

        if not text:
            selected[sid] = None
            st["shot_states"][sid] = "done"
            st["done_shots"] = idx
            write_status(project_dir, st)
            continue

        takes_info = []
        for t_idx, dir_key in ((1, "take1_dir"), (2, "take2_dir")):
            acting_dir = row.get(dir_key, "自然电影同期声")
            full_inst = f"{dna}{acting_dir}"
            seed = base_seed + t_idx * 31 + idx * 7
            fp = hashlib.sha256(json.dumps([text, full_inst, seed, tts_temp, tts_top_p], ensure_ascii=False).encode()).hexdigest()[:8]
            out_wav = aud_dir / f"{sid}_{spk}_t{t_idx}_{fp}.wav"
            if not out_wav.is_file() or force:
                torch.manual_seed(seed)
                wavs, sr = vd.generate_voice_design(
                    text=text, language="Chinese", instruct=full_inst,
                    do_sample=True, temperature=tts_temp, top_p=tts_top_p, top_k=32,
                    repetition_penalty=1.06, max_new_tokens=460,
                )
                arr = prepare_natural(wavs[0], sr)
                tmp = out_wav.with_suffix(".tmp.wav")
                sf.write(str(tmp), arr, sr, subtype="PCM_24")
                tmp.replace(out_wav)
            info = sf.info(str(out_wav))
            takes_info.append({"take": t_idx, "file": out_wav.name, "duration": round(info.duration, 3), "sr": info.samplerate})
            print(f"  [{sid} T{t_idx}] {info.duration:5.2f}s", flush=True)

        if not is_vo and min(t["duration"] for t in takes_info) > 6.35:
            acting_dir = row.get("take1_dir", "") + " 语速稍微紧凑干脆，中间不停顿太久，自然说完。"
            full_inst = f"{dna}{acting_dir}"
            seed = base_seed + 3 * 31 + idx * 7
            fp = hashlib.sha256(json.dumps([text, full_inst, seed], ensure_ascii=False).encode()).hexdigest()[:8]
            out_wav = aud_dir / f"{sid}_{spk}_t3_{fp}.wav"
            if not out_wav.is_file() or force:
                torch.manual_seed(seed)
                wavs, sr = vd.generate_voice_design(
                    text=text, language="Chinese", instruct=full_inst,
                    do_sample=True, temperature=max(0.55, tts_temp - 0.05), top_p=tts_top_p, top_k=28,
                    repetition_penalty=1.06, max_new_tokens=420,
                )
                arr = prepare_natural(wavs[0], sr, pre_pad=0.12, post_pad=0.16)
                tmp = out_wav.with_suffix(".tmp.wav")
                sf.write(str(tmp), arr, sr, subtype="PCM_24")
                tmp.replace(out_wav)
            info = sf.info(str(out_wav))
            takes_info.append({"take": 3, "file": out_wav.name, "duration": round(info.duration, 3), "sr": info.samplerate})
            print(f"  [{sid} T3] {info.duration:5.2f}s (tighter pace)", flush=True)

        best = pick_best_take(takes_info, text, is_vo)
        arr, sr = sf.read(str(aud_dir / best["file"]), dtype="float32")
        dst_wav = sel_dir / f"{sid}_{spk}.wav"
        sf.write(str(dst_wav), arr, sr, subtype="PCM_24")
        dur = len(arr) / sr
        rec_f = snap_h3(dur + 0.25) if not is_vo else (107 if dur <= 5.4 else 124)
        selected[sid] = {
            "shot_id": sid, "speaker": spk, "is_vo": is_vo, "text": text,
            "file": str(dst_wav), "duration": round(dur, 3), "recommended_frames": rec_f,
            "take": best["take"], "sha256": hashlib.sha256(dst_wav.read_bytes()).hexdigest()[:16],
        }
        st["shot_states"][sid] = "done"
        st["done_shots"] = idx
        write_status(project_dir, st)
        print(f"  -> SELECTED {sid}: T{best['take']} ({dur:.2f}s, {rec_f}f {'VO' if is_vo else 'SYNC'})", flush=True)

    del vd
    torch.cuda.empty_cache()
    sel_json.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    st.update(state="stage_done", current_shot=None)
    write_status(project_dir, st)
    print(f"[OK] Saved {len(spoken_targets)} spoken voices -> {sel_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-dir", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--only-shot", type=str)
    args = p.parse_args()
    run_voices(args.project_dir, force=args.force, only_shot=args.only_shot)


if __name__ == "__main__":
    main()
