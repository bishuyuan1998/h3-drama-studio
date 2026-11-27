"""Stage 1: Prompt Entry -> Automatic Script & Structured Storyboard Generator.

Supports three backends (configurable in studio_config.json or via --llm-backend):
  1. ollama        : Local Ollama chat API (http://127.0.0.1:11434/api/chat)
  2. openai_compat : Any OpenAI-compatible API via OPENAI_BASE_URL + OPENAI_API_KEY
  3. offline_rule  : Deterministic zero-dependency Chinese narration splitter (always available fallback)

Outputs:
  - projects/<project>/project_meta.json
  - projects/<project>/script_storyboard.md  (human-readable script & shot list)
  - projects/<project>/storyboard.json       (machine-readable pipeline driver)
"""

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = STUDIO_ROOT / "studio_config.json"
EXAMPLE_CONFIG_PATH = STUDIO_ROOT / "studio_config.example.json"


def load_config() -> dict:
    p = CONFIG_PATH if CONFIG_PATH.is_file() else EXAMPLE_CONFIG_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def parse_prompt_file(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8-sig")
    meta = {
        "title": "未命名短片",
        "subtitle": "本地 FL2VA 精修版",
        "style": "写实中国都市微电影，35mm ARRI Alexa 胶片质感，真实自然光影",
        "target_shots": 10,
        "speaker": "主角",
        "character_dna": "二十八岁中国青年演员现场同期声，普通话自然松弛带生活气，绝不播音腔。",
        "character_look": "Ordinary relatable 28-year-old Chinese protagonist in casual everyday clothes",
        "scene_look": "Authentic modern Chinese city setting with cinematic natural lighting",
        "story": "",
    }
    if "---STORY---" in raw:
        head, body = raw.split("---STORY---", 1)
        meta["story"] = body.strip()
    else:
        head = ""
        meta["story"] = raw.strip()

    for line in head.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, v = s.split(":", 1)
        k = k.strip().lower()
        v = v.strip()
        if k == "target_shots":
            try:
                meta[k] = max(3, min(30, int(v)))
            except ValueError:
                pass
        elif k in meta:
            meta[k] = v
    return meta


def build_llm_messages(meta: dict) -> list[dict]:
    system_prompt = (
        "You are an experienced Chinese short-drama screenwriter and cinematographer. "
        "Convert the user's story premise into a crisp, non-explicit, original fictional storyboard JSON array "
        "optimized for local MiniMax H3 FL2VA rendering and 1.0x natural-speed Mandarin TTS.\n"
        "STRICT RULES:\n"
        "1. Return ONLY a valid JSON array (no markdown fences, no commentary).\n"
        "2. Each shot object must contain keys: shot_id (s01, s02...), title, size ([1024,576] for close-ups/dialogue or [1152,640] for wide/establishing shots), "
        "is_vo (boolean: false for on-camera lip-sync dialogue/monologue, true for B-roll/scenery voice-over), "
        "speaker, text (Chinese line, MUST be 10-26 Chinese characters for is_vo=false so 1.0x natural speech fits cleanly under 6.2s; up to 32 chars for is_vo=true), "
        "take1_dir (Chinese acting direction), take2_dir (alternate Chinese acting direction), "
        "kf_prompt (English photorealistic 35mm cinema still prompt referencing <Picture 1> when the protagonist appears; strictly NO text/subtitles/watermarks in frame), "
        "video_prompt (English smooth camera & performance prompt preserving <Picture 1>, no cut).\n"
        "3. Alternate on-camera shots and atmospheric B-roll shots for real cinema pacing.\n"
        "4. Preserve the user's narrative arc and emotional tone faithfully."
    )
    user_prompt = (
        f"Title: {meta['title']}\n"
        f"Visual style: {meta['style']}\n"
        f"Target shot count: around {meta['target_shots']} shots\n"
        f"Main speaker: {meta['speaker']}\n"
        f"Character appearance: {meta['character_look']}\n"
        f"Primary environment: {meta['scene_look']}\n\n"
        f"Story / Narration:\n{meta['story']}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def extract_json_array(text: str) -> list[dict]:
    s = text.strip()
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", s)
        if m:
            s = m.group(1)
    start = s.find("[")
    end = s.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("LLM response did not contain a JSON array")
    return json.loads(s[start : end + 1])


def call_ollama(cfg: dict, messages: list[dict]) -> list[dict]:
    llm = cfg["llm"]
    payload = {
        "model": llm.get("ollama_model", "qwen2.5:14b"),
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.65},
    }
    req = urllib.request.Request(
        llm["ollama_url"],
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data.get("message", {}).get("content", "")
    return extract_json_array(content)


def call_openai_compat(cfg: dict, messages: list[dict]) -> list[dict]:
    llm = cfg["llm"]
    base = os.environ.get(llm.get("openai_base_url_env", "OPENAI_BASE_URL"), "").rstrip("/")
    key = os.environ.get(llm.get("openai_api_key_env", "OPENAI_API_KEY"), "")
    model = os.environ.get(llm.get("openai_model_env", "OPENAI_MODEL"), "gpt-4o-mini")
    if not base or not key:
        raise RuntimeError("OPENAI_BASE_URL / OPENAI_API_KEY not set")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": 0.65}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return extract_json_array(content)


def split_story_offline(meta: dict) -> list[dict]:
    """Zero-dependency smart Chinese splitter that creates crisp 1.0x-TTS-safe shots ready to edit or render."""
    text = re.sub(r"\s+", " ", meta["story"]).strip()
    if not text:
        raise ValueError("Story text is empty.")

    raw_clauses = [c.strip() for c in re.split(r"(?<=[。！？；…\n])", text) if c.strip()]
    # Sub-split overly long sentences (> 26 chars) on commas so 1.0x TTS never exceeds 158 frames
    chunks = []
    for cl in raw_clauses:
        if len(cl) <= 26:
            chunks.append(cl)
        else:
            sub = [p.strip() for p in re.split(r"(?<=[，、：])", cl) if p.strip()]
            buf = ""
            for p in sub:
                if buf and len(buf) + len(p) > 26:
                    chunks.append(buf)
                    buf = p
                else:
                    buf += p
            if buf:
                chunks.append(buf)

    # Merge very short trailing fragments (< 8 chars) where safe
    merged = []
    for ch in chunks:
        if merged and len(ch) < 8 and len(merged[-1]) + len(ch) <= 28:
            merged[-1] += ch
        else:
            merged.append(ch)

    shots = []
    n = len(merged)
    for i, line in enumerate(merged, 1):
        sid = f"s{i:02d}"
        is_first_or_last = (i == 1 or i == n)
        is_wide = (not is_first_or_last) and (i % 3 == 2)
        is_vo = is_wide or (i % 2 == 0 and not is_first_or_last)
        size = [1152, 640] if is_wide else [1024, 576]

        if is_wide:
            kf_p = (
                f"Atmospheric wide cinematic establishing shot in {meta['scene_look']}. "
                f"{meta['character_look']} from <Picture 1> is visible naturally within the environment. "
                f"35mm cinema lens, rich depth of field, authentic lighting. Strictly zero text or watermarks."
            )
            vid_p = (
                f"Smooth slow cinematic wide pan preserving the environment and character from <Picture 1>. "
                f"Subtle ambient motion, natural lighting, crisp edges, no cut."
            )
        elif is_vo:
            kf_p = (
                f"Cinematic 50mm medium shot of {meta['character_look']} from <Picture 1> in {meta['scene_look']}, "
                f"natural candid everyday action matching the narrative beat, warm-vs-cool cinema lighting. Strictly zero text."
            )
            vid_p = (
                f"Controlled smooth 50mm medium camera preserving the exact face, wardrobe, and environment of <Picture 1>. "
                f"Natural unhurried everyday movement, crisp details, no cut."
            )
        else:
            kf_p = (
                f"Intimate 60mm head-and-shoulders cinema close-up of {meta['character_look']} from <Picture 1> "
                f"(exact same face and wardrobe, full head and mouth cleanly framed) in {meta['scene_look']}, "
                f"expressive natural eyes looking toward camera, shallow depth of field. Strictly zero text."
            )
            vid_p = (
                f"Locked 60mm cinema close-up preserving exact face, clothing, and lighting of <Picture 1>. "
                f"Natural subtle facial expressions, gentle breathing, realistic blinking, no cut."
            )

        shots.append({
            "shot_id": sid,
            "title": f"镜{i:02d} · {line[:10]}",
            "size": size,
            "is_vo": is_vo,
            "speaker": meta["speaker"],
            "text": line,
            "take1_dir": "自然松弛的电影同期声口吻，像面对老友娓娓道来，吐字清楚，绝不播音腔。",
            "take2_dir": "情绪更贴近画面氛围、语速稳健有呼吸停顿，自然真实收尾。",
            "kf_refs": ["main.png"],
            "kf_direct": "main.png" if i == 1 else None,
            "seed": 81000 + i,
            "kf_prompt": kf_p,
            "video_prompt": vid_p,
        })
    return shots


def normalize_storyboard(shots: list[dict], meta: dict) -> list[dict]:
    clean = []
    for i, row in enumerate(shots, 1):
        sid = f"s{i:02d}"
        size = row.get("size", [1024, 576])
        if size not in ([1024, 576], [1152, 640]):
            size = [1152, 640] if (isinstance(size, list) and len(size) == 2 and size[0] >= 1100) else [1024, 576]
        is_vo = bool(row.get("is_vo", False))
        clean.append({
            "shot_id": sid,
            "title": str(row.get("title") or f"镜{i:02d}"),
            "size": size,
            "is_vo": is_vo,
            "speaker": str(row.get("speaker") or meta["speaker"]),
            "text": str(row.get("text") or "").strip(),
            "take1_dir": str(row.get("take1_dir") or "自然松弛的电影现场同期声，吐字清晰，绝不播音腔。"),
            "take2_dir": str(row.get("take2_dir") or "真挚克制的口语节奏，自然留白收尾。"),
            "kf_refs": row.get("kf_refs") or ["main.png"],
            "kf_direct": row.get("kf_direct") if i > 1 else ("main.png" if not is_vo else None),
            "seed": int(row.get("seed") or (81000 + i)),
            "kf_prompt": str(row.get("kf_prompt") or f"Photorealistic 35mm cinema frame of {meta['character_look']} from <Picture 1> in {meta['scene_look']}. Zero text."),
            "video_prompt": str(row.get("video_prompt") or "Smooth cinema camera preserving <Picture 1>. Natural subtle movement. No cut."),
        })
    return clean


def write_markdown_script(proj_dir: Path, meta: dict, shots: list[dict], backend_used: str):
    lines = [
        f"# 《{meta['title']}》—— 自动生成剧本与分镜表",
        "",
        f"- **副标题**：{meta['subtitle']}",
        f"- **视觉风格**：{meta['style']}",
        f"- **主角声线 DNA**：{meta['character_dna']}",
        f"- **分镜生成方式**：`{backend_used}`（共 {len(shots)} 镜，可直接编辑 `storyboard.json` 微调任意镜台词或提示词）",
        "",
        "---",
        "",
        "| 镜号 | 标题 | 分辨率 | 模式 | 台词（1.0x 实读） | 画面提示词摘要 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in shots:
        mode = "VO 旁白" if s["is_vo"] else "SYNC 口型"
        sz = f"{s['size'][0]}×{s['size'][1]}"
        kf_short = s["kf_prompt"].replace("\n", " ")[:70] + ("..." if len(s["kf_prompt"]) > 70 else "")
        lines.append(f"| `{s['shot_id']}` | {s['title']} | `{sz}` | {mode} | {s['text']} | {kf_short} |")
    lines.append("")
    (proj_dir / "script_storyboard.md").write_text("\n".join(lines), encoding="utf-8")


def generate_plan(project_name: str, prompt_file: Path | None, prompt_text: str | None, llm_backend: str = "auto") -> Path:
    cfg = load_config()
    if prompt_file and prompt_file.is_file():
        meta = parse_prompt_file(prompt_file)
    elif prompt_text:
        meta = parse_prompt_file(STUDIO_ROOT / "prompt_input.txt") if (STUDIO_ROOT / "prompt_input.txt").is_file() else {}
        meta["story"] = prompt_text.strip()
        meta["title"] = project_name
    else:
        raise ValueError("Provide either --prompt-file or --prompt")

    proj_dir = STUDIO_ROOT / "projects" / project_name
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "anchors").mkdir(exist_ok=True)

    backend = cfg["llm"]["backend"] if llm_backend == "auto" else llm_backend
    shots = None
    backend_used = "offline_rule"

    if backend in ("auto", "ollama"):
        try:
            shots = call_ollama(cfg, build_llm_messages(meta))
            backend_used = f"ollama:{cfg['llm'].get('ollama_model')}"
            print(f"[Plan] Generated storyboard via {backend_used}.", flush=True)
        except Exception as e:
            print(f"[Plan] Ollama unavailable ({e}), trying fallback...", flush=True)

    if shots is None and backend in ("auto", "openai_compat"):
        try:
            shots = call_openai_compat(cfg, build_llm_messages(meta))
            backend_used = "openai_compat"
            print("[Plan] Generated storyboard via openai_compat.", flush=True)
        except Exception as e:
            if backend == "openai_compat":
                print(f"[Plan] openai_compat unavailable ({e}), falling back to offline_rule.", flush=True)

    if shots is None:
        shots = split_story_offline(meta)
        backend_used = "offline_rule"
        print(f"[Plan] Generated {len(shots)} shots via offline_rule smart splitter.", flush=True)

    shots = normalize_storyboard(shots, meta)
    (proj_dir / "project_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    sb_path = proj_dir / "storyboard.json"
    sb_path.write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_script(proj_dir, meta, shots, backend_used)
    print(f"[OK] Saved script & storyboard -> {proj_dir / 'script_storyboard.md'} & {sb_path}", flush=True)
    return sb_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--prompt", type=str)
    p.add_argument("--llm-backend", choices=["auto", "ollama", "openai_compat", "offline_rule"], default="auto")
    args = p.parse_args()
    generate_plan(args.project, args.prompt_file, args.prompt, args.llm_backend)


if __name__ == "__main__":
    main()
