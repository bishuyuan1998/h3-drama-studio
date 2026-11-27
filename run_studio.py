"""Unified CLI entry point for Local Short-Drama Studio (Prompt -> Script/Storyboard -> TTS -> Keyframes -> FL2VA -> 1080p Master).

Examples:
  # 1. Generate script & storyboard only (edit projects/<name>/storyboard.json afterwards)
  python run_studio.py --project my_story --prompt-file prompt_input.txt --stage plan

  # 2. Run full pipeline (plan -> voices -> keyframes -> FL2VA 8-step -> 1080p master)
  python run_studio.py --project my_story --prompt-file prompt_input.txt --stage all --steps 8

  # 3. Resume or re-run specific stage after editing storyboard/keyframes
  python run_studio.py --project my_story --stage render --steps 8
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent
_cfg_path = STUDIO_ROOT / "studio_config.json"
_cfg_src = _cfg_path if _cfg_path.is_file() else (STUDIO_ROOT / "studio_config.example.json")
CFG = json.loads(_cfg_src.read_text(encoding="utf-8"))


def run_step(cmd: list[str], title: str):
    print(f"\n================ {title} ================", flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description="Unified local MiniMax H3 + Qwen3-TTS drama workflow CLI.")
    p.add_argument("--project", required=True, help="Project folder name under projects/")
    p.add_argument("--prompt-file", type=Path, default=(STUDIO_ROOT / "prompt_input.txt") if (STUDIO_ROOT / "prompt_input.txt").is_file() else (STUDIO_ROOT / "prompt_input.example.txt"))
    p.add_argument("--prompt", type=str, help="Optional inline story text instead of prompt_input.txt")
    p.add_argument("--llm-backend", choices=["auto", "ollama", "openai_compat", "offline_rule"], default="auto")
    p.add_argument("--stage", choices=["plan", "voices", "keyframes", "render", "master", "all"], default="plan")
    p.add_argument("--steps", type=int, default=CFG["default_steps"], help="FL2VA steps: 8 (default) or 4 (with 4-step LoRA)")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    proj_dir = STUDIO_ROOT / "projects" / args.project
    def _res_py(v):
        v = (v or "").strip()
        return sys.executable if (not v or v in ("python", "python3") or not Path(v).exists()) else v
    sys_py = _res_py(CFG.get("system_python"))
    voice_py = _res_py(CFG.get("voice_python"))

    stages = ["plan", "voices", "keyframes", "render"] if args.stage == "all" else [args.stage]

    if "plan" in stages:
        cmd = [sys_py, "-u", str(STUDIO_ROOT / "plan_script.py"), "--project", args.project, "--llm-backend", args.llm_backend]
        if args.prompt:
            cmd.extend(["--prompt", args.prompt])
        else:
            cmd.extend(["--prompt-file", str(args.prompt_file)])
        run_step(cmd, "STAGE 1: SCRIPT & STORYBOARD")

    if "voices" in stages:
        cmd = [voice_py, "-u", str(STUDIO_ROOT / "pipeline_voices.py"), "--project-dir", str(proj_dir)]
        if args.force:
            cmd.append("--force")
        run_step(cmd, "STAGE 2: QWEN3-TTS 1.0x NATURAL VOICES")

    if "keyframes" in stages:
        cmd = [sys_py, "-u", str(STUDIO_ROOT / "pipeline_keyframes.py"), "--project-dir", str(proj_dir)]
        if args.force:
            cmd.append("--force")
        run_step(cmd, "STAGE 3: ANCHOR & REF2VA 4-STEP KEYFRAMES")

    if "render" in stages or "master" in stages:
        cmd = [sys_py, "-u", str(STUDIO_ROOT / "pipeline_render_master.py"), "--project-dir", str(proj_dir), "--steps", str(args.steps)]
        if args.force:
            cmd.append("--force")
        if args.stage == "master":
            cmd.append("--master-only")
        run_step(cmd, f"STAGE 4: FL2VA {args.steps}-STEP RENDER & 1080p MASTER")

    print(f"\n[DONE] Project directory: {proj_dir}", flush=True)


if __name__ == "__main__":
    main()
