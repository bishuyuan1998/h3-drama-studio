# H3 Drama Studio

Hybrid local/cloud AI short-film & storyboard production workbench built for **MiniMax-H3** (`FL2VA` + `Ref2VA`), **Qwen3.8-27B** / **Ollama**, **Qwen3-TTS**, **ComfyUI**, and **FFmpeg** 1080p mastering.

## Architecture / 混合算力架构

- **Cloud / 云端算力 (EasyColab / Remote ComfyUI + OpenAI-compat LLM)**
  - **LLM Director Engine (`Qwen3.8-27B` / OpenAI-compatible `/v1`)**:
    - 6-tag semantic parsing (`SCENE`, `ACTION`, `DIALOGUE`, `NARRATION`, `SFX`, `DIRECTIVE`) with verbatim dialogue preservation
    - 9-dimension Director Bible (`core_intent_and_subtext`, `spatial_and_physics_rules`, `character_wardrobe_lock`, `setting_environment_lock`, `props_lock`, `action_choreography`, `camera_and_lighting_grammar`, `continuity_anchors`, `negative_avoid_en`)
    - Per-shot causal physics & biomechanics `video_prompt` (`[Start 0.0s]` → `[Physical Cause & Mid Action]` → `[Physical Consequence & End State]` → `[Real Camera Inertia & Living Environment]`)
    - Sequence-wide continuity & duration logic auditor (`director_audit`)
  - **Cloud ComfyUI (`MiniMax-H3`)**:
    - Anchors & angle-matched keyframes via `Ref2VA` + 4-step Turbo LoRA (with SHA-256 prompt/anchor cache validation)
    - Video rendering via `FL2VA` (`1344×768` / 20 native steps or 8-step/4-step Turbo LoRA, `CUT` vs `CHAIN` continuity)
    - Automatic cloud LLM VRAM release (`/minimax_api/unload_model`) prior to keyframe/video generation
- **Local / 本机算力**
  - **Voice Synthesis**: `Qwen3-TTS 1.7B` natural-read voice tracks (optional; skipped automatically on pure visual/SFX projects)
  - **Local LLM Fallback**: Local Ollama (e.g. `qwen3.5:4b`) when cloud LLM is offline
  - **Mastering**: Self-contained NumPy + FFmpeg audio mixing (dialogue ducking, procedural SFX, room tone) + 1080p CRF mastering + ASS subtitles

## Quickstart / 快速开始

1. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   Ensure `ffmpeg` is available on your `PATH` (or configure its path in `studio_config.json`).

2. **Create your local config** (git-ignored):
   ```bash
   cp studio_config.example.json studio_config.json
   ```
   Fill in your EasyColab / remote ComfyUI / OpenAI-compatible API endpoints or local paths (`ffmpeg`, `qwen_tts_model`, etc.).
   *Note: If you use EasyColab desktop on Windows, `auto_sync: true` can read active tunnel settings from `%LOCALAPPDATA%\EasyColab\settings.json` locally at runtime.*

3. **Launch Web Studio**:
   ```bash
   python web_app.py
   ```
   Then open `http://127.0.0.1:7868` in your browser (or double-click `start_studio.bat` on Windows).

4. **CLI Usage (optional)**:
   ```bash
   python run_studio.py --project my_story --prompt-file prompt_input.example.txt --stage plan
   python run_studio.py --project my_story --stage all --steps 20
   ```

## License

MIT
