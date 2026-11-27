r"""Real Local LLM (Ollama qwen3.5:4b / OpenAI-compat API) Film Director Engine for H3 Local Video Studio.

Features:
  - Auto-starts local Ollama (`ollama serve`) & auto-detects installed model (`qwen3.5:4b`).
  - Automatic VRAM hygiene: sets short keep_alive and provides `unload_ollama()` before ComfyUI/TTS runs.
  - Step 1 (`analyze_raw_prompt`): Semantically separates SCENE, ACTION, DIALOGUE, NARRATION, SFX.
  - Step 2 (`build_smart_storyboard_from_annotations`): Genuine director-grade visual expansion, varied camera angles,
    progressive micro-actions, smart CUT vs CHAIN continuity, adaptive shot duration, and per-shot ambient SFX.
  - Single-shot context-aware rewrite (`expand_single_shot`) & story-advancing shot continuation (`generate_next_shot`).
"""

import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = STUDIO_ROOT / "studio_config.json"
EXAMPLE_CONFIG_PATH = STUDIO_ROOT / "studio_config.example.json"

STYLE_PRESETS = {
    "超写实纪录电影": {
        "en": "Authentic unretouched live-action 35mm documentary cinema footage shot on ARRI Alexa Mini with vintage Cooke prime lens, natural motivated practical lighting only, genuine human skin pores, subtle blemishes, stray hairs, natural facial asymmetry, realistic fabric weight and creases, lived-in everyday real-world environment clutter, restrained true-to-life color grading, organic 35mm film grain",
        "voice_hint": "像真实生活里就在耳边说话的现场同期声，带自然停顿和呼吸气口，绝不念台词或播音腔。",
    },
    "都市写实微电影": {
        "en": "Photorealistic unretouched modern Chinese realist urban cinema, 35mm ARRI Alexa documentary lens photography, physically motivated practical lamps, genuine human skin pores, subtle uneven lighting and lived-in everyday clutter, realistic cloth folds and creases, natural depth of field, organic film texture",
        "voice_hint": "自然松弛的电影现场同期声，带真实生活呼吸感，绝不播音腔。",
    },
    "国风奇幻大片": {
        "en": "Epic photorealistic Chinese live-action xianxia fantasy cinema, 35mm anamorphic lens, atmospheric mist, dramatic rim light and deep shadows, intricate fabric weave",
        "voice_hint": "沉稳有气韵的古风影视剧同期声，咬字清晰富有画面感。",
    },
    "温暖治愈胶片": {
        "en": "Warm nostalgic 35mm Kodak Portra film photography, soft golden sunlight, gentle natural bloom, intimate framing, cozy human atmosphere, crisp details",
        "voice_hint": "温柔舒缓、带着淡淡笑意的治愈系口语讲述，轻柔自然。",
    },
    "悬疑赛博夜景": {
        "en": "Moody neo-noir Chinese urban thriller cinema, rain-slicked asphalt reflections, high-contrast teal and amber practical lighting, 50mm cinema prime lens",
        "voice_hint": "压低嗓音、克制冷静带悬疑张力的近讲同期声，节奏紧凑。",
    },
    "复古年代回忆": {
        "en": "Authentic 1990s Chinese cinema 35mm Kodak film look, warm amber nostalgic sunlight, weathered brick architecture, genuine period wardrobe and subtle film grain",
        "voice_hint": "亲切接地气、带着怀旧温度的回忆口吻，自然生活化。",
    },
    "轻喜剧烟火气": {
        "en": "Vibrant lively Chinese urban dramedy cinema, warm street lighting, expressive natural timing, sharp everyday textures, authentic neighborhood energy",
        "voice_hint": "轻快活泛、带自然幽默感和爽朗笑意的口语表演，生动有趣。",
    },
}

SFX_CATALOG = {
    "auto": ("自动匹配", ""),
    "rain": ("细雨淅沥", "gentle steady rain falling on pavement and roof eaves, soft wet street ambiance"),
    "wind": ("夜风 / 寒风", "soft natural evening wind brushing past windows and trees"),
    "city_night": ("城市夜色 / 远车", "quiet late-night city ambiance with distant muffled traffic hum"),
    "kitchen_steam": ("烟火 / 沸腾热气", "warm cozy kitchen ambiance, simmering broth, gentle steam hiss and faint clinking bowls"),
    "ocean": ("海浪涛声", "calm rhythmic ocean waves washing onto shore with sea breeze"),
    "forest": ("林间微风鸟鸣", "peaceful forest breeze rustling leaves with distant soft birdsong"),
    "clock": ("时钟滴答", "quiet indoor stillness with subtle steady clock ticking"),
    "footsteps": ("脚步 / 室内动静", "subtle natural footsteps, faint cloth rustle and quiet room ambiance"),
    "crowd": ("人群 / 街头嘈杂", "soft bustling street murmur and lively distant neighborhood chatter"),
    "room_tone": ("室内静谧底噪", "subtle warm quiet indoor room tone and gentle natural breathing stillness"),
    "none": ("纯静音", "quiet minimal silence"),
}

SFX_KEYWORDS = [
    ("rain", ["雨", "下雨", "细雨", "大雨", "雨滴", "雨水", "撑伞", "打伞", "雨伞", "潮湿", "rain", "downpour", "umbrella", "puddle", "storm"]),
    ("kitchen_steam", ["面馆", "面条", "热汤", "烧烤", "炭火", "厨房", "做饭", "锅", "煮", "咖啡", "热气", "火锅", "排档", "kitchen", "noodle", "steam", "broth", "sizzl", "cafe"]),
    ("ocean", ["海边", "大海", "海浪", "沙滩", "海岸", "浪花", "码头", "游轮", "江面", "ocean", "wave", "beach", "shore", "sea"]),
    ("forest", ["森林", "树林", "山谷", "林间", "鸟", "草原", "原野", "公园", "forest", "woods", "bird", "leaves", "meadow"]),
    ("clock", ["时钟", "挂钟", "手表", "滴答", "倒计时", "秒针", "clock", "ticking", "watch"]),
    ("crowd", ["人群", "热闹", "商场", "集市", "广场", "同学", "同事", "好友", "哥们", "聚会", "酒吧", "crowd", "market", "bar", "chatter", "bustling"]),
    ("wind", ["雪", "冬夜", "寒风", "狂风", "大风", "风吹", "窗帘", "天台", "楼顶", "油田", "荒野", "wind", "snow", "rooftop", "breeze", "gale"]),
    ("city_night", ["深夜", "街头", "十字路口", "霓虹", "夜色", "马路", "巷口", "路灯", "便利店", "出租车", "地铁", "neon", "street", "traffic", "night city", "alley"]),
    ("footsteps", ["推门", "走进", "走过", "脚步", "奔跑", "走廊", "楼梯", "开门", "关门", "footstep", "walking", "stairs", "corridor", "door"]),
]

SCENE_HINTS = [
    "场景", "画面", "镜头", "背景", "环境", "氛围", "光线", "灯光", "路灯", "阳光", "月光", "夕阳", "清晨", "深夜", "夜晚", "白天", "雨夜", "雪夜",
    "室内", "室外", "房间", "客厅", "卧室", "办公室", "街道", "街头", "巷口", "十字路口", "面馆", "便利店", "咖啡馆", "广场", "海边", "山顶", "车内",
    "穿着", "身穿", "长发", "短发", "戴着", "脸上", "外貌", "特写", "远景", "全景", "中景", "近景", "俯拍", "仰拍", "构图", "色调", "质感",
    "空无一人", "两个人", "三个人", "几个人", "一群人", "人数", "人影", "人群", "行人", "桌上", "窗外", "门口", "角落", "昏暗", "明亮", "暖黄", "冷蓝",
]
ACTION_HINTS = [
    "走进", "走出", "走过", "走来", "推开", "推门", "开门", "关门", "坐下", "站起", "起身", "转身", "回头", "低头", "抬头", "望向", "看向", "盯着",
    "拿起", "放下", "端起", "递给", "接过", "收起", "打开", "掏出", "敲了敲", "挥手", "点头", "摇头", "叹气", "微笑", "笑了笑", "停下", "停在",
    "奔跑", "追逐", "打着伞", "撑着伞", "喝下", "吃着", "煮好", "吹开", "拉近", "推进", "摇镜", "跟随", "缓缓", "慢慢", "突然",
]
SFX_ONLY_HINTS = ["雨声", "风声", "脚步声", "敲门声", "雷声", "鸟鸣", "海浪声", "车流声", "滴答声", "背景音", "环境音", "音效"]
DIRECTIVE_HINTS = [
    "风格", "画风", "色调", "滤镜", "胶片风", "电影感", "纪录片风", "赛博风", "王家卫", "诺兰", "宽银幕", "构图要求",
    "分镜要", "镜头要", "节奏要", "节奏慢", "节奏快", "多用特写", "多用慢镜", "长镜头", "手持跟拍", "不要旁白", "不要字幕",
    "全程", "特征来", "按电影", "整体氛围", "整体风格", "画面要求", "运镜要求", "音效多一点",
]


def load_config() -> dict:
    p = CONFIG_PATH if CONFIG_PATH.is_file() else EXAMPLE_CONFIG_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def detect_sfx(text: str) -> str:
    low = (text or "").lower()
    for sfx_key, kws in SFX_KEYWORDS:
        if any(k in low for k in kws):
            return sfx_key
    return "room_tone"


def snap_frames(f_or_sec: float, is_frames: bool = True) -> int:
    buckets = [56, 73, 90, 107, 124, 141, 158]
    target = float(f_or_sec) if is_frames else float(f_or_sec) * 24.0
    return min(buckets, key=lambda b: abs(b - target))


def _suggest_adaptive_frames(idx: int, total: int, seg_type: str = "SCENE", text: str = "") -> int:
    """Choose varied, physically realistic shot durations (2.3s–5.9s) instead of flat 90f."""
    clean = (text or "").strip()
    if seg_type in ("DIALOGUE", "NARRATION") and clean:
        spoken_chars = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", clean))
        return snap_frames(max(3.0, min(6.2, spoken_chars / 4.2 + 0.85)), is_frames=False)
    if idx == 1:
        return 107
    if idx == total and total >= 3:
        return 124
    if seg_type == "SCENE":
        return [107, 90, 124][(idx - 1) % 3]
    if len(clean) >= 24:
        return [107, 124][(idx - 1) % 2]
    return [73, 107, 90, 124][(idx - 1) % 4]


def _diversify_uniform_frames(shots: list[dict]) -> None:
    """If an LLM returned identical frames across 3+ shots, vary non-spoken shots by beat role."""
    if len(shots) < 3:
        return
    if len({int(s.get("frames") or 90) for s in shots}) > 1:
        return
    total = len(shots)
    for i, s in enumerate(shots, 1):
        txt = (s.get("text") or "").strip()
        if txt and not s.get("is_vo"):
            continue
        seg_type = "NARRATION" if txt else ("SCENE" if i == 1 else "ACTION")
        s["frames"] = _suggest_adaptive_frames(i, total, seg_type, txt or s.get("title", ""))


# ==================== OLLAMA LIFECYCLE & VRAM HYGIENE ====================

def _ollama_base(cfg: dict) -> str:
    url = cfg.get("llm", {}).get("ollama_url", "http://127.0.0.1:11434/api/chat")
    return url.split("/api/")[0].rstrip("/")


def list_ollama_models(cfg: dict) -> list[str]:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{_ollama_base(cfg)}/api/tags", timeout=2) as r:
            data = json.loads(r.read().decode("utf-8"))
            return [m["name"] for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def ensure_ollama_ready(cfg: dict) -> tuple[bool, str]:
    """Ensure local Ollama daemon is up and return (ok, resolved_model_name)."""
    llm = cfg.get("llm", {})
    want_model = (llm.get("ollama_model") or "qwen3.5:4b").strip()
    models = list_ollama_models(cfg)
    if not models:
        raw_exe = str(llm.get("ollama_exe") or "ollama").strip()
        resolved_exe = raw_exe if Path(raw_exe).is_file() else (shutil.which(raw_exe) or shutil.which("ollama") or "")
        if resolved_exe:
            exe = Path(resolved_exe)
            env = os.environ.copy()
            if llm.get("ollama_models_dir"):
                env["OLLAMA_MODELS"] = llm["ollama_models_dir"]
            subprocess.Popen(
                [str(exe), "serve"],
                cwd=str(exe.parent),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for _ in range(15):
                time.sleep(0.8)
                models = list_ollama_models(cfg)
                if models:
                    break
    if not models:
        return False, want_model
    if want_model in models:
        return True, want_model
    # Prefix match (e.g. qwen3.5 -> qwen3.5:4b) or pick first installed local model
    for m in models:
        if m.startswith(want_model.split(":")[0]):
            return True, m
    return True, models[0]


def unload_ollama(cfg: dict):
    """Immediately release Ollama VRAM before ComfyUI or Qwen3-TTS loads."""
    try:
        models = list_ollama_models(cfg)
        if not models:
            return
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for m in models:
            req = urllib.request.Request(
                f"{_ollama_base(cfg)}/api/generate",
                data=json.dumps({"model": m, "keep_alive": 0, "prompt": ""}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            try:
                opener.open(req, timeout=4)
            except Exception:
                pass
    except Exception:
        pass


def _parse_json_obj(txt: str):
    s = re.sub(r"<think>[\s\S]*?</think>", "", txt or "").strip()
    if "```" in s:
        m = re.search(r"```(?:json)?\s*([\[{][\s\S]*?[\]}])\s*```", s)
        if m:
            s = m.group(1)
    a = min([i for i in (s.find("{"), s.find("[")) if i != -1], default=-1)
    b = max(s.rfind("}"), s.rfind("]"))
    if a == -1 or b == -1:
        raise ValueError("No valid JSON in LLM response")
    return json.loads(s[a : b + 1])


_EC_LLM_PROBE_CACHE: dict[str, tuple[float, bool]] = {}


def _is_easycolab_llm_loaded(cfg: dict, api_url: str) -> bool:
    """Fast 10s-cached probe: skip slow EasyColab /v1/chat/completions if no LLM is loaded on L4."""
    now = time.monotonic()
    cached = _EC_LLM_PROBE_CACHE.get(api_url)
    if cached and (now - cached[0]) < 10.0:
        return cached[1]
    loaded = False
    try:
        import cloud_comfy as cc
        ec = cfg.get("easycolab") or {}
        local_ec = cc.read_easycolab_local_settings()
        srv = (ec.get("server_url") or local_ec.get("server_url") or "").strip().rstrip("/")
        pwd = str(ec.get("comfy_password") or local_ec.get("admin_password") or "")
        if srv and api_url.startswith(srv):
            st = cc.query_easycolab_status(srv, pwd, timeout=2.5)
            loaded = bool(st and (st.get("any_model_loaded") or st.get("loaded_model_ids")))
        else:
            # Non-EasyColab external OpenAI-compatible endpoint -> allow directly
            loaded = True
    except Exception:
        loaded = True
    _EC_LLM_PROBE_CACHE[api_url] = (now, loaded)
    return loaded


def _parse_sse_lines(lines_iter) -> str:
    """Accumulate OpenAI SSE `data:` delta content chunks until `[DONE]`."""
    parts = []
    for raw_line in lines_iter:
        line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, (bytes, bytearray)) else str(raw_line).strip()
        if not line or not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            break
        try:
            chunk = json.loads(payload_str)
            delta = ((chunk.get("choices") or [{}])[0].get("delta") or {})
            if delta.get("content"):
                parts.append(str(delta["content"]))
        except Exception:
            pass
    return "".join(parts)


def _read_openai_response_text(resp) -> str:
    """Read either an OpenAI SSE text/event-stream or a standard JSON chat completion."""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/event-stream" in ctype:
        return _parse_sse_lines(iter(resp.readline, b""))
    raw = resp.read().decode("utf-8", errors="replace")
    if raw.lstrip().startswith("data:"):
        return _parse_sse_lines(raw.splitlines())
    data = json.loads(raw)
    return str((data.get("choices") or [{}])[0].get("message", {}).get("content") or "")


def _call_llm_json(cfg: dict, messages: list[dict], max_tokens: int = 3500, temperature: float = 0.65) -> tuple[object | None, str]:
    llm = cfg.get("llm", {})
    backend = llm.get("backend", "auto")
    if backend == "offline_rule":
        return None, "offline_fallback"

    ec = cfg.get("easycolab") or {}
    api_url = (llm.get("openai_base_url") or os.environ.get(llm.get("openai_base_url_env", "OPENAI_BASE_URL"), "")).strip().rstrip("/")
    api_key = (llm.get("openai_api_key") or os.environ.get(llm.get("openai_api_key_env", "OPENAI_API_KEY"), "")).strip()
    api_model = (llm.get("openai_model") or os.environ.get(llm.get("openai_model_env", "OPENAI_MODEL"), "Qwen/Qwen3.8-27B")).strip()

    if (not api_url or not api_key) and ec.get("auto_sync", True):
        try:
            import cloud_comfy as cc
            local_ec = cc.read_easycolab_local_settings()
            ec_url = (ec.get("server_url") or local_ec.get("server_url") or "").strip().rstrip("/")
            ec_key = (ec.get("api_key") or local_ec.get("api_key") or "").strip()
            if ec_url and ec_key:
                api_url = api_url or f"{ec_url}/v1"
                api_key = api_key or ec_key
                if not api_model or api_model == "gpt-4o-mini":
                    api_model = "Qwen/Qwen3.8-27B"
        except Exception:
            pass

    # 1. OpenAI-compatible API if configured (skip EasyColab cleanly in auto mode if L4 has no LLM loaded)
    should_try_api = bool(backend in ("auto", "openai_compat") and api_url and api_key)
    if should_try_api and backend == "auto" and not _is_easycolab_llm_loaded(cfg, api_url):
        should_try_api = False

    cloud_27b_active = bool(
        should_try_api
        and cfg.get("compute_mode") == "easycolab_cloud"
        and _is_easycolab_llm_loaded(cfg, api_url)
    )

    if should_try_api:
        url = api_url if api_url.endswith("/chat/completions") else f"{api_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "DramaStudio/2.0",
        }
        payloads = [
            {
                "model": api_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
                "enable_thinking": False,
                "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
            },
            {
                "model": api_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            },
        ]
        payload_idx = 0
        transient_retries = 0
        while payload_idx < len(payloads):
            payload = payloads[payload_idx]
            try:
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
                with urllib.request.urlopen(req, timeout=240) as resp:
                    content_text = _read_openai_response_text(resp)
                return _parse_json_obj(content_text), f"api:{api_model}"
            except urllib.error.HTTPError as e:
                print(f"[LLM] OpenAI API failed (payload {payload_idx + 1}, HTTP {e.code}): {e}", flush=True)
                if e.code in (400, 422) and payload_idx == 0:
                    payload_idx += 1
                    continue
                if e.code in (502, 503, 504) and transient_retries < 1:
                    transient_retries += 1
                    time.sleep(2.0)
                    continue
                break
            except Exception as e:
                print(f"[LLM] OpenAI API failed: {e}", flush=True)
                if transient_retries < 1:
                    transient_retries += 1
                    time.sleep(2.0)
                    continue
                break

    # 2. Local Ollama (only when explicitly requested OR cloud 27B is NOT active)
    if backend == "ollama" or (backend == "auto" and not cloud_27b_active):
        ok, resolved_model = ensure_ollama_ready(cfg)
        if ok:
            try:
                payload = {
                    "model": resolved_model,
                    "messages": messages,
                    "think": False,
                    "format": "json",
                    "keep_alive": "25s",
                    "stream": False,
                    "options": {"temperature": temperature, "num_ctx": 8192, "num_predict": max_tokens},
                }
                req = urllib.request.Request(
                    f"{_ollama_base(cfg)}/api/chat",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=180) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return _parse_json_obj(data.get("message", {}).get("content", "")), f"ollama:{resolved_model}"
            except Exception as e:
                print(f"[LLM] Ollama ({resolved_model}) failed: {e}", flush=True)
    elif cloud_27b_active:
        print("[LLM] Cloud 27B active — skipping local Ollama fallback to keep local GPU idle.", flush=True)

    return None, "offline_fallback"


# ==================== STEP 1: SEMANTIC PROMPT ANALYSIS ====================

def analyze_raw_prompt_offline(raw_text: str, default_speaker: str = "主角") -> list[dict]:
    text = raw_text.strip()
    if not text:
        return []
    segments = []
    quote_pattern = re.compile(r'([“"「『][^”"」』]+[”"」』])')
    idx = 0
    for para in [p.strip() for p in re.split(r"\n+", text) if p.strip()]:
        parts = quote_pattern.split(para)
        last_speaker = default_speaker
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if quote_pattern.fullmatch(part):
                clean_q = part[1:-1].strip()
                if clean_q:
                    idx += 1
                    segments.append({"id": f"seg_{idx:02d}", "type": "DIALOGUE", "speaker": last_speaker, "text": clean_q})
                continue
            for s in [x.strip() for x in re.split(r"(?<=[。！？；])", part) if x.strip()]:
                s_clean = re.sub(r"[，,]?\s*(?:他|她|主角)?(?:低声|轻声|小声|笑着|大声|缓缓)?(?:说|道|问|喊)\s*[：:]?\s*$", "", s).strip()
                if len(s_clean) <= 1:
                    continue
                scene_score = sum(1 for k in SCENE_HINTS if k in s_clean)
                action_score = sum(1 for k in ACTION_HINTS if k in s_clean)
                sfx_score = sum(1 for k in SFX_ONLY_HINTS if k in s_clean)
                dir_score = sum(1 for k in DIRECTIVE_HINTS if k in s_clean)
                if dir_score >= 1 and action_score == 0:
                    st = "DIRECTIVE"
                elif sfx_score >= 1 and scene_score == 0 and action_score == 0:
                    st = "SFX"
                elif action_score > scene_score:
                    st = "ACTION"
                else:
                    st = "SCENE"
                idx += 1
                segments.append({"id": f"seg_{idx:02d}", "type": st, "speaker": "", "text": s_clean})
    return segments


def analyze_raw_prompt(meta: dict) -> tuple[list[dict], str]:
    cfg = load_config()
    raw_text = (meta.get("story") or "").strip()
    default_speaker = (meta.get("speaker") or "主角").strip()
    if not raw_text:
        return [], "empty"

    messages = [
        {
            "role": "system",
            "content": (
                "你是专业的电影剧本语义分析助手。将用户输入的一段中文原始描述按原本顺序切分成若干语义片段，并精准区分以下 6 种类型：\n"
                "- DIRECTIVE：全局风格、题材特征、画风色调、镜头语言、节奏快慢、配音语言/不要旁白、音效偏好等“对整部片的拍摄要求”（这类要求只作为全局导演指令生效，绝不能变成画面剧情、分镜正文或台词！）\n"
                "- SCENE：具体环境、地点、天气、光影、人物外貌、穿着、人数等具体画面内容（绝对不能作为旁白或台词朗读）\n"
                "- ACTION：人物的具体肢体动作、表情变化、走位或具体事件推进（绝对不能作为旁白或台词朗读）\n"
                "- DIALOGUE：明确的角色说话台词（如引号内的话，或“某某说：……”）\n"
                "- NARRATION：明确要求作为画外音/第一人称旁白朗读的心声（如果只是客观场景描述或风格要求，绝不能标为 NARRATION！）\n"
                "- SFX：明确的环境声音、声效描述（如雨声、风声、沸腾声、脚步声、钟表声等）\n"
                "必须严格返回 JSON 对象：{\"segments\": [{\"id\": \"seg_01\", \"type\": \"DIRECTIVE|SCENE|ACTION|DIALOGUE|NARRATION|SFX\", \"speaker\": \"仅台词/旁白填说话人否则空字符串\", \"text\": \"原文片段\"}]}"
            ),
        },
        {"role": "user", "content": f"默认主角名：{default_speaker}\n\n原始输入：\n{raw_text}"},
    ]
    res, backend = _call_llm_json(cfg, messages, max_tokens=2048, temperature=0.22)
    raw_list = res.get("segments") if isinstance(res, dict) else (res if isinstance(res, list) else None)
    if isinstance(raw_list, list) and raw_list:
        valid = {"DIRECTIVE", "SCENE", "ACTION", "DIALOGUE", "NARRATION", "SFX"}
        clean = []
        for i, item in enumerate(raw_list, 1):
            t = str(item.get("type", "SCENE")).upper()
            if t not in valid:
                t = "SCENE"
            txt = str(item.get("text", "")).strip()
            if not txt:
                continue
            clean.append({
                "id": f"seg_{i:02d}",
                "type": t,
                "speaker": str(item.get("speaker") or (default_speaker if t in ("DIALOGUE", "NARRATION") else "")).strip(),
                "text": txt,
            })
        if clean:
            return clean, backend

    return analyze_raw_prompt_offline(raw_text, default_speaker), "offline_fallback"


# ==================== STEP 2: REAL DIRECTOR-GRADE STORYBOARD EXPANSION ====================

def _parse_frames_safe(val, default: int = 90) -> int:
    if val is None:
        return default
    try:
        m = re.search(r"\d+(?:\.\d+)?", str(val))
        if not m:
            return default
        num = float(m.group(0))
        if num <= 12.0:
            return snap_frames(num, is_frames=False)
        return snap_frames(num, is_frames=True)
    except Exception:
        return default


_WARDROBE_STOPWORDS = {
    "with", "wearing", "wears", "from", "that", "this", "over", "under", "around", "their", "them",
    "they", "male", "female", "chinese", "person", "character", "young", "aged", "year", "years",
    "surface", "light", "fabric", "exact", "every", "shot", "reference", "photo", "draped", "neck",
    "must", "strictly", "clothing", "outfit", "style", "look", "dark", "soft", "warm", "cool",
    "natural", "slightly", "worn", "visible", "skin", "hair", "eyes", "face", "head", "body",
}
_SUBJECT_RE = re.compile(
    r"\b(?:he|she|his|her|him|man|woman|girl|boy|courier|person|people|character|face|eyes|head|torso|shoulder|hand|hands|arms|legs|silhouette)\b|<picture 1>|<subject 1>",
    re.I,
)


def _inject_wardrobe_lock(kf_prompt: str, meta: dict) -> str:
    """Strictly front-load the locked English wardrobe into the high-attention first 75 words of kf_prompt."""
    wardrobe = str((meta.get("visual_bible") or {}).get("character_wardrobe_lock") or "").strip()
    if not wardrobe or not kf_prompt or not _SUBJECT_RE.search(kf_prompt):
        return kf_prompt
    tokens = sorted({w for w in re.findall(r"[a-z]{4,}", wardrobe.lower()) if w not in _WARDROBE_STOPWORDS})
    if not tokens:
        return kf_prompt
    # Check coverage specifically in the HIGH-ATTENTION first 85 words (not buried at word 220!)
    lead_text = " ".join(kf_prompt.split()[:85]).lower()
    hits = sum(1 for tok in tokens if tok in lead_text)
    if hits >= max(3, int(round(len(tokens) * 0.55))):
        return kf_prompt
    compact_lock = wardrobe[:240].rstrip(" .;,")
    # Insert right after "<Subject 1> is the person in <Picture 1>." if present
    m = re.match(r"^(<Subject\s*1>\s+is\s+the\s+person\s+in\s+<Picture\s*1>\.\s*)", kf_prompt, flags=re.I)
    if m:
        return f"{m.group(1)}Wearing {compact_lock}. {kf_prompt[m.end():].lstrip()}"
    return f"Wearing {compact_lock}. {kf_prompt}"


def _normalize_shot(
    row: dict,
    idx: int,
    meta: dict,
    res_mode: str,
    default_speaker: str,
    voice_hint: str,
    default_sfx: str = "room_tone",
    allow_silence: bool = False,
) -> dict:
    sid = f"s{idx:02d}"
    sz = row.get("size", [1024, 576])
    if res_mode == "cloud_max":
        sz = [1344, 768]
    elif res_mode == "cloud_720p":
        sz = [1280, 720]
    elif res_mode == "all_1024":
        sz = [1024, 576]
    elif res_mode == "all_1152":
        sz = [1152, 640]
    elif not (isinstance(sz, list) and len(sz) == 2 and sz in ([1024, 576], [1152, 640], [1280, 720], [1344, 768])):
        sz = [1152, 640] if (isinstance(sz, list) and len(sz) == 2 and int(sz[0]) >= 1100) else [1024, 576]

    txt = str(row.get("text") or "").strip().strip("“”\"「」『』")
    fr = _parse_frames_safe(row.get("frames"), default=90)
    cont = "chain" if (idx > 1 and str(row.get("continuity", "cut")).lower() == "chain") else "cut"

    kf_p = _inject_wardrobe_lock(str(row.get("kf_prompt") or "").strip(), meta)
    vid_p = str(row.get("video_prompt") or "").strip()
    snd_en = str(row.get("soundscape_en") or "").strip()

    sfx = str(row.get("sfx_type") or "").strip()
    inferred = detect_sfx(f"{row.get('title', '')} {kf_p} {vid_p} {txt}")
    if sfx not in SFX_CATALOG or sfx == "auto":
        sfx = inferred if inferred != "room_tone" else default_sfx
    elif sfx == "none" and not allow_silence:
        sfx = inferred if inferred != "room_tone" else default_sfx
    elif sfx == "room_tone":
        if inferred != "room_tone":
            sfx = inferred
        elif default_sfx != "room_tone":
            sfx = default_sfx

    return {
        "shot_id": sid,
        "title": str(row.get("title") or f"镜{idx:02d}"),
        "size": sz,
        "is_vo": bool(row.get("is_vo", not bool(txt))),
        "continuity": cont,
        "frames": fr,
        "sfx_type": sfx,
        "ambient_prompt": SFX_CATALOG.get(sfx, SFX_CATALOG["room_tone"])[1],
        "soundscape_en": snd_en,
        "speaker": str(row.get("speaker") or default_speaker) if txt else "",
        "text": txt,
        "logic_note": str(row.get("logic_note") or "").strip(),
        "scene_note": str(row.get("scene_note") or ""),
        "action_note": str(row.get("action_note") or ""),
        "take1_dir": str(row.get("take1_dir") or (voice_hint if txt else "")),
        "take2_dir": str(row.get("take2_dir") or (voice_hint if txt else "")),
        "kf_refs": ["main.png"],
        "kf_direct": None,
        "seed": int(row.get("seed") or (84000 + idx)),
        "kf_prompt": kf_p,
        "video_prompt": vid_p,
    }


def _ensure_spoken_segments_preserved(shots: list[dict], segments: list[dict], default_speaker: str, voice_hint: str):
    """Deterministic guardrail on top of LLM output:
    1) Wipe any `text` that did NOT come from a user-confirmed DIALOGUE/NARRATION segment (prevents 4B model from leaking SCENE/ACTION into voice-over!).
    2) Guarantee every user-confirmed DIALOGUE/NARRATION segment is preserved verbatim on its matching shot."""
    spoken_segs = [s for s in segments if s.get("type") in ("DIALOGUE", "NARRATION") and str(s.get("text", "")).strip()]
    allowed = [
        (
            str(s.get("text", "")).strip().strip("“”\"「」『』"),
            s.get("type"),
            str(s.get("speaker") or default_speaker).strip(),
        )
        for s in spoken_segs
    ]

    # Pass 1: Strip any unauthorized text (e.g. leaked SCENE/ACTION descriptions)
    matched_idx = set()
    for sh in shots:
        t = str(sh.get("text") or "").strip().strip("“”\"「」『』")
        if not t:
            sh["text"] = ""
            sh["speaker"] = ""
            sh["is_vo"] = True
            sh["take1_dir"] = ""
            sh["take2_dir"] = ""
            continue
        hit = None
        for ai, (at, atype, aspk) in enumerate(allowed):
            if ai in matched_idx:
                continue
            if at and (t == at or at in t or (len(t) >= 4 and t in at)):
                hit = (ai, at, atype, aspk)
                break
        if hit is not None:
            ai, at, atype, aspk = hit
            matched_idx.add(ai)
            sh["text"] = at
            sh["speaker"] = aspk
            sh["is_vo"] = (atype == "NARRATION")
            sh["take1_dir"] = sh.get("take1_dir") or voice_hint
            sh["take2_dir"] = sh.get("take2_dir") or voice_hint
            if sh["frames"] < 90:
                sh["frames"] = 90
        else:
            # Unauthorized leak from SCENE/ACTION -> wipe strictly!
            sh["text"] = ""
            sh["speaker"] = ""
            sh["is_vo"] = True
            sh["take1_dir"] = ""
            sh["take2_dir"] = ""

    # Pass 2: Attach any confirmed spoken segment that the LLM forgot to include
    for ai, (at, atype, aspk) in enumerate(allowed):
        if ai in matched_idx or not at:
            continue
        best_idx = None
        for idx, sh in enumerate(shots):
            if sh.get("text"):
                continue
            blob = f"{sh.get('title','')} {sh.get('kf_prompt','')} {sh.get('video_prompt','')}".lower()
            if any(k in blob for k in ("ask", "speak", "says", "question", "lips part", "提问", "说", "问", "开口", "对白", "旁白")):
                best_idx = idx
                break
        if best_idx is None:
            pos = min(len(shots) - 1, max(0, round((ai + 1) * len(shots) / (len(allowed) + 1))))
            candidates = [i for i in range(len(shots)) if not shots[i].get("text")]
            best_idx = min(candidates, key=lambda i: abs(i - pos)) if candidates else pos
        sh = shots[best_idx]
        sh["text"] = at
        sh["speaker"] = aspk
        sh["is_vo"] = (atype == "NARRATION")
        sh["take1_dir"] = voice_hint
        sh["take2_dir"] = voice_hint
        if sh["frames"] < 90:
            sh["frames"] = 90


def _extract_directives_and_sfx(meta: dict, segments: list[dict]) -> tuple[list[str], list[dict], list[dict], str, bool]:
    directive_texts = [str(s.get("text", "")).strip() for s in segments if s.get("type") == "DIRECTIVE" and str(s.get("text", "")).strip()]
    if meta.get("style"):
        directive_texts.append(str(meta["style"]).strip())
    if meta.get("image_requirements"):
        directive_texts.append(str(meta["image_requirements"]).strip())
    sfx_segs = [s for s in segments if s.get("type") == "SFX"]
    story_segs = [s for s in segments if s.get("type") in ("SCENE", "ACTION", "DIALOGUE", "NARRATION")]

    sfx_blob = " ".join(
        [str(s.get("text", "")) for s in sfx_segs]
        + [str(meta.get("scene_look", ""))]
        + [str(s.get("text", "")) for s in story_segs]
    )
    scene_default_sfx = detect_sfx(sfx_blob)
    dir_blob = " ".join(directive_texts)
    allow_silence = any(k in dir_blob for k in ("纯静音", "无声", "不要音效", "完全静音", "silence only"))
    return directive_texts, sfx_segs, story_segs, scene_default_sfx, allow_silence


_REALISM_GROUNDING_RULES = (
    "OFFICIAL MINIMAX-H3 & MINIMAX-H3-IMAGE PROMPTING SPECIFICATION (CFG=1.0 POSITIVE-ONLY ENGINE · FIREWORKS BLOSSOM EXPANSION):\n"
    "- Fireworks Blossom Logical Expansion (爆竹烟花式逻辑绽放): Treat terse or brief user ideas as creative sparks that must blossom outward into hyper-detailed, physically coherent, museum-grade 35mm cinema reality. Fill EVERY logical gap — exact spatial architecture, foreground/midground/background depth layers, motivated practical light fixtures with Kelvin temperatures, micro-surface wear and patina, atmospheric air particles (steam, mist, dust motes, rain streaks), realistic fabric weave/creases/drape, unretouched human skin pores and stray hairs, authentic hand-prop ergonomics, and multi-beat cause-and-effect motion — while remaining 100% faithful to every explicit user requirement.\n"
    "- Positive Objective Visual Language ONLY: MiniMax-H3-Image and MiniMax-H3-FL2VA run CFG=1.0 with ConditioningZeroOut (no negative prompt branch). NEVER waste tokens on negative words ('no', 'zero', 'without', 'never', 'avoid', 'anti-') or vague hype adjectives ('stunning', 'beautiful', 'masterpiece', 'hyperrealistic'). State ONLY concrete, observable physical, optical, material, and acoustic facts that SHOULD appear.\n"
    "- Live-Action Optical Truth: Shoot every frame mentally through an ARRI Alexa Mini / vintage Cooke or Leica R prime lens (24mm/35mm/50mm/85mm), specifying exact depth of field, natural optical falloff, motivated practical key/fill/rim lighting, specular highlights on wet or worn surfaces, real contact shadows, and organic 35mm film grain.\n"
    "- Physical Biomechanics & Continuity: Every movement obeys gravity, weight transfer, momentum, and cloth/hair inertia. Maintain consistent screen left/right axis (180-deg rule), prop handedness, and locked wardrobe across consecutive shots."
)

_EXHAUSTIVE_KF_SPEC = (
    "- `logic_note` (1 concise English sentence emitted BEFORE `kf_prompt`): Autonomous physical/spatial reasoning — state (a) true narrative intent of this beat, (b) screen left/right orientation & prop handedness from previous shot, and (c) physical cause leading into this Frame-0 state.\n"
    "- `kf_prompt` (160-220 concrete positive English words, ONE dense fluent paragraph with NO line breaks and NO brackets): Follow MiniMax-H3-Image Official Editing Spec (`MiniMax-H3-Image-PE`, 6-step CFG=1.0 — FRONT-LOAD THE USER'S EXACT WARDROBE & ACTION FIRST!):\n"
    "  Part 1 (Words 1-55 — HIGHEST PRIORITY Subject + Exact Wardrobe + Core Action): Begin immediately with `<Subject 1> is the person in <Picture 1>.` followed IMMEDIATELY by the EXACT, LITERAL head-to-toe wardrobe from `visual_bible.character_wardrobe_lock` and `mandatory_user_constraints.character_look` (exact garment type, cut, color, fabric weave, fit, footwear, accessories — ZERO substitutions or omissions!) and `<Subject 1>`'s exact Frame-0 pose, hand/prop contact, and visible action.\n"
    "  Part 2 (Words 56-135 — Optical Framing, Deep Setting & Micro-Props): State shot size, prime lens focal length (24mm/35mm/50mm/85mm), camera angle/height, screen placement, and multi-layered foreground/midground/background real-world setting with concrete props from `props_lock` and authentic surface wear.\n"
    "  Part 3 (Words 136-220 — Motivated Lighting & Optical Material Realism): Specify exact practical light sources and Kelvin color temperatures, crisp contact shadows, specular reflections, atmospheric particles (steam/mist/raindrops), natural human skin pores, stray hairs, and organic 35mm film grain. Pure positive visual facts ONLY — NEVER bury or dilute the user's explicit wardrobe/scene requirements under generic filler."
)

_EXHAUSTIVE_VID_SPEC = (
    "`video_prompt` (150-220 concrete positive English words, ONE continuous fluent English timeline paragraph — NO pseudo-tags like `[Start 0.0s]` and NO negative words): Follow MiniMax-H3 Official Video Spec (`h3-prompt-writing / base-en.txt` I2VA mode) for a single unbroken take of `frames/24` seconds:\n"
    "  1) First-Frame Anchor: Begin seamlessly from `<Picture 1>`, confirming live-action framing, subject stance, wardrobe, and practical lighting.\n"
    "  2) Multi-Beat Fireworks Blossom Action Arc: Unfold ONE physically plausible, logically expanded motion sequence from initial impulse -> main biomechanical action -> secondary physical reactions (cloth folds shifting, hair swaying, steam/water/dust reacting, fingers tightening or releasing, natural eye blinks, chest breath, subtle facial micro-shifts) -> grounded ending settle.\n"
    "  3) Official MiniMax-H3 Camera Motion Grammar (written naturally in-sentence using Motion Type + Amplitude + Speed): choose from `Push In`, `Pull Out`, `Zoom In`, `Zoom Out`, `Pan Left`, `Pan Right`, `Truck Left`, `Truck Right`, `Tilt Up`, `Tilt Down`, `Pedestal Up`, `Pedestal Down`, `Arc Shot`, `Tracking Shot`, `Static Shot`, `Shake Slightly`, `Shake Strongly`, `POV`, `Roll Clockwise`, `Roll Counterclockwise`, paired with `with small amplitude` / `with large amplitude` and `at slow speed` / `at fast speed` (e.g., 'The camera pushes in with small amplitude at slow speed while maintaining sharp focus on...').\n"
    "  4) Synchronized Diegetic Sound: Weave concrete physical in-scene acoustics (footsteps on wet stone, fabric rustle, ceramic clink, rain patter, quiet exhale) naturally into the visual timeline.\n"
    "- `soundscape_en` (2-4 continuous positive English sentences): Official MiniMax-H3 `overall_soundscape` detailing room/outdoor ambient bed, physical action acoustics, and natural non-verbal human sounds (never repeat spoken dialogue here)."
)

_VISUAL_BIBLE_FIELDS = (
    "core_intent_and_subtext",
    "spatial_and_physics_rules",
    "character_wardrobe_lock",
    "setting_environment_lock",
    "props_lock",
    "action_choreography",
    "camera_and_lighting_grammar",
    "continuity_anchors",
    "negative_avoid_en",
    "ref_search_queries",
)


def extract_visual_bible(
    cfg: dict,
    meta: dict,
    story_segs: list[dict],
    global_directives: str,
    style_key: str,
    style_en: str,
) -> dict:
    """Distill user intent into an exhaustive 9-dimension English Director Bible with physical & spatial reasoning."""
    fallback_actions = [
        str(s.get("text", "")).strip()
        for s in story_segs
        if s.get("type") in ("SCENE", "ACTION") and str(s.get("text", "")).strip()
    ]
    fallback = {
        "core_intent_and_subtext": "Honor the user's explicit visual story, character roles, and atmospheric mood faithfully with grounded real-world cinema logic.",
        "spatial_and_physics_rules": "Maintain consistent left/right screen geography (180-degree rule), realistic human weight/gravity, accurate prop handedness, and consistent practical light direction across cuts.",
        "character_wardrobe_lock": (
            str(meta.get("character_look") or "").strip()
            or "Infer exact head-to-toe age, hair, outerwear, inner layers, bottoms, footwear, and accessories from story; strictly override any reference photo outfit."
        ),
        "setting_environment_lock": (
            str(meta.get("scene_look") or "").strip()
            or "Infer exact architecture, surface textures, spatial depth layers, weather particles, and practical lighting temperatures from story."
        ),
        "props_lock": "Specify exact material, color, dimensions, finish, and spatial placement of every physical prop in the scene.",
        "action_choreography": fallback_actions or ["Cause -> Grounded physical subject motion -> Clear physical environmental consequence."],
        "camera_and_lighting_grammar": f"{style_en}. {global_directives}".strip(),
        "continuity_anchors": "Maintain consistent facial bone structure from <Picture 1>, literal wardrobe items/colors/textures, and coherent lighting temperatures across all shots.",
        "negative_avoid_en": "Do not copy reference photo outfit, do not violate gravity or prop continuity, avoid teleportation/static freeze, zero CGI plastic sheen, zero written text or subtitles.",
        "ref_search_queries": ["cinematic urban street night warm lantern photography", "realistic lived-in indoor room natural window lighting"],
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are an acclaimed live-action film director's lead visual supervisor, continuity script supervisor & physics choreographer.\n"
                "Autonomously reason through the user's Chinese input, character look, scene look, and global directives, and build an EXHAUSTIVE 10-dimension English Visual & Logic Bible so downstream image/video models blossom the user's seed into physically believable, logically coherent live-action cinema.\n"
                f"{_REALISM_GROUNDING_RULES}\n"
                "CRITICAL RULES:\n"
                "- First determine what the user REALLY wants aesthetically, emotionally, and physically (`core_intent_and_subtext`), including anything implied between the lines.\n"
                "- Establish explicit real-world physics, spatial axis, prop handedness, contact/gravity constraints, and practical light direction (`spatial_and_physics_rules`) so no shot contradicts the previous shot.\n"
                "- NEVER omit or generalize distinctive colors, garments, accessories, textures, prop materials, or biomechanics.\n"
                "- Break every action into `Cause -> Concrete Biomechanical Action -> Physical Environmental Consequence` in `action_choreography`.\n"
                "- Provide 2 to 3 concrete English real-world photo search queries in `ref_search_queries` (3-6 concrete nouns/adjectives each, e.g. 'rainy Asian alley night streetlamp', 'old wooden noodle shop counter warm light', 'vintage brick courtyard morning mist') so the studio can fetch real open-license reference photographs of the environment, lighting, architecture, or materials for ComfyUI `<Picture 2>` multi-reference grounding.\n"
                "Return ONLY JSON with ALL 10 keys:\n"
                "{\n"
                '  "core_intent_and_subtext": "Autonomous judgment of the user\'s true narrative/visual intent, mood, and unspoken physical implications.",\n'
                '  "spatial_and_physics_rules": "Consistent screen left/right axis (180-deg rule), prop handedness, gravity/weight/momentum laws, and fixed practical light source directions.",\n'
                '  "character_wardrobe_lock": "Head-to-toe English spec (count, age, ethnicity, hair length/texture/wetness, facial skin state, outerwear, inner layer, bottoms, footwear, accessories, exact colors, fabric finish/wear; strictly overrides <Picture 1> outfit).",\n'
                '  "setting_environment_lock": "Architecture, floor/wall surface wear textures, foreground/midground/background depth layers, weather particles, practical light sources & Kelvin color contrast.",\n'
                '  "props_lock": "Every key physical prop with exact material, color, size, wear finish, and resting/held position.",\n'
                '  "action_choreography": ["Cause -> Literal biomechanical action (who + limb/torso/hand/head motion + speed/force/direction) -> Physical environmental consequence", "..."],\n'
                '  "camera_and_lighting_grammar": "Lens focal lengths, camera heights/angles, movement energy, key/ambient practical contrast, 35mm film grain & color palette reflecting all directives.",\n'
                '  "continuity_anchors": "Immutable visual invariants across all shots (identical garments, props, wet/dry state, architectural geography).",\n'
                '  "negative_avoid_en": "Concrete visual, anatomical, continuity, and logic drifts to strictly avoid.",\n'
                '  "ref_search_queries": ["concise concrete English real-world photo query 1 (location/lighting/architecture)", "concise concrete English real-world photo query 2 (props/materials/atmosphere)"]\n'
                "}"
            ),
        },
        {
            "role": "user",
            "content": json.dumps({
                "title": meta.get("title"),
                "style_preset": f"{style_key} ({style_en})",
                "global_directives": global_directives,
                "character_look": meta.get("character_look") or "",
                "scene_look": meta.get("scene_look") or "",
                "image_requirements": meta.get("image_requirements") or "",
                "story_segments": story_segs,
            }, ensure_ascii=False),
        },
    ]
    res, _ = _call_llm_json(cfg, messages, max_tokens=2800, temperature=0.35)
    if isinstance(res, dict) and (res.get("character_wardrobe_lock") or res.get("action_choreography")):
        ch = res.get("action_choreography")
        if not isinstance(ch, list) or not ch:
            ch = fallback["action_choreography"]
        rq = res.get("ref_search_queries")
        if isinstance(rq, str) and rq.strip():
            rq = [x.strip() for x in re.split(r"[;,\n]+", rq) if x.strip()]
        if not isinstance(rq, list) or not rq:
            rq = fallback["ref_search_queries"]
        out = {
            k: str(res.get(k) or fallback[k]).strip()
            for k in _VISUAL_BIBLE_FIELDS
            if k not in ("action_choreography", "ref_search_queries")
        }
        out["action_choreography"] = [str(x).strip() for x in ch if str(x).strip()]
        out["ref_search_queries"] = [str(x).strip() for x in rq if str(x).strip()][:3]
        return out
    return fallback


def _expand_shot_batches(
    cfg: dict,
    beats_or_shots: list[dict],
    meta: dict,
    style_key: str,
    style_en: str,
    global_directives: str,
    visual_bible: dict,
    scene_default_sfx: str,
    preserve_existing_fields: bool = False,
) -> tuple[list[dict], str]:
    """Expand or rewrite shots in small batches of 2 so local Ollama never drops fields and delivers max detail per shot."""
    all_out: list[dict] = []
    batch_size = 2
    prev_tail = None
    last_backend = "offline_fallback"

    def _fill_missing_prompts(row: dict):
        wardrobe = visual_bible.get("character_wardrobe_lock", "")
        env_lock = visual_bible.get("setting_environment_lock", "")
        props_lock = visual_bible.get("props_lock", "")
        cam_plan = row.get("camera_plan") or "35mm cinema medium shot"
        beat_sum = row.get("beat_summary") or row.get("title") or ""
        if not str(row.get("logic_note") or "").strip():
            row["logic_note"] = f"Grounded physical continuity for: {beat_sum}."
        if len(str(row.get("kf_prompt") or "").split()) < 40:
            row["kf_prompt"] = (
                f"<Subject 1> is the person in <Picture 1>. <Subject 1>'s facial identity and bone structure from <Picture 1> are preserved, "
                f"while clothing, posture, framing, lighting, and setting are transformed into the target scene. "
                f"{cam_plan}, <Subject 1> wears {wardrobe}. Opening frame pose and action: {beat_sum}. "
                f"Environment and practical lighting: {env_lock}. Key physical props: {props_lock}. "
                f"{visual_bible.get('camera_and_lighting_grammar', style_en)}."
            )
        if len(str(row.get("video_prompt") or "").split()) < 30:
            row["video_prompt"] = (
                f"Live-action, cinematic, starting from <Picture 1> in {cam_plan}, the subject holds the grounded opening stance ({beat_sum}) "
                f"and initiates clear, weight-bearing limb, torso, and hand biomechanics interacting naturally with {props_lock}, "
                f"creating observable fabric and hair inertia as the action completes cleanly within {env_lock}. "
                f"The camera pushes in with small amplitude at slow speed while subtle ambient movement continues across the scene."
            )

    for start in range(0, len(beats_or_shots), batch_size):
        chunk = beats_or_shots[start : start + batch_size]
        sys_prompt = (
            "You are a realist 35mm live-action cinematographer & documentary visual director writing EXHAUSTIVE, unretouched, grounded English prompts for MiniMax H3 Ref2VA & FL2VA.\n"
            f"{_REALISM_GROUNDING_RULES}\n"
            f"You will receive {len(chunk)} items in `items_to_expand`. You MUST return EXACTLY {len(chunk)} complete objects in `shots`, and EVERY object MUST contain non-empty `logic_note`, `kf_prompt`, AND `video_prompt`!\n"
            "Rules for EVERY item:\n"
            "- Keep `shot_id`, `size`, `continuity`, `sfx_type`, `is_vo`, `speaker`, `text` (`title` MUST be concise Chinese 4-10 chars; NEVER alter or invent `text`!);\n"
            "- ADAPTIVE `frames` (24fps): choose the real duration matching this shot's physics from [56, 73, 90, 107, 124, 141, 158] (56-73f quick insert/reaction, 90f standard beat, 107-124f full physical action/establishing, 141-158f extended continuous take) — vary pacing across shots instead of leaving every shot at 90;\n"
            f"{_EXHAUSTIVE_KF_SPEC}\n"
            f"- {_EXHAUSTIVE_VID_SPEC}\n"
            "Strictly enforce ALL 9 `visual_bible` locks (especially `core_intent_and_subtext` & `spatial_and_physics_rules`) and all `global_directives` across EVERY shot. NEVER repeat identical phrasing across consecutive shots!\n"
            "Return ONLY JSON: {\"shots\": [{\"shot_id\":\"...\",\"title\":\"简短中文镜名\",\"size\":[1024,576],\"continuity\":\"cut\",\"frames\":107,\"sfx_type\":\"...\",\"soundscape_en\":\"1-3 positive English ambient/action sound sentences\",\"is_vo\":true,\"speaker\":\"\",\"text\":\"\",\"logic_note\":\"...\",\"kf_prompt\":\"...\",\"video_prompt\":\"...\"}]}"
        )
        exp_messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": json.dumps({
                    "style": f"{style_key} ({style_en})",
                    "global_directives": global_directives,
                    "mandatory_user_constraints": {
                        "character_look": meta.get("character_look") or "",
                        "scene_look": meta.get("scene_look") or "",
                        "image_requirements": meta.get("image_requirements") or "",
                    },
                    "visual_bible": visual_bible,
                    "default_sfx": scene_default_sfx,
                    "previous_shot_ending": prev_tail,
                    "items_to_expand": chunk,
                }, ensure_ascii=False),
            },
        ]
        b_res, b_backend = _call_llm_json(cfg, exp_messages, max_tokens=4096, temperature=0.62)
        b_shots = b_res.get("shots") if isinstance(b_res, dict) else (b_res if isinstance(b_res, list) else None)

        if isinstance(b_shots, list) and b_shots:
            last_backend = b_backend
            for bi, orig in enumerate(chunk):
                gen = b_shots[bi] if bi < len(b_shots) and isinstance(b_shots[bi], dict) else {}
                merged = dict(orig)
                if preserve_existing_fields:
                    old_t = str(orig.get("title") or "").strip()
                    if (not old_t or re.fullmatch(r"镜\d+", old_t)) and gen.get("title"):
                        merged["title"] = str(gen["title"]).strip()
                    if gen.get("logic_note"):
                        merged["logic_note"] = str(gen["logic_note"]).strip()
                    if gen.get("kf_prompt"):
                        merged["kf_prompt"] = str(gen["kf_prompt"]).strip()
                    if gen.get("video_prompt"):
                        merged["video_prompt"] = str(gen["video_prompt"]).strip()
                    if gen.get("soundscape_en"):
                        merged["soundscape_en"] = str(gen["soundscape_en"]).strip()
                    if gen.get("frames") is not None:
                        merged["frames"] = _parse_frames_safe(gen.get("frames"), default=int(merged.get("frames") or 90))
                    if gen.get("sfx_type") in SFX_CATALOG and gen.get("sfx_type") not in ("auto", "none", "room_tone"):
                        merged["sfx_type"] = gen["sfx_type"]
                else:
                    for k in ("title", "logic_note", "kf_prompt", "video_prompt", "soundscape_en", "sfx_type"):
                        if gen.get(k):
                            merged[k] = gen[k]
                    if gen.get("frames") is not None:
                        merged["frames"] = _parse_frames_safe(gen.get("frames"), default=int(merged.get("frames") or 90))
                _fill_missing_prompts(merged)
                all_out.append(merged)
        else:
            for orig in chunk:
                fallback_row = dict(orig)
                _fill_missing_prompts(fallback_row)
                all_out.append(fallback_row)

        last = all_out[-1]
        prev_tail = {
            "title": last.get("title"),
            "kf_prompt": str(last.get("kf_prompt", ""))[:220],
            "video_prompt": str(last.get("video_prompt", ""))[:180],
        }
    return all_out, last_backend


def _expand_long_storyboard_batched(
    cfg: dict,
    meta: dict,
    want_shots: int | None,
    target_dur: int,
    style_key: str,
    style_en: str,
    global_directives: str,
    visual_bible: dict,
    story_segs: list[dict],
    sfx_segs: list[dict],
    spoken_rule: str,
    scene_default_sfx: str,
) -> tuple[list[dict] | None, str]:
    """2-phase batched director pipeline: Phase A plans shot beat sheet, Phase B expands in batches of 3."""
    if want_shots is not None:
        count_rule = f"Design EXACTLY {want_shots} distinct, progressive shots totaling ~{target_dur}s."
    else:
        count_rule = "Intelligently choose 4 to 8 optimal, progressive shots with varied durations so the story breathes like a real film."

    outline_messages = [
        {
            "role": "system",
            "content": (
                "You are an acclaimed film director designing a compact shot-by-shot BEAT SHEET (outline only, NO long prompts yet).\n"
                f"{count_rule}\n"
                "RULES:\n"
                f"1. {spoken_rule}\n"
                "2. Apply all Global Director Directives and ALL Visual Bible locks (exact character wardrobe + concrete action choreography) across ALL shots — NEVER drop requested garments or replace requested actions with static filler.\n"
                "3. Vary camera angles & focal lengths across shots (24mm/35mm wide establishing, 50mm medium, 85mm close-up, OTS, macro insert, reaction, tracking). ZERO repetition!\n"
                "4. Only use `continuity: \"chain\"` when a shot continues from the EXACT SAME camera framing/subject as the previous shot's ending frame; otherwise `\"cut\"`.\n"
                "5. Pick `frames` from [56, 73, 90, 107, 124, 141, 158] and `sfx_type` from [rain, wind, city_night, kitchen_steam, ocean, forest, clock, footsteps, crowd, room_tone, none].\n"
                "Return ONLY JSON: {\"beats\": [{\"idx\":1,\"title\":\"简短中文镜名\",\"size\":[1152,640],\"continuity\":\"cut\",\"frames\":107,\"sfx_type\":\"rain\",\"is_vo\":true,\"speaker\":\"\",\"text\":\"\",\"camera_plan\":\"24mm low wide dolly in\",\"beat_summary\":\"concrete character wardrobe + physical action for this shot\"}]}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Title: {meta.get('title')}\nStyle: {style_key} ({style_en})\n"
                f"Global Director Directives (apply across ALL shots, do NOT treat as story text): {global_directives}\n"
                f"Visual Bible (MANDATORY 7-dimension English lock):\n{json.dumps(visual_bible, ensure_ascii=False, indent=2)}\n"
                f"Default Scene Ambience: {scene_default_sfx}\n"
                f"Audio/SFX Cues: {json.dumps(sfx_segs, ensure_ascii=False)}\n\n"
                f"Story Beats:\n{json.dumps(story_segs, ensure_ascii=False, indent=2)}"
            ),
        },
    ]
    outline_res, backend = _call_llm_json(cfg, outline_messages, max_tokens=2800, temperature=0.58)
    beats = outline_res.get("beats") if isinstance(outline_res, dict) else (outline_res if isinstance(outline_res, list) else None)
    if not (isinstance(beats, list) and beats):
        return None, backend

    return _expand_shot_batches(
        cfg, beats, meta, style_key, style_en, global_directives, visual_bible, scene_default_sfx, preserve_existing_fields=False
    )


def _audit_storyboard_logic(
    cfg: dict,
    shots: list[dict],
    visual_bible: dict,
    global_directives: str,
    meta: dict,
    allow_structural_fix: bool = True,
) -> list[str]:
    """Autonomous sequence-wide continuity, physical-feasibility, and spatial-logic auditor."""
    if len(shots) < 2:
        return []
    compact_seq = [
        {
            "shot_id": s.get("shot_id"),
            "title": s.get("title"),
            "continuity": s.get("continuity"),
            "frames": s.get("frames"),
            "logic_note": s.get("logic_note", ""),
            "kf_prompt": str(s.get("kf_prompt", ""))[:260],
            "video_prompt": str(s.get("video_prompt", ""))[:260],
        }
        for s in shots
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "You are a ruthless film script supervisor & physics logic auditor reviewing a generated storyboard sequence.\n"
                "Check EVERY shot against its neighbor and against `spatial_and_physics_rules` + `character_wardrobe_lock`:\n"
                "1. Continuity (`cut` vs `chain`): ONLY allow `chain` when shot N begins from the EXACT SAME camera angle, framing, and visible subject as shot N-1's ending frame; switch broken `chain` to `cut`!\n"
                "2. Physical Feasibility vs Duration (`frames` at 24fps): If `56f` (~2.3s) tries to pack complex multi-step actions, extend `frames` (90..141); if a brief insert/reaction has `141-158f`, tighten it.\n"
                "3. Spatial / 180-deg / Hand / Wardrobe / Cause-Effect Contradictions: If a shot contradicts left/right orientation, prop handedness, cause-and-effect, or drops locked wardrobe, provide an upgraded complete English `kf_fix` (>=60 words) and/or `vid_fix` (>=50 words).\n"
                "Only patch shots that actually have a real logic/physics defect; leave solid shots untouched.\n"
                "Return ONLY JSON: {\"issues_fixed\": [\"short summary string\"], \"patches\": [{\"shot_id\": \"s02\", \"continuity\": \"cut\", \"frames\": 107, \"kf_fix\": \"\", \"vid_fix\": \"\"}]}"
            ),
        },
        {
            "role": "user",
            "content": json.dumps({
                "global_directives": global_directives,
                "core_intent_and_subtext": visual_bible.get("core_intent_and_subtext", ""),
                "spatial_and_physics_rules": visual_bible.get("spatial_and_physics_rules", ""),
                "character_wardrobe_lock": visual_bible.get("character_wardrobe_lock", ""),
                "sequence": compact_seq,
            }, ensure_ascii=False),
        },
    ]
    res, _ = _call_llm_json(cfg, messages, max_tokens=1800, temperature=0.25)
    if not isinstance(res, dict):
        return []
    shot_map = {s.get("shot_id"): s for s in shots}
    issues = [str(x).strip() for x in (res.get("issues_fixed") or []) if str(x).strip()]
    for patch in res.get("patches") or []:
        if not isinstance(patch, dict):
            continue
        sid = str(patch.get("shot_id") or "").strip()
        target = shot_map.get(sid)
        if not target:
            continue
        if allow_structural_fix:
            cont = str(patch.get("continuity") or "").lower()
            if cont in ("cut", "chain"):
                target["continuity"] = "cut" if sid == "s01" else cont
            if patch.get("frames"):
                target["frames"] = _parse_frames_safe(patch["frames"], default=target.get("frames", 90))
        kf_fix = str(patch.get("kf_fix") or "").strip()
        if len(kf_fix.split()) >= 45:
            kf_fix = _inject_wardrobe_lock(kf_fix, meta)
            target["kf_prompt"] = kf_fix
        vid_fix = str(patch.get("vid_fix") or "").strip()
        if len(vid_fix.split()) >= 40:
            target["video_prompt"] = vid_fix
    return issues


def build_smart_storyboard_from_annotations(meta: dict, segments: list[dict]) -> tuple[list[dict], str]:
    cfg = load_config()
    params = meta.get("params") or {}
    dur_mode = params.get("duration_mode", "auto")
    target_dur = int(meta.get("target_duration", 60))
    res_mode = params.get("res_mode", "smart")
    style_key = meta.get("style_preset", "都市写实微电影")
    style_en = STYLE_PRESETS.get(style_key, STYLE_PRESETS["都市写实微电影"])["en"]
    voice_hint = STYLE_PRESETS.get(style_key, STYLE_PRESETS["都市写实微电影"])["voice_hint"]
    default_speaker = (meta.get("speaker") or "主角").strip()

    directive_texts, sfx_segs, story_segs, scene_default_sfx, allow_silence = _extract_directives_and_sfx(meta, segments)
    global_directives = "；".join(directive_texts) if directive_texts else "自然电影写实节奏，镜头语言丰富有层次"
    active_story = story_segs if story_segs else ([{"type": "SCENE", "text": meta.get("story", "")}] if meta.get("story") else [])

    visual_bible = extract_visual_bible(cfg, meta, active_story, global_directives, style_key, style_en)
    meta["visual_bible"] = visual_bible

    spoken_list = [s for s in active_story if s.get("type") in ("DIALOGUE", "NARRATION")]
    spoken_rule = (
        f"There are {len(spoken_list)} user-confirmed DIALOGUE/NARRATION segments. You MUST place EVERY ONE of them VERBATIM in Chinese into the corresponding shot's `text` field (and fill its `speaker`; set `is_vo: false` for DIALOGUE and `is_vo: true` for NARRATION). All other SCENE/ACTION/SFX shots MUST have `text: \"\"` and `speaker: \"\"`."
        if spoken_list
        else "There are ZERO DIALOGUE/NARRATION segments. EVERY shot MUST have `text: \"\"` and `speaker: \"\"` (pure visual cinema + environmental SFX)."
    )

    want_shots = max(3, min(20, round(target_dur / 4.3))) if dur_mode == "target" else None
    if dur_mode == "auto" or (want_shots is not None and want_shots > 4):
        raw_shots, backend = _expand_long_storyboard_batched(
            cfg, meta, want_shots, target_dur, style_key, style_en,
            global_directives, visual_bible, active_story, sfx_segs, spoken_rule, scene_default_sfx,
        )
        if raw_shots:
            shots = [_normalize_shot(r, i, meta, res_mode, default_speaker, voice_hint, scene_default_sfx, allow_silence) for i, r in enumerate(raw_shots, 1)]
            _ensure_spoken_segments_preserved(shots, active_story, default_speaker, voice_hint)
            meta["director_audit"] = _audit_storyboard_logic(cfg, shots, visual_bible, global_directives, meta, allow_structural_fix=True)
            _diversify_uniform_frames(shots)
            return shots, backend

    dur_instruction = (
        f"Design approximately {want_shots} rich, non-repetitive shots totaling about {target_dur} seconds. EXPAND the story organically with concrete visual micro-beats and varied camera angles!"
        if want_shots is not None
        else "Intelligently choose 4 to 8 non-repetitive shots."
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are an acclaimed Chinese film director & cinematographer crafting an EXHAUSTIVE storyboard for MiniMax H3 Ref2VA & FL2VA (24fps).\n"
                "CRITICAL QUALITY RULES:\n"
                f"1. STRICT DIALOGUE BOUNDARY: {spoken_rule} NEVER put scene descriptions, global directives, people counts, or actions into `text`, and NEVER drop confirmed DIALOGUE!\n"
                "2. VISUAL BIBLE FIDELITY & GLOBAL DIRECTIVES: Strictly enforce ALL 9 `visual_bible` fields (especially `core_intent_and_subtext` & `spatial_and_physics_rules`) and all Global Director Directives in EVERY shot.\n"
                "3. GENUINE CREATIVE EXPANSION & ZERO REPETITION: Every shot MUST have distinct framing, lens focal length, pose, lighting detail, and concrete motion.\n"
                f"4. {_EXHAUSTIVE_KF_SPEC}\n"
                f"5. {_EXHAUSTIVE_VID_SPEC}\n"
                "6. STRICT CONTINUITY (`continuity`): ONLY use `\"chain\"` when shot N starts from the EXACT SAME camera framing/subject as shot N-1's last frame; else `\"cut\"`.\n"
                "7. ADAPTIVE DURATION (`frames`): Choose from [56, 73, 90, 107, 124, 141, 158].\n"
                f"8. COHESIVE SOUNDSCAPE (`sfx_type`): Pick from [rain, wind, city_night, kitchen_steam, ocean, forest, clock, footsteps, crowd, room_tone, none] (scene default: `{scene_default_sfx}`).\n"
                "9. Return ONLY a JSON object: {\"shots\": [{\"shot_id\":\"s01\",\"title\":\"简短中文镜名\",\"size\":[1152,640],\"is_vo\":true,\"continuity\":\"cut\",\"frames\":107,\"sfx_type\":\"rain\",\"speaker\":\"\",\"text\":\"\",\"logic_note\":\"...\",\"kf_prompt\":\"...\",\"video_prompt\":\"...\"}]}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Project Title: {meta.get('title')}\n"
                f"Visual Style: {style_key} ({style_en})\n"
                f"Global Director Directives: {global_directives}\n"
                f"Visual Bible (MANDATORY 9-dimension English lock):\n{json.dumps(visual_bible, ensure_ascii=False, indent=2)}\n"
                f"Audio / SFX Cues: {json.dumps(sfx_segs, ensure_ascii=False)}\n"
                f"Pacing & Expansion Goal: {dur_instruction}\n\n"
                f"User-Confirmed Story Segments:\n{json.dumps(active_story, ensure_ascii=False, indent=2)}"
            ),
        },
    ]

    res, backend = _call_llm_json(cfg, messages, max_tokens=4096, temperature=0.65)
    raw_shots = res.get("shots") if isinstance(res, dict) else (res if isinstance(res, list) else None)
    if isinstance(raw_shots, list) and raw_shots:
        shots = [_normalize_shot(r, i, meta, res_mode, default_speaker, voice_hint, scene_default_sfx, allow_silence) for i, r in enumerate(raw_shots, 1)]
        _ensure_spoken_segments_preserved(shots, active_story, default_speaker, voice_hint)
        meta["director_audit"] = _audit_storyboard_logic(cfg, shots, visual_bible, global_directives, meta, allow_structural_fix=True)
        _diversify_uniform_frames(shots)
        return shots, backend

    shots = []
    fb_list = active_story or [{"type": "SCENE", "text": meta.get("story", "")}]
    total_fb = len(fb_list)
    for i, seg in enumerate(fb_list, 1):
        is_spoken = seg.get("type") in ("DIALOGUE", "NARRATION")
        shots.append(_normalize_shot({
            "title": f"镜{i:02d} · {seg.get('text','')[:8]}",
            "size": [1152, 640] if seg.get("type") == "SCENE" else [1024, 576],
            "is_vo": seg.get("type") != "DIALOGUE",
            "continuity": "chain" if (i > 1 and seg.get("type") == "ACTION") else "cut",
            "frames": _suggest_adaptive_frames(i, total_fb, seg.get("type", "SCENE"), seg.get("text", "")),
            "sfx_type": detect_sfx(seg.get("text", "")),
            "speaker": seg.get("speaker", default_speaker) if is_spoken else "",
            "text": seg.get("text", "") if is_spoken else "",
            "kf_prompt": f"35mm cinema still preserving <Picture 1> facial identity, wearing {visual_bible.get('character_wardrobe_lock','')}. {seg.get('text','')}. {visual_bible.get('setting_environment_lock','')}. {style_en}.",
            "video_prompt": f"[Start 0.0s] Subject holds opening stance matching <Picture 1>. [Mid Action] Executes {seg.get('text','')} with crisp motion. [End State] Settles cleanly. [Camera & Atmosphere] Smooth tracking take.",
        }, i, meta, res_mode, default_speaker, voice_hint, scene_default_sfx, allow_silence))
    return shots, "offline_fallback"


def enhance_all_shots_exhaustive(meta: dict, all_shots: list[dict], segments: list[dict] | None = None) -> tuple[list[dict], str]:
    """Exhaustively enhance every shot's kf_prompt & video_prompt in batches of 3 while preserving structure, audio & timing."""
    cfg = load_config()
    params = meta.get("params") or {}
    res_mode = params.get("res_mode", "smart")
    style_key = meta.get("style_preset", "都市写实微电影")
    style_en = STYLE_PRESETS.get(style_key, STYLE_PRESETS["都市写实微电影"])["en"]
    voice_hint = STYLE_PRESETS.get(style_key, STYLE_PRESETS["都市写实微电影"])["voice_hint"]
    default_speaker = (meta.get("speaker") or "主角").strip()

    segs = segments or []
    directive_texts, _, story_segs, scene_default_sfx, allow_silence = _extract_directives_and_sfx(meta, segs)
    for d_item in meta.get("_directives") or []:
        if d_item and d_item not in directive_texts:
            directive_texts.append(d_item)
    global_directives = "；".join(directive_texts) if directive_texts else "自然电影写实节奏，镜头语言丰富有层次"

    # ALWAYS re-extract the 10-dimension Visual Bible from the latest story/character_look/scene_look/annotations
    # so edited wardrobe or visual constraints NEVER get overridden by a stale cached visual_bible!
    seed_story = story_segs or []
    if not seed_story and meta.get("story"):
        seed_story = [{"type": "SCENE", "text": str(meta["story"]).strip()}]
    if not seed_story:
        seed_story = [
            {"type": "SCENE", "text": s.get("title", "") + ": " + (s.get("kf_prompt") or s.get("text") or "")[:140]}
            for s in all_shots[:8]
        ]
    vb = extract_visual_bible(cfg, meta, seed_story, global_directives, style_key, style_en)
    meta["visual_bible"] = vb

    if scene_default_sfx == "room_tone":
        scene_default_sfx = detect_sfx(
            " ".join([str(meta.get("scene_look", "")), str(vb.get("setting_environment_lock", ""))] + [str(s.get("title", "")) for s in all_shots])
        )

    raw_enhanced, backend = _expand_shot_batches(
        cfg, all_shots, meta, style_key, style_en, global_directives, vb, scene_default_sfx, preserve_existing_fields=True
    )

    all_uniform_frames = len(all_shots) >= 2 and len({int(s.get("frames") or 90) for s in all_shots}) == 1
    out_shots: list[dict] = []
    for idx, (orig, upd) in enumerate(zip(all_shots, raw_enhanced), 1):
        norm = _normalize_shot(upd, idx, meta, res_mode, default_speaker, voice_hint, scene_default_sfx, allow_silence)
        # Strictly preserve existing shot identity, dialogue, speaker, refs & seed;
        # allow LLM/adaptive durations when existing storyboard was stuck at uniform frames.
        norm["shot_id"] = orig.get("shot_id") or norm["shot_id"]
        norm["size"] = orig.get("size") or norm["size"]
        if not all_uniform_frames and orig.get("frames"):
            norm["frames"] = orig["frames"]
        elif all_uniform_frames and (upd.get("frames") in (None, orig.get("frames"))):
            norm["frames"] = norm.get("frames") or orig.get("frames") or 90
        norm["continuity"] = orig.get("continuity") or norm["continuity"]
        norm["text"] = str(orig.get("text") or "")
        norm["speaker"] = str(orig.get("speaker") or "")
        norm["is_vo"] = bool(orig.get("is_vo", not bool(norm["text"])))
        norm["take1_dir"] = str(orig.get("take1_dir") or norm["take1_dir"])
        norm["take2_dir"] = str(orig.get("take2_dir") or norm["take2_dir"])
        norm["kf_refs"] = orig.get("kf_refs") or norm["kf_refs"]
        norm["kf_direct"] = orig.get("kf_direct")
        norm["seed"] = orig.get("seed") or norm["seed"]
        out_shots.append(norm)
    meta["director_audit"] = _audit_storyboard_logic(cfg, out_shots, vb, global_directives, meta, allow_structural_fix=all_uniform_frames)
    if all_uniform_frames:
        _diversify_uniform_frames(out_shots)
    return out_shots, backend


# ==================== CONTEXT-AWARE SINGLE-SHOT EXPAND & AI APPEND ====================

def expand_single_shot(shot: dict, meta: dict, all_shots: list[dict] | None = None) -> tuple[dict, str]:
    """Use the real local LLM with surrounding shot context + global directives + 7D visual bible to exhaustively rewrite one shot."""
    cfg = load_config()
    style_key = meta.get("style_preset", "都市写实微电影")
    style_en = STYLE_PRESETS.get(style_key, STYLE_PRESETS["都市写实微电影"])["en"]
    directives = list(meta.get("_directives") or [])
    if meta.get("style"):
        directives.append(str(meta["style"]).strip())
    if meta.get("image_requirements"):
        directives.append(str(meta["image_requirements"]).strip())
    visual_bible = meta.get("visual_bible") or {}
    default_sfx = detect_sfx(f"{meta.get('scene_look','')} {shot.get('kf_prompt','')} {shot.get('video_prompt','')}")

    prev_s, next_s = None, None
    if all_shots:
        for i, s in enumerate(all_shots):
            if s.get("shot_id") == shot.get("shot_id"):
                if i > 0:
                    prev_s = {
                        "shot_id": all_shots[i - 1]["shot_id"],
                        "title": all_shots[i - 1].get("title"),
                        "kf_prompt": all_shots[i - 1].get("kf_prompt", "")[:220],
                        "video_prompt": all_shots[i - 1].get("video_prompt", "")[:180],
                    }
                if i + 1 < len(all_shots):
                    next_s = {
                        "shot_id": all_shots[i + 1]["shot_id"],
                        "title": all_shots[i + 1].get("title"),
                        "kf_prompt": all_shots[i + 1].get("kf_prompt", "")[:220],
                        "video_prompt": all_shots[i + 1].get("video_prompt", "")[:180],
                    }
                break

    messages = [
        {
            "role": "system",
            "content": (
                "You are a realist live-action cinema director & DP upgrading ONE shot in an existing storyboard to EXHAUSTIVE, unretouched photographic realism.\n"
                f"{_REALISM_GROUNDING_RULES}\n"
                "- Apply all Global Director Directives and strictly obey all 9 fields of `visual_bible` (including `core_intent_and_subtext` & `spatial_and_physics_rules`).\n"
                "- Keep `title` as a concise Chinese shot title (6-12 Chinese characters).\n"
                f"{_EXHAUSTIVE_KF_SPEC}\n"
                f"- {_EXHAUSTIVE_VID_SPEC}\n"
                "- Pick accurate active `sfx_type` from [rain, wind, city_night, kitchen_steam, ocean, forest, clock, footsteps, crowd, room_tone, none].\n"
                "Return ONLY JSON: {\"title\":\"简短中文镜名\",\"logic_note\":\"...\",\"kf_prompt\":\"...\",\"video_prompt\":\"...\",\"soundscape_en\":\"1-3 positive English ambient/action sound sentences\",\"sfx_type\":\"...\",\"frames\":107}"
            ),
        },
        {
            "role": "user",
            "content": json.dumps({
                "style": f"{style_key} ({style_en})",
                "global_directives": directives,
                "visual_bible": visual_bible,
                "character_look": meta.get("character_look"),
                "scene_look": meta.get("scene_look"),
                "previous_shot": prev_s,
                "current_shot": shot,
                "next_shot": next_s,
            }, ensure_ascii=False),
        },
    ]
    res, backend = _call_llm_json(cfg, messages, max_tokens=2200, temperature=0.68)
    out = dict(shot)
    if isinstance(res, dict) and res.get("kf_prompt"):
        out["title"] = str(res.get("title") or out.get("title", ""))
        if res.get("logic_note"):
            out["logic_note"] = str(res["logic_note"]).strip()
        kf_p = _inject_wardrobe_lock(str(res["kf_prompt"]).strip(), meta)
        out["kf_prompt"] = kf_p
        if res.get("video_prompt"):
            out["video_prompt"] = str(res["video_prompt"]).strip()
        if res.get("soundscape_en"):
            out["soundscape_en"] = str(res["soundscape_en"]).strip()
        sfx = str(res.get("sfx_type") or "").strip()
        inferred = detect_sfx(f"{out.get('title','')} {out['kf_prompt']} {out.get('video_prompt','')}")
        if sfx in SFX_CATALOG and sfx not in ("auto", "none", "room_tone"):
            out["sfx_type"] = sfx
        else:
            out["sfx_type"] = inferred if inferred != "room_tone" else default_sfx
        out["ambient_prompt"] = SFX_CATALOG.get(out["sfx_type"], SFX_CATALOG["room_tone"])[1]
        if res.get("frames"):
            out["frames"] = _parse_frames_safe(res["frames"], default=out.get("frames", 90))
        return out, backend
    return out, "offline_fallback"


def generate_next_shot(meta: dict, all_shots: list[dict], user_hint: str = "") -> tuple[dict, str]:
    """Use the real local LLM to invent a genuinely new, exhaustive story-advancing next shot."""
    cfg = load_config()
    style_key = meta.get("style_preset", "都市写实微电影")
    style_en = STYLE_PRESETS.get(style_key, STYLE_PRESETS["都市写实微电影"])["en"]
    voice_hint = STYLE_PRESETS.get(style_key, STYLE_PRESETS["都市写实微电影"])["voice_hint"]
    next_idx = len(all_shots) + 1
    directives = list(meta.get("_directives") or [])
    if meta.get("style"):
        directives.append(str(meta["style"]).strip())
    if meta.get("image_requirements"):
        directives.append(str(meta["image_requirements"]).strip())
    visual_bible = meta.get("visual_bible") or {}
    default_sfx = (all_shots[-1].get("sfx_type") if all_shots else "") or detect_sfx(str(meta.get("scene_look", "")))
    if default_sfx not in SFX_CATALOG or default_sfx in ("auto", "none"):
        default_sfx = detect_sfx(str(meta.get("scene_look", "")) + " " + str(meta.get("story", "")))
    history = [
        {
            "shot_id": s["shot_id"],
            "title": s.get("title"),
            "continuity": s.get("continuity"),
            "sfx_type": s.get("sfx_type"),
            "text": s.get("text"),
            "kf_prompt": s.get("kf_prompt", "")[:200],
            "video_prompt": s.get("video_prompt", "")[:160],
        }
        for s in all_shots[-6:]
    ]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a realist live-action film director adding ONE brand-new subsequent shot with EXHAUSTIVE, grounded, unretouched 35mm realism.\n"
                f"{_REALISM_GROUNDING_RULES}\n"
                "- Obey all Global Director Directives and strictly preserve ALL 9 fields of `visual_bible` (including `core_intent_and_subtext` & `spatial_and_physics_rules`).\n"
                "- Do NOT repeat any earlier shot! Introduce a fresh camera angle, compelling visual detail, or meaningful next physical action.\n"
                "- `title` MUST be a concise Chinese shot title (6-12 Chinese characters).\n"
                f"{_EXHAUSTIVE_KF_SPEC}\n"
                f"- {_EXHAUSTIVE_VID_SPEC}\n"
                "- Keep `text` empty (`\"\"`) unless the user explicitly asked for dialogue. Only set `continuity` to `\"chain\"` if this shot starts from the EXACT SAME camera framing/subject as the last frame of the previous shot; otherwise use `\"cut\"`.\n"
                f"- Match `sfx_type` accurately to the scene environment (default scene ambience: `{default_sfx}`) from [rain, wind, city_night, kitchen_steam, ocean, forest, clock, footsteps, crowd, room_tone, none].\n"
                "Return ONLY JSON: {\"title\":\"简短中文镜名\",\"size\":[1024,576],\"is_vo\":true,\"continuity\":\"cut\",\"frames\":90,\"sfx_type\":\"...\",\"text\":\"\",\"logic_note\":\"...\",\"kf_prompt\":\"...\",\"video_prompt\":\"...\"}"
            ),
        },
        {
            "role": "user",
            "content": json.dumps({
                "title": meta.get("title"),
                "style": f"{style_key} ({style_en})",
                "global_directives": directives,
                "visual_bible": visual_bible,
                "character_look": meta.get("character_look"),
                "scene_look": meta.get("scene_look"),
                "story_context": meta.get("story"),
                "recent_shots": history,
                "user_hint_for_next_shot": user_hint or "Advance the visual story naturally with a compelling new cinematic beat.",
            }, ensure_ascii=False),
        },
    ]
    res, backend = _call_llm_json(cfg, messages, max_tokens=2200, temperature=0.7)
    params = meta.get("params") or {}
    if isinstance(res, dict) and res.get("kf_prompt"):
        shot = _normalize_shot(res, next_idx, meta, params.get("res_mode", "smart"), meta.get("speaker", "主角"), voice_hint, default_sfx)
        return shot, backend
    raise RuntimeError("本地大模型未响应，无法 AI 续写下一镜")


def magic_generate_storyboard(meta: dict) -> tuple[list[dict], str]:
    segs, _ = analyze_raw_prompt(meta)
    return build_smart_storyboard_from_annotations(meta, segs)
