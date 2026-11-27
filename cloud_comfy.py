"""Unified ComfyUI + EasyColab Cloud Client for H3 Drama Studio.

Supports seamless switching between:
  - Local ComfyUI (http://127.0.0.1:8188, local disk input/output)
  - EasyColab Cloud GPU ComfyUI (HTTPS Cloudflare tunnel + Basic Auth, remote /upload/image & /view)
  - EasyColab OpenAI-compatible gateway (/v1/chat/completions, /v1/images/generations)
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import mimetypes
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from PIL import Image

STUDIO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = STUDIO_ROOT / "studio_config.json"

_MODEL_CACHE: dict[str, tuple[float, dict[str, list[str]]]] = {}
_REMOTE_UPLOAD_CACHE: set[tuple[str, str, str]] = set()


EXAMPLE_CONFIG_PATH = STUDIO_ROOT / "studio_config.example.json"


def load_cfg() -> dict:
    p = CONFIG_PATH if CONFIG_PATH.is_file() else EXAMPLE_CONFIG_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def normalize_url(url: str) -> str:
    return (url or "").strip().rstrip("/")


def is_remote_url(url: str) -> bool:
    u = normalize_url(url)
    if not u:
        return False
    parsed = urllib.parse.urlparse(u)
    host = (parsed.hostname or "").lower()
    return host not in ("", "127.0.0.1", "localhost", "::1")


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    if is_remote_url(url):
        return urllib.request.build_opener()
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _basic_auth_header(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def read_easycolab_local_settings() -> dict:
    """Read-only lookup of EasyColab desktop settings under %LOCALAPPDATA%\\EasyColab\\settings.json."""
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    settings_path = Path(local_app) / "EasyColab" / "settings.json"
    if not settings_path.is_file():
        return {"found": False, "server_url": "", "admin_password": "", "api_key": ""}
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
    except Exception:
        return {"found": False, "server_url": "", "admin_password": "", "api_key": ""}

    server_url = normalize_url(str(raw.get("colabServerURL") or ""))
    passwords = raw.get("adminPasswordsByURL") if isinstance(raw.get("adminPasswordsByURL"), dict) else {}
    admin_password = ""
    if server_url:
        admin_password = str(passwords.get(server_url) or passwords.get(server_url + "/") or "")
    if not admin_password and len(passwords) == 1:
        admin_password = str(next(iter(passwords.values())) or "")
    api_key = str(raw.get("apiAccessKey") or "").strip()
    return {
        "found": True,
        "server_url": server_url,
        "admin_password": admin_password,
        "api_key": api_key,
    }


def query_easycolab_status(server_url: str, admin_password: str = "", timeout: int = 6) -> dict | None:
    """Query EasyColab /minimax_api/status using Basic Auth without exposing credentials."""
    base = normalize_url(server_url)
    if not base:
        return None
    headers = {"Accept": "application/json", "User-Agent": "DramaStudio/2.0"}
    if admin_password:
        headers["Authorization"] = _basic_auth_header("easycolab", admin_password)
    req = urllib.request.Request(f"{base}/minimax_api/status", headers=headers)
    try:
        with _build_opener(base).open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def start_easycolab_comfyui(cfg: dict, timeout: int = 12) -> tuple[bool, str]:
    """Remotely ask EasyColab backend VM to launch ComfyUI + Cloudflare HTTPS tunnel."""
    ec = cfg.get("easycolab") or {}
    base = normalize_url(ec.get("server_url") or "")
    if not base:
        return False, "尚未填写或同步 EasyColab 云端服务地址（请先在 EasyColab 点击“绑定 -> 唤醒并部署”）"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "DramaStudio/2.0",
    }
    pwd = str(ec.get("comfy_password") or "")
    if pwd:
        headers["Authorization"] = _basic_auth_header(ec.get("comfy_username") or "easycolab", pwd)
    req = urllib.request.Request(
        f"{base}/minimax_api/comfyui/start",
        data=json.dumps({"unload_existing": False, "force_restart": False}).encode("utf-8"),
        headers=headers,
    )
    try:
        with _build_opener(base).open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        comfy = data.get("comfyui") or {}
        pub = normalize_url(str(comfy.get("public_url") or ""))
        if pub:
            return True, f"云端 ComfyUI 已在线：{pub}"
        return True, str(comfy.get("status_message") or "已向 EasyColab 发送云端 ComfyUI 启动指令，请稍候约 20 秒后同步")
    except Exception as exc:
        return False, f"云端 ComfyUI 启动请求失败: {exc}"


def unload_easycolab_models(cfg: dict, timeout: int = 15) -> list[str]:
    """Unload any co-resident LLM/image models on EasyColab L4 before ComfyUI keyframe/render runs."""
    ec = cfg.get("easycolab") or {}
    base = normalize_url(ec.get("server_url") or "")
    pwd = str(ec.get("comfy_password") or "")
    if not base:
        return []
    st = query_easycolab_status(base, pwd, timeout=6)
    loaded = (st or {}).get("loaded_model_ids") or []
    if not loaded:
        return []
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "DramaStudio/2.0",
    }
    if pwd:
        headers["Authorization"] = _basic_auth_header(ec.get("comfy_username") or "easycolab", pwd)
    unloaded: list[str] = []
    for mid in loaded:
        try:
            req = urllib.request.Request(
                f"{base}/minimax_api/unload_model",
                data=json.dumps({"model_id": mid}).encode("utf-8"),
                headers=headers,
            )
            with _build_opener(base).open(req, timeout=timeout):
                unloaded.append(str(mid))
        except Exception:
            pass
    return unloaded


def ensure_easycolab_llm_loaded(cfg: dict, model_id: str = "qwen38_27b_gguf", timeout: int = 180) -> bool:
    """Ensure a cloud LLM (default Qwen3.8-27B) is loaded on EasyColab before 1-click prompt enhancement."""
    ec = cfg.get("easycolab") or {}
    base = normalize_url(ec.get("server_url") or "")
    pwd = str(ec.get("comfy_password") or "")
    if not base:
        return False
    st = query_easycolab_status(base, pwd, timeout=6)
    if st and (st.get("any_model_loaded") or st.get("loaded_model_ids")):
        return True
    # Free ComfyUI VRAM first so cloud LLM fits comfortably on L4 22GB
    free_comfy_vram(cfg, timeout=15)
    time.sleep(1.5)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "DramaStudio/2.0",
    }
    if pwd:
        headers["Authorization"] = _basic_auth_header(ec.get("comfy_username") or "easycolab", pwd)
    try:
        req = urllib.request.Request(
            f"{base}/minimax_api/load_model",
            data=json.dumps({"model_id": model_id, "quantization": "Q4_K_M", "n_ctx": 32768}).encode("utf-8"),
            headers=headers,
        )
        with _build_opener(base).open(req, timeout=30):
            pass
    except Exception:
        return False
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        time.sleep(4.0)
        st2 = query_easycolab_status(base, pwd, timeout=6)
        if st2 and (st2.get("any_model_loaded") or st2.get("loaded_model_ids")):
            return True
    return False


def sync_easycolab_into_cfg(cfg: dict, timeout: int = 4) -> tuple[dict, dict]:
    """Merge local EasyColab settings and live /minimax_api/status into studio_config dict.

    Returns (updated_cfg, safe_summary) where safe_summary NEVER contains secrets.
    """
    ec = cfg.setdefault("easycolab", {})
    llm = cfg.setdefault("llm", {})
    local_ec = read_easycolab_local_settings()

    if ec.get("auto_sync", True):
        if local_ec.get("server_url"):
            ec["server_url"] = local_ec["server_url"]
        if local_ec.get("admin_password"):
            ec["comfy_password"] = local_ec["admin_password"]
        if local_ec.get("api_key"):
            ec["api_key"] = local_ec["api_key"]

    ec.setdefault("comfy_username", "easycolab")
    server_url = normalize_url(ec.get("server_url") or "")
    password = str(ec.get("comfy_password") or "")
    api_key = str(ec.get("api_key") or "")

    status = query_easycolab_status(server_url, password, timeout=timeout) if server_url else None
    comfy_info = (status or {}).get("comfyui") if isinstance(status, dict) else {}
    if not isinstance(comfy_info, dict):
        comfy_info = {}

    comfy_pub = normalize_url(str(comfy_info.get("public_url") or ""))
    if comfy_pub:
        ec["comfy_url"] = comfy_pub
        if cfg.get("compute_mode") == "easycolab_cloud":
            cfg["comfy_url"] = comfy_pub

    if server_url and api_key:
        llm["openai_base_url"] = f"{server_url}/v1"
        llm["openai_api_key"] = api_key
        if not llm.get("openai_model") or llm.get("openai_model") == "gpt-4o-mini":
            llm["openai_model"] = "Qwen/Qwen3.8-27B"

    loaded_details = (status or {}).get("loaded_models_detail") or []
    qwen_loaded = any("qwen" in str(x.get("id", "")).lower() or "qwen" in str(x.get("name", "")).lower() for x in loaded_details if isinstance(x, dict))

    safe_summary = {
        "easycolab_settings_found": bool(local_ec.get("found")),
        "compute_mode": cfg.get("compute_mode", "easycolab_cloud"),
        "server_url": server_url,
        "server_online": bool(status and status.get("ok")),
        "comfy_url": normalize_url(ec.get("comfy_url") or ""),
        "comfy_running": bool(comfy_info.get("is_running", False)),
        "comfy_starting": bool(comfy_info.get("is_starting", False)),
        "comfy_status_message": str(comfy_info.get("status_message") or ""),
        "comfy_queue_running": int(comfy_info.get("queue_running") or 0),
        "comfy_queue_pending": int(comfy_info.get("queue_pending") or 0),
        "gpu_name": str((status or {}).get("gpu_name") or ""),
        "vram_used_gb": float((status or {}).get("vram_used_gb") or 0.0),
        "vram_total_gb": float((status or {}).get("vram_total_gb") or 0.0),
        "qwen_loaded": qwen_loaded,
        "loaded_models": [str(x.get("name") or x.get("id") or "") for x in loaded_details if isinstance(x, dict)],
        "has_password": bool(password),
        "has_api_key": bool(api_key),
    }
    return cfg, safe_summary


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_combo_choices(obj_info: dict, node_name: str, input_key: str) -> list[str]:
    node = obj_info.get(node_name) if isinstance(obj_info, dict) else None
    if not isinstance(node, dict):
        return []
    req = (node.get("input") or {}).get("required") or {}
    spec = req.get(input_key)
    if not isinstance(spec, list) or not spec:
        return []
    first = spec[0]
    if isinstance(first, list):
        return [str(x) for x in first if isinstance(x, (str, int, float))]
    if isinstance(first, dict) and isinstance(first.get("options"), list):
        return [str(x) for x in first["options"]]
    return []


class ComfyClient:
    """Unified ComfyUI HTTP client working identically with local 8188 or EasyColab HTTPS tunnel."""

    def __init__(
        self,
        base_url: str,
        username: str = "easycolab",
        password: str = "",
        comfy_root: Path | None = None,
    ):
        self.base = normalize_url(base_url) or "http://127.0.0.1:8188"
        self.remote = is_remote_url(self.base)
        self.username = username or "easycolab"
        self.password = password or ""
        self.comfy_root = comfy_root
        self.opener = _build_opener(self.base)

    def _headers(self, extra: dict | None = None) -> dict[str, str]:
        h = {"User-Agent": "DramaStudio/2.0"}
        if self.remote and self.password:
            h["Authorization"] = _basic_auth_header(self.username, self.password)
        if extra:
            h.update(extra)
        return h

    def request(self, path: str, data: dict | None = None, timeout: int = 25, retries: int = 2) -> dict:
        body = None if data is None else json.dumps(data).encode("utf-8")
        headers = self._headers({"Content-Type": "application/json"} if body is not None else {})
        can_retry = (data is None) or path.startswith("/free")
        max_tries = (retries + 1) if can_retry else 1
        last_exc: Exception | None = None
        for attempt in range(max_tries):
            req = urllib.request.Request(f"{self.base}{path}", data=body, headers=headers)
            try:
                with self.opener.open(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace").strip()
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in (429, 502, 503, 504) and attempt + 1 < max_tries:
                    time.sleep(1.5 * (attempt + 1))
                    last_exc = RuntimeError(f"ComfyUI HTTP {exc.code}: {detail[:300]}")
                    continue
                raise RuntimeError(f"ComfyUI HTTP {exc.code}: {detail[:300]}") from exc
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_tries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(str(last_exc))

    def wait_ready(self, timeout: int = 180) -> dict:
        end = time.monotonic() + timeout
        last_err: Exception | None = None
        while time.monotonic() < end:
            try:
                return self.request("/system_stats", timeout=8)
            except Exception as exc:
                last_err = exc
                time.sleep(2)
        target = "云端 ComfyUI" if self.remote else "本地 ComfyUI (8188)"
        raise RuntimeError(f"{target} 未就绪 ({last_err})")

    def enqueue(self, prompt: dict) -> str:
        result = self.request("/prompt", {"prompt": prompt, "client_id": str(uuid.uuid4())}, timeout=30)
        if result.get("node_errors"):
            raise RuntimeError(json.dumps(result["node_errors"], ensure_ascii=False))
        return str(result["prompt_id"])

    def wait_job(self, prompt_id: str, timeout: int = 2400) -> dict:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                history = self.request(f"/history/{prompt_id}", timeout=20, retries=1)
                if prompt_id in history:
                    result = history[prompt_id]
                    status = result.get("status", {})
                    if status.get("status_str") == "error":
                        raise RuntimeError(json.dumps(status, ensure_ascii=False))
                    if status.get("completed") or status.get("status_str") == "success":
                        return result
            except RuntimeError as exc:
                # Only abort on genuine ComfyUI execution error, NOT transient tunnel HTTP 502/503/504!
                msg = str(exc)
                if '"status_str": "error"' in msg or '"execution_error"' in msg:
                    raise
            except Exception:
                pass
            time.sleep(2.0)
        raise RuntimeError(f"任务等待超时 ({timeout}s): {prompt_id}")

    def upload_input(self, local_path: Path, subfolder: str) -> str:
        digest = _sha256_file(local_path)
        ext = local_path.suffix.lower() or ".bin"
        hashed_name = f"{digest}{ext}"
        rel = f"{subfolder}/{hashed_name}" if subfolder else hashed_name

        if not self.remote and self.comfy_root is not None:
            dst = self.comfy_root / "input" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file():
                shutil.copy2(local_path, dst)
            return rel

        cache_key = (self.base, subfolder, hashed_name)
        if cache_key in _REMOTE_UPLOAD_CACHE:
            return rel

        boundary = f"----DramaStudioBoundary{uuid.uuid4().hex}"
        mime = mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"
        buf = io.BytesIO()
        for field_name, field_val in (("subfolder", subfolder), ("type", "input"), ("overwrite", "true")):
            if field_name == "subfolder" and not field_val:
                continue
            buf.write(f"--{boundary}\r\n".encode("ascii"))
            buf.write(f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n{field_val}\r\n'.encode("utf-8"))
        buf.write(f"--{boundary}\r\n".encode("ascii"))
        buf.write(
            f'Content-Disposition: form-data; name="image"; filename="{hashed_name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
        )
        buf.write(local_path.read_bytes())
        buf.write(f"\r\n--{boundary}--\r\n".encode("ascii"))
        payload = buf.getvalue()

        headers = self._headers({"Content-Type": f"multipart/form-data; boundary={boundary}"})
        info = None
        last_exc: Exception | None = None
        for attempt in range(3):
            req = urllib.request.Request(f"{self.base}/upload/image", data=payload, headers=headers)
            try:
                with self.opener.open(req, timeout=120) as resp:
                    info = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_exc = RuntimeError(f"ComfyUI remote upload HTTP {exc.code}: {detail[:300]}")
                if exc.code in (429, 502, 503, 504) and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise last_exc from exc
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        if info is None:
            raise RuntimeError(f"ComfyUI remote upload failed: {last_exc}")

        res_name = str(info.get("name") or hashed_name)
        res_sub = str(info.get("subfolder") or "").strip("/")
        _REMOTE_UPLOAD_CACHE.add(cache_key)
        return f"{res_sub}/{res_name}" if res_sub else res_name

    def download_artifacts(self, history: dict, extension: str, cache_dir: Path | None = None) -> list[Path]:
        items: list[dict] = []

        def walk(node):
            if isinstance(node, dict):
                fn = str(node.get("filename") or "")
                if fn.lower().endswith(extension.lower()):
                    items.append(node)
                for child in node.values():
                    walk(child)
            elif isinstance(node, list):
                for child in node:
                    walk(child)

        walk(history.get("outputs", {}))

        found: list[Path] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for it in items:
            fn = str(it.get("filename") or "")
            sub = str(it.get("subfolder") or "")
            typ = str(it.get("type") or "output")
            k = (typ, sub, fn)
            if k in seen_keys:
                continue
            seen_keys.add(k)

            if not self.remote and self.comfy_root is not None:
                folder = self.comfy_root / ("output" if typ == "output" else "temp")
                p = (folder / sub / fn).resolve()
                if not p.is_relative_to(folder.resolve()):
                    raise RuntimeError("输出路径越界")
                if p.is_file():
                    found.append(p)
                continue

            out_dir = cache_dir or (STUDIO_ROOT / "_remote_cache")
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_fn = Path(fn).name
            dst = out_dir / safe_fn
            if dst.exists():
                dst = out_dir / f"{uuid.uuid4().hex[:6]}_{safe_fn}"
            qs = urllib.parse.urlencode({"filename": fn, "subfolder": sub, "type": typ})
            last_dl_err: Exception | None = None
            for attempt in range(3):
                req = urllib.request.Request(f"{self.base}/view?{qs}", headers=self._headers())
                try:
                    with self.opener.open(req, timeout=300) as resp, dst.open("wb") as wf:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            wf.write(chunk)
                    last_dl_err = None
                    break
                except Exception as exc:
                    last_dl_err = exc
                    if attempt < 2:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    raise
            if last_dl_err:
                raise last_dl_err
            found.append(dst)

        return found

    def discover_models(self, force: bool = False) -> dict[str, list[str]]:
        now = time.monotonic()
        cached = _MODEL_CACHE.get(self.base)
        if not force and cached and (now - cached[0]) < 120:
            return cached[1]

        spec_map = {
            "unet": ("/object_info/UNETLoader", "UNETLoader", "unet_name"),
            "lora": ("/object_info/LoraLoaderModelOnly", "LoraLoaderModelOnly", "lora_name"),
            "checkpoint": ("/object_info/CheckpointLoaderSimple", "CheckpointLoaderSimple", "ckpt_name"),
            "clip": ("/object_info/CLIPLoader", "CLIPLoader", "clip_name"),
            "vae": ("/object_info/VAELoader", "VAELoader", "vae_name"),
        }
        discovered: dict[str, list[str]] = {k: [] for k in spec_map}
        for kind, (endpoint, node_name, field) in spec_map.items():
            try:
                info = self.request(endpoint, timeout=10)
                discovered[kind] = _extract_combo_choices(info, node_name, field)
            except Exception:
                discovered[kind] = []
        _MODEL_CACHE[self.base] = (now, discovered)
        return discovered

    def resolve_model_name(self, kind: str, preferred: list[str], fallback: str) -> str:
        avail = self.discover_models().get(kind) or []
        if not avail:
            return fallback
        avail_lower = {x.lower(): x for x in avail}
        avail_base = {Path(x).name.lower(): x for x in avail}
        for cand in preferred:
            c = (cand or "").strip()
            if not c:
                continue
            if c in avail:
                return c
            if c.lower() in avail_lower:
                return avail_lower[c.lower()]
            b = Path(c).name.lower()
            if b in avail_base:
                return avail_base[b]
            for item in avail:
                if b and b in item.lower():
                    return item
        return fallback

    def has_model(self, kind: str, substr: str) -> bool:
        avail = self.discover_models().get(kind) or []
        s = substr.lower()
        return any(s in x.lower() for x in avail)

    def free_vram(self) -> None:
        self.request("/free", {"unload_models": True, "free_memory": True}, timeout=12)


def get_client(cfg: dict | None = None) -> ComfyClient:
    c = dict(cfg) if cfg is not None else load_cfg()
    mode = c.get("compute_mode", "easycolab_cloud")
    ec = c.get("easycolab") or {}
    if mode == "easycolab_cloud":
        if ec.get("auto_sync", True) and not normalize_url(ec.get("comfy_url") or ""):
            c, _ = sync_easycolab_into_cfg(c, timeout=3)
            ec = c.get("easycolab") or {}
        comfy_url = normalize_url(ec.get("comfy_url") or c.get("comfy_url") or "") or "http://127.0.0.1:8188"
    else:
        comfy_url = normalize_url(c.get("comfy_url") or "http://127.0.0.1:8188")

    return ComfyClient(
        base_url=comfy_url,
        username=str(ec.get("comfy_username") or "easycolab"),
        password=str(ec.get("comfy_password") or ""),
        comfy_root=Path(c["comfy_root"]) if c.get("comfy_root") else None,
    )


def request(path: str, data: dict | None = None, cfg: dict | None = None) -> dict:
    return get_client(cfg).request(path, data=data)


def wait_ready(timeout: int = 180, cfg: dict | None = None) -> dict:
    return get_client(cfg).wait_ready(timeout=timeout)


def enqueue(prompt: dict, cfg: dict | None = None) -> str:
    return get_client(cfg).enqueue(prompt)


def wait_job(prompt_id: str, timeout: int = 2400, cfg: dict | None = None) -> dict:
    return get_client(cfg).wait_job(prompt_id, timeout=timeout)


def upload_input(local_path: Path, subfolder: str, cfg: dict | None = None) -> str:
    return get_client(cfg).upload_input(local_path, subfolder)


def download_artifacts(history: dict, extension: str, cache_dir: Path | None = None, cfg: dict | None = None) -> list[Path]:
    return get_client(cfg).download_artifacts(history, extension, cache_dir=cache_dir)


def discover_models(force: bool = False, cfg: dict | None = None) -> dict[str, list[str]]:
    return get_client(cfg).discover_models(force=force)


def resolve_model_name(kind: str, preferred: list[str], fallback: str, cfg: dict | None = None) -> str:
    return get_client(cfg).resolve_model_name(kind, preferred, fallback)


def has_model(kind: str, substr: str, cfg: dict | None = None) -> bool:
    return get_client(cfg).has_model(kind, substr)


def free_comfy_vram(cfg: dict | None = None, timeout: int = 15) -> bool:
    """Ask ComfyUI (cloud or local) to unload cached models and release GPU VRAM cleanly."""
    try:
        get_client(cfg).request("/free", {"unload_models": True, "free_memory": True}, timeout=timeout, retries=1)
        return True
    except Exception:
        return False


def generate_cloud_image_via_easycolab(
    cfg: dict,
    prompt: str,
    width: int,
    height: int,
    out_png: Path,
) -> bool:
    """Try generating high-realism anchor image via EasyColab /v1/images/generations."""
    ec = cfg.get("easycolab") or {}
    server_url = normalize_url(ec.get("server_url") or "")
    api_key = str(ec.get("api_key") or (cfg.get("llm") or {}).get("openai_api_key") or "").strip()
    if not server_url or not api_key:
        return False

    opener = _build_opener(server_url)
    for model_id in ("MiniMaxAI/MiniMax-H3-Image", "Qwen/Qwen-Image-2.1"):
        try:
            payload = {
                "model": model_id,
                "prompt": prompt,
                "size": f"{width}x{height}",
                "n": 1,
                "response_format": "b64_json",
            }
            req = urllib.request.Request(
                f"{server_url}/v1/images/generations",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "DramaStudio/2.0",
                },
            )
            with opener.open(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data") or []
            if not items:
                continue
            item = items[0]
            if item.get("b64_json"):
                raw_bytes = base64.b64decode(item["b64_json"])
            elif item.get("url"):
                with opener.open(str(item["url"]), timeout=60) as ir:
                    raw_bytes = ir.read()
            else:
                continue
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            if im.size != (width, height):
                im = im.resize((width, height), Image.Resampling.LANCZOS)
            out_png.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_png)
            print(f"[Anchor] Cloud {model_id} generated -> {out_png}", flush=True)
            return True
        except Exception as exc:
            print(f"[Anchor] Cloud image gateway ({model_id}) skipped: {exc}", flush=True)
    return False
