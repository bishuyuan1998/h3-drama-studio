"""Real-world high-resolution photographic reference retriever for H3 Drama Studio.

Searches free, open-license real photography (Wikimedia Commons + Openverse) for
environmental architecture, motivated lighting, props, and fabric/material realism,
then saves crisp local reference images under `projects/<proj>/anchors/web_ref_*.jpg`
for multi-reference conditioning in MiniMax-H3-Image (`<Picture 2>`, `<Picture 3>`).
"""

from __future__ import annotations

import io
import json
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image

try:
    import cv2
    import numpy as np
except Exception:
    cv2 = None
    np = None

USER_AGENT = "H3DramaStudio/2.0 (Open-Source Cinema Workbench)"
_YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
_BLOCKED_TERMS = re.compile(
    r"\b(?:nsfw|nude|naked|porn|erotic|explicit|lingerie|bikini|underwear|svg|logo|icon|map|diagram|chart|flag|screenshot|banner|watermark|shutterstock|getty|"
    r"portrait|person|people|man|woman|male|female|girl|boy|chap|lady|gentleman|family|child|kid|couple|bride|groom|tourist|pedestrian|"
    r"model|crowd|selfie|face|wedding|costume|fashion|cosplay|actor|actress|singer)\b",
    re.I,
)


def _contains_prominent_face(im: Image.Image) -> bool:
    """Reject web reference photos containing people/faces so <Picture 2> never leaks unrelated clothes onto <Subject 1>."""
    if cv2 is None or np is None:
        return False
    try:
        arr = np.array(im.convert("RGB"))
        h, w = arr.shape[:2]
        if max(h, w) > 960:
            scale = 960.0 / max(h, w)
            arr = cv2.resize(arr, (int(round(w * scale)), int(round(h * scale))))
            h, w = arr.shape[:2]

        if hasattr(cv2, "FaceDetectorYN"):
            local_onnx = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
            ascii_onnx = Path(tempfile.gettempdir()) / "h3_studio_yunet_2023mar.onnx"
            if not local_onnx.is_file():
                local_onnx.parent.mkdir(parents=True, exist_ok=True)
                req = urllib.request.Request(_YUNET_URL, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    local_onnx.write_bytes(resp.read())
            if local_onnx.is_file() and (not ascii_onnx.is_file() or ascii_onnx.stat().st_size != local_onnx.stat().st_size):
                shutil.copy2(local_onnx, ascii_onnx)
            if ascii_onnx.is_file():
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                det = cv2.FaceDetectorYN.create(str(ascii_onnx), "", (w, h), 0.60, 0.3, 15)
                _, faces = det.detect(bgr)
                return faces is not None and len(faces) > 0

        if hasattr(cv2, "CascadeClassifier"):
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            xml_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml")
            if Path(xml_path).is_file():
                det = cv2.CascadeClassifier(xml_path)
                faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(42, 42))
                return len(faces) > 0
    except Exception:
        return False
    return False


def _http_get_json(url: str, timeout: int = 12) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.build_opener().open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_download_image(url: str, timeout: int = 20, min_side: int = 420) -> Image.Image | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.build_opener().open(req, timeout=timeout) as resp:
        raw = resp.read(15 * 1024 * 1024)
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = im.size
    if min(w, h) < min_side:
        return None
    aspect = max(w / h, h / w)
    if aspect > 2.6:
        return None
    return im


def _sanitize_query(q: str) -> str:
    clean = re.sub(r"[^\w\s\-]", " ", (q or "")).strip()
    clean = _BLOCKED_TERMS.sub("", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:100]


def search_openverse(query: str, limit: int = 8) -> list[dict]:
    q = _sanitize_query(query)
    if not q:
        return []
    url = (
        "https://api.openverse.org/v1/images/?"
        f"q={urllib.parse.quote(q)}&page_size={limit}&mature=false&extension=jpg"
    )
    try:
        data = _http_get_json(url, timeout=12)
    except Exception:
        return []
    out = []
    for item in data.get("results") or []:
        w = int(item.get("width") or 0)
        h = int(item.get("height") or 0)
        img_url = str(item.get("url") or "").strip()
        thumb_url = str(item.get("thumbnail") or "").strip()
        src = str(item.get("source") or "openverse").lower()
        title = str(item.get("title") or "")
        if not (img_url or thumb_url) or w < 700 or h < 450 or _BLOCKED_TERMS.search(title + " " + img_url):
            continue
        out.append({
            "url": img_url,
            "thumb_url": thumb_url,
            "width": w,
            "height": h,
            "title": title[:80],
            "source": f"openverse:{src}",
            "query": q,
            "prefer_direct": "staticflickr.com" not in img_url.lower(),
        })
    return out


def search_wikimedia(query: str, limit: int = 6) -> list[dict]:
    q = _sanitize_query(query)
    if not q:
        return []
    search_str = f"filetype:bitmap {q}"
    url = (
        "https://commons.wikimedia.org/w/api.php?"
        "action=query&generator=search&gsrnamespace=6"
        f"&gsrsearch={urllib.parse.quote(search_str)}&gsrlimit={limit}"
        "&prop=imageinfo&iiprop=url|size|mime&iiurlwidth=1920&format=json"
    )
    try:
        data = _http_get_json(url, timeout=10)
    except Exception:
        return []
    pages = (data.get("query") or {}).get("pages") or {}
    out = []
    for p in pages.values():
        title = str(p.get("title") or "")
        info = (p.get("imageinfo") or [{}])[0]
        mime = str(info.get("mime") or "").lower()
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        img_url = str(info.get("thumburl") or info.get("url") or "").strip()
        if not img_url or w < 800 or h < 500 or _BLOCKED_TERMS.search(title):
            continue
        out.append({
            "url": img_url,
            "width": w,
            "height": h,
            "title": title.replace("File:", "")[:80],
            "source": "wikimedia",
            "query": q,
        })
    return out


def fetch_real_references(
    project_dir: Path,
    queries: list[str],
    max_refs: int = 2,
    max_side: int = 1920,
) -> list[dict]:
    """Fetch up to `max_refs` high-resolution real photographs into `project_dir/anchors/web_ref_*.jpg`."""
    anchors_dir = project_dir / "anchors"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    clean_queries = [_sanitize_query(q) for q in (queries or []) if _sanitize_query(q)]
    if not clean_queries:
        return []

    saved: list[dict] = []
    seen_urls: set[str] = set()

    for idx, q in enumerate(clean_queries[: max_refs + 2], 1):
        if len(saved) >= max_refs:
            break
        q_variants = [q]
        words = [
            w for w in q.split()
            if w.lower() not in ("photography", "photo", "cinematic", "realistic", "detailed", "35mm", "film", "warm", "light", "late")
        ]
        if len(words) >= 3:
            sq = " ".join(words[:4])
            if sq != q:
                q_variants.append(sq)
        if len(words) >= 2:
            sq2 = " ".join(words[:2])
            if sq2 not in q_variants:
                q_variants.append(sq2)

        got_one = False
        for qv in q_variants:
            if got_one:
                break
            candidates = search_openverse(qv, limit=8) + search_wikimedia(qv, limit=5)
            # Prioritize non-Flickr high-res sources first, then Openverse thumbnail CDN fallback
            candidates.sort(
                key=lambda c: (
                    bool(c.get("prefer_direct", True)),
                    c["width"] >= 1024,
                    c["width"] >= c["height"],
                    min(c["width"], 2400),
                ),
                reverse=True,
            )
            for cand in candidates:
                urls_to_try = []
                if cand.get("prefer_direct", True) and cand.get("url"):
                    urls_to_try.append((cand["url"], 480))
                if cand.get("thumb_url"):
                    urls_to_try.append((cand["thumb_url"] + ("&full_size=true" if "?" in cand["thumb_url"] else "?full_size=true"), 420))
                    urls_to_try.append((cand["thumb_url"], 360))
                if not cand.get("prefer_direct", True) and cand.get("url"):
                    urls_to_try.append((cand["url"], 480))

                for u, min_s in urls_to_try:
                    if not u or u in seen_urls:
                        continue
                    seen_urls.add(u)
                    try:
                        im = _http_download_image(u, timeout=16, min_side=min_s)
                        if im is None:
                            continue
                        if _contains_prominent_face(im):
                            print(f"[RefRetriever] Skip face/person image to prevent outfit contamination: {cand['title'][:50]}", flush=True)
                            continue
                        if max(im.size) > max_side:
                            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                        fname = f"web_ref_{len(saved) + 1:02d}.jpg"
                        out_path = anchors_dir / fname
                        im.save(out_path, format="JPEG", quality=93, subsampling=0)
                        saved.append({
                            "filename": fname,
                            "query": qv,
                            "source": cand["source"],
                            "title": cand["title"],
                            "size": list(im.size),
                        })
                        print(f"[RefRetriever] Saved {fname} ({im.size[0]}x{im.size[1]}) from {cand['source']} for query={qv!r}", flush=True)
                        got_one = True
                        break
                    except Exception as exc:
                        print(f"[RefRetriever] Skip {u[:65]}: {exc}", flush=True)
                        continue
                if got_one:
                    break
    return saved
