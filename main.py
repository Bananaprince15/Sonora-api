import asyncio
import base64
import importlib.util
import os
import re
import shutil
import threading
import time
import traceback
from urllib.parse import quote, urlparse

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
import httpx
import yt_dlp

app = FastAPI()

COOKIES_PATH = "/tmp/cookies.txt"
TRACK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")
CACHE_TTL_SECONDS = 1800
MAX_CACHE_ITEMS = 150

_INFO_CACHE: dict[str, tuple[float, dict]] = {}
_CACHE_LOCK = threading.Lock()


class CaptureLogger:
    def __init__(self, limit: int = 80):
        self.messages: list[str] = []
        self.limit = limit

    def _add(self, level: str, msg: str) -> None:
        text = str(msg).strip()
        if not text:
            return
        if len(self.messages) < self.limit:
            self.messages.append(f"[{level}] {text}")

    def debug(self, msg: str) -> None:
        self._add("debug", msg)

    def warning(self, msg: str) -> None:
        self._add("warning", msg)

    def error(self, msg: str) -> None:
        self._add("error", msg)


def find_deno_executable() -> str | None:
    on_path = shutil.which("deno")
    if on_path:
        return on_path
    try:
        import deno  # type: ignore

        candidate = deno.find_deno_bin()
        if candidate and os.path.exists(candidate):
            return candidate
    except Exception:
        traceback.print_exc()
    return None


def load_cookies_from_env() -> str | None:
    b64_cookies = os.environ.get("YT_COOKIES_B64", "").strip()
    if b64_cookies:
        try:
            decoded = base64.b64decode(b64_cookies)
            with open(COOKIES_PATH, "wb") as f:
                f.write(decoded)
            return COOKIES_PATH
        except Exception:
            traceback.print_exc()

    raw_cookies = os.environ.get("YT_COOKIES", "").strip()
    if raw_cookies:
        try:
            with open(COOKIES_PATH, "w", encoding="utf-8") as f:
                f.write(raw_cookies)
            return COOKIES_PATH
        except Exception:
            traceback.print_exc()

    if os.path.exists("cookies.txt"):
        return "cookies.txt"
    return None


DENO_BIN = find_deno_executable()
ACTIVE_COOKIES = load_cookies_from_env()


def validate_track_id(track_id: str) -> str:
    cleaned = track_id.strip()
    if not TRACK_ID_RE.match(cleaned):
        raise HTTPException(status_code=400, detail="Invalid track_id")
    return cleaned


def is_allowed_stream_url(url: str) -> bool:
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme != "https":
        return False
    if (
        hostname == "manifest.googlevideo.com"
        or "/api/manifest/" in parsed.path
        or ".m3u8" in parsed.path
    ):
        return False
    return hostname == "googlevideo.com" or hostname.endswith(".googlevideo.com")


def get_ydl_opts(
    flat: bool = False,
    ignore_no_formats: bool = False,
    logger: CaptureLogger | None = None,
    verbose: bool = False,
) -> dict:
    opts: dict = {
        "quiet": not verbose,
        "verbose": verbose,
        "no_warnings": False,
        "skip_download": True,
        "extract_flat": flat,
        "cachedir": "/tmp/yt-dlp-cache",
        "source_address": "0.0.0.0",
    }
    if DENO_BIN:
        opts["js_runtimes"] = {"deno": {"path": DENO_BIN}}
    if logger is not None:
        opts["logger"] = logger
    if ignore_no_formats:
        opts["ignore_no_formats_error"] = True
    if not flat:
        opts["format"] = "bestaudio/best"
    if ACTIVE_COOKIES and os.path.exists(ACTIVE_COOKIES):
        opts["cookiefile"] = ACTIVE_COOKIES
    return opts


def clear_track_cache(track_id: str) -> None:
    with _CACHE_LOCK:
        _INFO_CACHE.pop(track_id, None)


def build_audio_candidates(info: dict | None) -> list[dict]:
    seen_itags: set[str] = set()
    audio_only: list[dict] = []
    muxed_fallback: list[dict] = []

    for f in (info or {}).get("formats", []) or []:
        url = f.get("url")
        if not url or not is_allowed_stream_url(url):
            continue
        if f.get("acodec") in (None, "none"):
            continue
        ext = (f.get("ext") or "m4a").lower()
        if ext == "mhtml":
            continue
        protocol = (f.get("protocol") or "").lower()
        if protocol not in ("", "http", "https"):
            continue

        is_audio_only = f.get("vcodec") == "none"
        if not is_audio_only and ext != "mp4":
            continue

        acodec = str(f.get("acodec") or "")
        if is_audio_only:
            if ext in ("m4a", "mp4") or "mp4a" in acodec.lower():
                mime_type = "audio/mp4"
                mime_priority = 0
            elif ext == "webm" or "opus" in acodec.lower():
                mime_type = "audio/webm"
                mime_priority = 1
            else:
                mime_type = f"audio/{ext}"
                mime_priority = 2
        else:
            mime_type = "audio/mp4"
            mime_priority = 3

        raw_abr = f.get("abr") or f.get("tbr") or 128
        try:
            bitrate = int(float(raw_abr) * 1000)
        except (TypeError, ValueError):
            bitrate = 128000

        itag = str(f.get("format_id") or "")
        if itag and itag in seen_itags:
            continue
        if itag:
            seen_itags.add(itag)

        raw_headers = f.get("http_headers") or {}
        safe_headers = {
            k: str(v)
            for k, v in raw_headers.items()
            if k.lower() in ("user-agent", "referer", "origin", "accept", "accept-language")
        }

        entry = {
            "itag": itag,
            "url": url,
            "ext": ext,
            "mimeType": mime_type,
            "mime_priority": mime_priority,
            "bitrate": bitrate,
            "codec": acodec or "mp4a.40.2",
            "quality": f"{max(1, round(bitrate / 1000))} kbps",
            "sampleRate": f.get("asr"),
            "http_headers": safe_headers,
            "muxed": not is_audio_only,
        }
        if is_audio_only:
            audio_only.append(entry)
        else:
            muxed_fallback.append(entry)

    candidates = audio_only if audio_only else muxed_fallback
    candidates.sort(
        key=lambda c: (
            c["mime_priority"],
            0 if 96000 <= c["bitrate"] <= 200000 else 1,
            -c["bitrate"],
        )
    )
    return candidates


def get_track_info(
    track_id: str,
    force_refresh: bool = False,
    logger: CaptureLogger | None = None,
    verbose: bool = False,
) -> dict:
    now = time.time()
    if not force_refresh and not verbose:
        with _CACHE_LOCK:
            cached = _INFO_CACHE.get(track_id)
            if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
                return cached[1]

    with yt_dlp.YoutubeDL(
        get_ydl_opts(flat=False, ignore_no_formats=True, logger=logger, verbose=verbose)
    ) as ydl:
        info = (
            ydl.extract_info(
                f"https://www.youtube.com/watch?v={track_id}",
                download=False,
            )
            or {}
        )

    # Only cache extractions that actually produced usable audio candidates.
    if build_audio_candidates(info):
        with _CACHE_LOCK:
            if len(_INFO_CACHE) >= MAX_CACHE_ITEMS:
                expired_keys = [
                    k for k, (ts, _) in _INFO_CACHE.items() if (now - ts) >= CACHE_TTL_SECONDS
                ]
                for k in expired_keys:
                    _INFO_CACHE.pop(k, None)
                if len(_INFO_CACHE) >= MAX_CACHE_ITEMS:
                    oldest_key = min(_INFO_CACHE, key=lambda k: _INFO_CACHE[k][0])
                    _INFO_CACHE.pop(oldest_key, None)
            _INFO_CACHE[track_id] = (now, info)

    return info


def pick_candidate(candidates: list[dict], itag: str | None) -> dict:
    if itag:
        for c in candidates:
            if c["itag"] == itag:
                return c
    return candidates[0]


def get_base_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or request.url.netloc
    )
    if host and not host.startswith(("localhost", "127.0.0.1")) and proto == "http":
        proto = "https"
    return f"{proto}://{host}".rstrip("/")


@app.get("/")
def health():
    version = getattr(getattr(yt_dlp, "version", None), "__version__", "unknown")
    return {
        "status": "ok",
        "yt_dlp": version,
        "deno_bin": DENO_BIN,
        "deno_pkg_installed": importlib.util.find_spec("deno") is not None,
        "cookies_loaded": bool(ACTIVE_COOKIES and os.path.exists(ACTIVE_COOKIES)),
        "proxy_enabled": True,
    }


@app.get("/search")
def search(q: str = Query(...), filter: str = "music_songs"):
    try:
        with yt_dlp.YoutubeDL(get_ydl_opts(flat=True)) as ydl:
            data = ydl.extract_info(f"ytsearch12:{q}", download=False)
        items = []
        for entry in (data or {}).get("entries", []) or []:
            vid = entry.get("id") if entry else None
            if not vid:
                continue
            thumbs = entry.get("thumbnails") or []
            thumb = (
                thumbs[-1].get("url")
                if thumbs and isinstance(thumbs[-1], dict) and thumbs[-1].get("url")
                else f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
            )
            items.append({
                "url": f"/watch?v={vid}",
                "title": entry.get("title") or "Unknown",
                "uploaderName": entry.get("uploader") or entry.get("channel") or "Unknown",
                "duration": int(entry.get("duration") or 0),
                "thumbnail": thumb,
            })
        return {"items": items}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/streams/{track_id}")
def streams(track_id: str, request: Request, direct: bool = False):
    clean_id = validate_track_id(track_id)
    cap = CaptureLogger(limit=40)
    try:
        info = get_track_info(clean_id, logger=cap)
        candidates = build_audio_candidates(info)
        if not candidates:
            warnings_or_errors = [
                m for m in cap.messages if m.startswith(("[warning]", "[error]"))
            ][-6:]
            raise HTTPException(
                status_code=404,
                detail={
                    "message": "No usable audio streams found",
                    "yt_dlp_issues": warnings_or_errors,
                },
            )

        base_url = get_base_url(request)
        audio_streams = []

        if not direct:
            for c in candidates[:3]:
                proxy_url = f"{base_url}/proxy/{clean_id}"
                if c["itag"]:
                    proxy_url += f"?itag={quote(c['itag'], safe='')}"
                audio_streams.append({
                    "url": proxy_url,
                    "mimeType": c["mimeType"],
                    "bitrate": c["bitrate"],
                    "codec": c["codec"],
                    "quality": c["quality"],
                    "itag": c["itag"],
                    "proxied": True,
                })

        for c in candidates[:2]:
            audio_streams.append({
                "url": c["url"],
                "mimeType": c["mimeType"],
                "bitrate": c["bitrate"],
                "codec": c["codec"],
                "quality": c["quality"],
                "itag": c["itag"],
                "proxied": False,
            })

        return {
            "title": info.get("title") or "Unknown",
            "uploader": info.get("uploader") or info.get("channel") or "Unknown",
            "duration": int(info.get("duration") or 0),
            "audioStreams": audio_streams,
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.api_route("/proxy/{track_id}", methods=["GET", "HEAD"])
async def proxy_audio(track_id: str, request: Request, itag: str | None = None):
    clean_id = validate_track_id(track_id)
    upstream_method = "HEAD" if request.method == "HEAD" else "GET"
    req_range = request.headers.get("range")

    for attempt in (0, 1):
        try:
            info = await asyncio.to_thread(get_track_info, clean_id, attempt == 1)
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))

        candidates = build_audio_candidates(info)
        if not candidates:
            raise HTTPException(status_code=404, detail="No usable audio streams available")

        candidate = pick_candidate(candidates, itag)
        upstream_headers = dict(candidate["http_headers"])
        upstream_headers["Accept-Encoding"] = "identity"
        if req_range:
            upstream_headers["Range"] = req_range

        client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=12.0, read=30.0, write=30.0, pool=12.0),
            follow_redirects=True,
        )
        try:
            req = client.build_request(upstream_method, candidate["url"], headers=upstream_headers)
            resp = await client.send(req, stream=True)
        except httpx.HTTPError as e:
            await client.aclose()
            raise HTTPException(status_code=502, detail=f"Upstream connection failed: {e}")

        if resp.status_code in (403, 410) and attempt == 0:
            await resp.aclose()
            await client.aclose()
            clear_track_cache(clean_id)
            continue

        if resp.status_code >= 400:
            status = resp.status_code
            await resp.aclose()
            await client.aclose()
            raise HTTPException(status_code=status, detail=f"Upstream audio host returned HTTP {status}")

        resp_headers: dict[str, str] = {"cache-control": "no-store"}
        for h in ("content-length", "content-range", "accept-ranges"):
            val = resp.headers.get(h)
            if val:
                resp_headers[h] = val
        resp_headers.setdefault("accept-ranges", "bytes")

        raw_ct = resp.headers.get("content-type") or candidate["mimeType"]
        media_type = raw_ct.split(";")[0].strip() or candidate["mimeType"]

        if request.method == "HEAD":
            status = resp.status_code
            await resp.aclose()
            await client.aclose()
            return Response(status_code=status, headers=resp_headers, media_type=media_type)

        async def stream_body():
            try:
                async for chunk in resp.aiter_bytes(chunk_size=65536):
                    if chunk:
                        yield chunk
            finally:
                await resp.aclose()
                await client.aclose()

        return StreamingResponse(
            stream_body(),
            status_code=resp.status_code,
            headers=resp_headers,
            media_type=media_type,
        )

    raise HTTPException(status_code=502, detail="Failed to stream audio after refresh")


@app.get("/debug/{track_id}")
def debug_formats(track_id: str):
    clean_id = validate_track_id(track_id)
    cap = CaptureLogger(limit=100)
    version = getattr(getattr(yt_dlp, "version", None), "__version__", "unknown")
    info: dict = {}
    err: str | None = None

    try:
        info = get_track_info(clean_id, force_refresh=True, logger=cap, verbose=True)
    except Exception as e:
        err = str(e)
        traceback.print_exc()

    raw_formats = [
        {
            "id": f.get("format_id"),
            "ext": f.get("ext"),
            "protocol": f.get("protocol"),
            "vcodec": f.get("vcodec"),
            "acodec": f.get("acodec"),
            "abr": f.get("abr"),
        }
        for f in ((info or {}).get("formats") or [])
    ]
    candidates = build_audio_candidates(info)
    return {
        "yt_dlp": version,
        "deno_bin": DENO_BIN,
        "cookies_loaded": bool(ACTIVE_COOKIES and os.path.exists(ACTIVE_COOKIES)),
        "title": info.get("title"),
        "error": err,
        "format_count": len(raw_formats),
        "usable_audio_count": len(candidates),
        "top_pick": (
            {
                "itag": candidates[0]["itag"],
                "mimeType": candidates[0]["mimeType"],
                "bitrate": candidates[0]["bitrate"],
                "muxed": candidates[0]["muxed"],
            }
            if candidates
            else None
        ),
        "yt_dlp_logs": cap.messages,
        "formats": raw_formats[:20],
    }
