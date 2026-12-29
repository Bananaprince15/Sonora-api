import base64
import importlib.util
import os
import shutil
import traceback
from fastapi import FastAPI, HTTPException, Query
import yt_dlp

app = FastAPI()

COOKIES_PATH = "/tmp/cookies.txt"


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
    if os.path.exists("cookies.txt"):
        return "cookies.txt"
    return None


ACTIVE_COOKIES = load_cookies_from_env()


def get_ydl_opts(flat: bool = False, ignore_no_formats: bool = False) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": False,
        "skip_download": True,
        "extract_flat": flat,
        "cachedir": "/tmp/yt-dlp-cache",
    }
    if ignore_no_formats:
        opts["ignore_no_formats_error"] = True
    if not flat:
        opts["format"] = "bestaudio/best"
    if ACTIVE_COOKIES and os.path.exists(ACTIVE_COOKIES):
        opts["cookiefile"] = ACTIVE_COOKIES
    return opts


def extract_audio_streams(info: dict | None) -> list[dict]:
    audio_streams = []
    for f in (info or {}).get("formats", []) or []:
        if (
            f.get("vcodec") == "none"
            and f.get("acodec") not in (None, "none")
            and f.get("url")
        ):
            raw_abr = f.get("abr") or f.get("tbr") or 128
            try:
                bitrate = int(float(raw_abr) * 1000)
            except (TypeError, ValueError):
                bitrate = 128000
            ext = f.get("ext") or "m4a"
            mime_ext = "mp4" if ext == "m4a" else ext
            audio_streams.append({
                "url": f["url"],
                "mimeType": f"audio/{mime_ext}",
                "bitrate": bitrate,
                "codec": f.get("acodec") or "mp4a.40.2",
            })
    audio_streams.sort(key=lambda x: x["bitrate"], reverse=True)
    return audio_streams


@app.get("/")
def health():
    version = getattr(getattr(yt_dlp, "version", None), "__version__", "unknown")
    return {
        "status": "ok",
        "yt_dlp": version,
        "deno_on_path": shutil.which("deno") is not None,
        "deno_pkg_installed": importlib.util.find_spec("deno") is not None,
        "cookies_loaded": bool(ACTIVE_COOKIES and os.path.exists(ACTIVE_COOKIES)),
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
def streams(track_id: str):
    try:
        with yt_dlp.YoutubeDL(get_ydl_opts(flat=False, ignore_no_formats=True)) as ydl:
            info = ydl.extract_info(
                f"https://www.youtube.com/watch?v={track_id}",
                download=False,
            )
        audio_streams = extract_audio_streams(info)
        if not audio_streams:
            available = [
                f"{f.get('format_id')} ({f.get('ext')}, v={f.get('vcodec')}, a={f.get('acodec')}, url={bool(f.get('url'))})"
                for f in ((info or {}).get("formats") or [])
            ]
            raise HTTPException(
                status_code=404,
                detail=f"No audio streams found. Available formats: {available[:12]}",
            )
        return {"audioStreams": audio_streams}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/debug/{track_id}")
def debug_formats(track_id: str):
    try:
        with yt_dlp.YoutubeDL(get_ydl_opts(flat=False, ignore_no_formats=True)) as ydl:
            info = ydl.extract_info(
                f"https://www.youtube.com/watch?v={track_id}",
                download=False,
            )
        formats = [
            {
                "id": f.get("format_id"),
                "ext": f.get("ext"),
                "vcodec": f.get("vcodec"),
                "acodec": f.get("acodec"),
                "abr": f.get("abr"),
                "has_url": bool(f.get("url")),
            }
            for f in ((info or {}).get("formats") or [])
        ]
        return {
            "title": (info or {}).get("title"),
            "format_count": len(formats),
            "audio_count": len(extract_audio_streams(info)),
            "formats": formats,
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
