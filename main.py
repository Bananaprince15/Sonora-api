import os
from fastapi import FastAPI, HTTPException, Query
import yt_dlp

app = FastAPI()

def get_ydl_opts(flat: bool = False) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": flat,
        "extractor_args": {"youtube": {"player_client": ["android", "ios", "web"]}},
    }
    # Optional: if Render's IP gets bot-checked by YouTube, add a cookies.txt Secret File
    if os.path.exists("cookies.txt"):
        opts["cookiefile"] = "cookies.txt"
    return opts

@app.get("/")
def health():
    return {"status": "ok"}

@app.get("/search")
def search(q: str = Query(...), filter: str = "music_songs"):
    try:
        with yt_dlp.YoutubeDL(get_ydl_opts(flat=True)) as ydl:
            data = ydl.extract_info(f"ytsearch12:{q}", download=False)
        items = []
        for entry in data.get("entries", []):
            vid = entry.get("id")
            if not vid:
                continue
            thumbs = entry.get("thumbnails") or []
            thumb = thumbs[-1].get("url") if thumbs else f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
            items.append({
                "url": f"/watch?v={vid}",
                "title": entry.get("title", "Unknown"),
                "uploaderName": entry.get("uploader") or entry.get("channel") or "Unknown",
                "duration": int(entry.get("duration") or 0),
                "thumbnail": thumb,
            })
        return {"items": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/streams/{track_id}")
def streams(track_id: str):
    try:
        with yt_dlp.YoutubeDL(get_ydl_opts(flat=False)) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={track_id}", download=False)
        audio_streams = []
        for f in info.get("formats", []):
            if f.get("vcodec") == "none" and f.get("acodec") != "none" and f.get("url"):
                abr = f.get("abr") or f.get("tbr") or 128
                ext = f.get("ext", "m4a")
                audio_streams.append({
                    "url": f["url"],
                    "mimeType": f"audio/{'mp4' if ext == 'm4a' else ext}",
                    "bitrate": int(abr * 1000),
                    "codec": f.get("acodec", "mp4a.40.2"),
                })
        if not audio_streams:
            raise HTTPException(status_code=404, detail="No audio streams found")
        audio_streams.sort(key=lambda x: x["bitrate"], reverse=True)
        return {"audioStreams": audio_streams}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
