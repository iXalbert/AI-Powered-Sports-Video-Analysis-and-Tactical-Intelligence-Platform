import os
import yt_dlp


def download_youtube_video(url: str, output_path: str, browser: str = "chrome") -> str:
    """
    Descarcă un videoclip YouTube în format MP4 folosind mai întâi clienții
    mobili (android/ios) pentru a evita eroarea HTTP 403, iar ca fallback
    folosește cookies din browserele instalate pe macOS.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    base_opts = {
        "format": "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4][height<=720]/best",
        "outtmpl": output_path,
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "overwrites": True,
    }

    # Strategii ordonate: clienții android/ios evită aproape mereu HTTP 403 fără cookies
    attempts = [
        {"extractor_args": {"youtube": {"player_client": ["android", "ios"]}}},
        {"extractor_args": {"youtube": {"player_client": ["web_creator", "android"]}}},
        {"cookiesfrombrowser": (browser,)},
        {"cookiesfrombrowser": ("safari",)},
        {"cookiesfrombrowser": ("brave",)},
        {"cookiesfrombrowser": ("firefox",)},
        {},
    ]

    last_error = None

    for extra_opts in attempts:
        opts = {**base_opts, **extra_opts}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                return info.get("title", "YouTube Match Clip")
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(
        f"Nu s-a putut descărca clipul YouTube. Asigură-te că yt-dlp este actualizat (pip install -U yt-dlp). Detalii: {last_error}"
    )