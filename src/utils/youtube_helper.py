import re
import sys
from urllib.parse import parse_qs, urlparse

import yaml
from youtube_transcript_api import YouTubeTranscriptApi

from src.exception import CustomException
from src.logger import logging

with open("config/config.yaml") as f:
    config = yaml.safe_load(f)

LANGUAGES = config["youtube"]["language"]
MAX_CHARS = config["youtube"]["max_chars"]

YOUTUBE_HOSTS = {"www.youtube.com", "youtube.com", "m.youtube.com", "youtu.be"}
YT_VIDEO_ID_REGEX = re.compile(r"^[a-zA-Z0-9_-]{11}$")


def is_youtube_url(url: str) -> bool:
    """Check whether a string is a valid YouTube URL from official domains."""
    try:
        clean = (url or "").strip()
        if not clean.startswith(("http://", "https://")):
            clean = "https://" + clean
        parsed = urlparse(clean)
        return (parsed.scheme in ("http", "https")) and (parsed.hostname in YOUTUBE_HOSTS)
    except Exception as e:
        logging.error("Error while checking YouTube URL: %s", e)
        return False


def extract_video_id(url: str) -> str:
    """Extract and strictly validate the canonical 11-character YouTube video ID."""
    try:
        clean = (url or "").strip()
        if not clean.startswith(("http://", "https://")):
            clean = "https://" + clean

        parsed = urlparse(clean)
        if parsed.hostname not in YOUTUBE_HOSTS:
            raise ValueError(f"URL hostname '{parsed.hostname}' is not a permitted YouTube domain.")

        video_id = None
        if parsed.hostname == "youtu.be":
            video_id = parsed.path.lstrip("/").split("/")[0].split("?")[0]
        elif parsed.hostname in ("www.youtube.com", "youtube.com", "m.youtube.com"):
            if parsed.path.startswith("/shorts/"):
                parts = parsed.path.strip("/").split("/")
                video_id = parts[1] if len(parts) > 1 else None
            elif parsed.path.startswith("/embed/"):
                parts = parsed.path.strip("/").split("/")
                video_id = parts[1] if len(parts) > 1 else None
            else:
                query = parse_qs(parsed.query)
                video_id = query.get("v", [None])[0]

        if not video_id or not YT_VIDEO_ID_REGEX.match(video_id):
            raise ValueError(f"Invalid or missing 11-character YouTube video ID in URL: {url}")

        logging.info("Extracted and validated YouTube video ID: %s from %s", video_id, url)
        return video_id
    except Exception as e:
        logging.error("Error while extracting YouTube video ID: %s", e)
        raise CustomException(e, sys)


def format_timestamp(seconds: float) -> str:
    total_seconds = max(int(seconds), 0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_transcript_segments(url: str) -> list[dict[str, str | float]]:
    """Fetch transcript chunks with timestamps preserved."""
    try:
        video_id = extract_video_id(url)
        logging.info("Fetching transcript for video: %s", video_id)

        transcript_items = YouTubeTranscriptApi().fetch(video_id, languages=LANGUAGES)

        segments: list[dict[str, str | float]] = []
        total_chars = 0
        for item in transcript_items:
            text = (item.text or "").strip()
            if not text:
                continue

            if total_chars >= MAX_CHARS:
                break

            allowed_text = text[: max(MAX_CHARS - total_chars, 0)]
            if not allowed_text:
                break

            start = float(item.start or 0)
            duration = float(item.duration or 0)

            segments.append(
                {
                    "text": allowed_text,
                    "start": start,
                    "duration": duration,
                    "timestamp": format_timestamp(start),
                }
            )
            total_chars += len(allowed_text) + 1

        logging.info(
            "Transcript fetched | segments: %d | chars: %d",
            len(segments),
            total_chars,
        )
        return segments
    except Exception as e:
        raise CustomException(e, sys)


def get_transcript(url: str) -> str:
    """Fetch transcript as plain text for backward compatibility."""
    try:
        return " ".join(str(segment["text"]) for segment in get_transcript_segments(url))
    except Exception as e:
        raise CustomException(e, sys)
