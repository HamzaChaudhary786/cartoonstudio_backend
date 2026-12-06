FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System dependencies: FFmpeg/FFprobe (video, Foley & Whisper decode) + OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY . .

# Preserve bundled static music & preset character thumbnails so mounting an empty volume at /app/storage still seeds defaults
RUN mkdir -p /app/seed_storage/music /app/seed_storage/characters \
    && cp -r storage/music/* /app/seed_storage/music/ 2>/dev/null || true \
    && cp -r storage/characters/* /app/seed_storage/characters/ 2>/dev/null || true \
    && mkdir -p /app/storage/renders /app/storage/audio /app/storage/images /app/storage/characters /app/storage/music /app/storage/projects /app/storage/assets /app/storage/subtitles

EXPOSE 8000

CMD ["sh", "-c", "TARGET_STORAGE=\"${STORAGE_DIR:-/app/storage}\"; case \"$TARGET_STORAGE\" in /*) ;; *) TARGET_STORAGE=\"/app/$TARGET_STORAGE\";; esac; mkdir -p \"$TARGET_STORAGE/renders\" \"$TARGET_STORAGE/audio\" \"$TARGET_STORAGE/images\" \"$TARGET_STORAGE/characters\" \"$TARGET_STORAGE/music\" \"$TARGET_STORAGE/projects\" \"$TARGET_STORAGE/assets\" \"$TARGET_STORAGE/subtitles\"; cp -rn /app/seed_storage/music/. \"$TARGET_STORAGE/music/\" 2>/dev/null || true; cp -rn /app/seed_storage/characters/. \"$TARGET_STORAGE/characters/\" 2>/dev/null || true; exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
