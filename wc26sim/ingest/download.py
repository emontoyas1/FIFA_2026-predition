"""Descarga de fuentes a data/raw/ con caché: nunca re-descarga si el archivo existe."""
from __future__ import annotations

from pathlib import Path

import requests

from wc26sim.config import DATA_RAW, SOURCES

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) wc26sim/1.0"}


def download_file(name: str, url: str, dest_dir: Path = DATA_RAW, force: bool = False) -> Path:
    dest = dest_dir / name
    if dest.exists() and not force:
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def download_all(force: bool = False) -> dict[str, Path]:
    return {name: download_file(name, url, force=force) for name, url in SOURCES.items()}


if __name__ == "__main__":
    for name, path in download_all().items():
        print(f"{name}: {path} ({path.stat().st_size:,} bytes)")
