"""Download or generate the ~48-image corpus defined in corpus/manifest.json."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import httpx
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "corpus" / "manifest.json"
IMAGES_DIR = ROOT / "corpus" / "images"

PALETTE: Dict[str, tuple] = {
    "red_fox": ((214, 92, 34), (48, 86, 54)),
    "gray_wolf": ((118, 126, 134), (54, 70, 82)),
    "dog": ((205, 168, 108), (76, 138, 72)),
    "bear": ((104, 68, 44), (58, 92, 64)),
    "deer": ((166, 122, 82), (82, 124, 68)),
    "landscape": ((44, 94, 64), (168, 198, 224)),
    "low_confidence": ((32, 34, 38), (54, 56, 60)),
}


def _pick_colors(hint: str) -> tuple:
    for key, colors in PALETTE.items():
        if key in hint:
            return colors
    return ((90, 90, 90), (60, 60, 60))


def generate_synthetic_image(dest: Path, entry: dict) -> None:
    """Create a compact, unique 320x240 JPEG fixture for offline/reproducible runs."""
    fg, bg = _pick_colors(entry["subject_hint"])
    img = PILImage.new("RGB", (320, 240), bg)
    draw = ImageDraw.Draw(img)

    digest = int(hashlib.sha256(entry["filename"].encode("utf-8")).hexdigest()[:8], 16)
    offset_x = (digest % 40) - 20
    offset_y = ((digest >> 6) % 30) - 15

    # Draw simple foreground silhouette & ground horizon
    draw.rectangle([0, 170, 320, 240], fill=(max(0, bg[0] - 18), max(0, bg[1] - 18), max(0, bg[2] - 18)))
    draw.ellipse([90 + offset_x, 70 + offset_y, 230 + offset_x, 185 + offset_y], fill=fg)
    draw.text((14, 14), f"{entry['filename']} ({entry['subject_hint']})", fill=(240, 240, 240))

    if "low_confidence" in entry["subject_hint"]:
        img = img.filter(ImageFilter.GaussianBlur(radius=9))

    img.save(dest, format="JPEG", quality=80)


def try_wikimedia_download(query: str, dest: Path) -> bool:
    """Attempt to fetch a free-licensed 400px thumbnail from Wikimedia Commons."""
    api = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": 3,
        "prop": "imageinfo",
        "iiprop": "url|mime",
        "iiurlwidth": 400,
        "format": "json",
    }
    try:
        with httpx.Client(timeout=10.0, headers={"User-Agent": "FlyRankCapstoneBot/1.0"}) as client:
            resp = client.get(api, params=params)
            if resp.status_code != 200:
                return False
            pages = (resp.json().get("query") or {}).get("pages") or {}
            for page in pages.values():
                info = (page.get("imageinfo") or [{}])[0]
                mime = info.get("mime", "")
                thumb_url = info.get("thumburl") or info.get("url")
                if thumb_url and mime in ("image/jpeg", "image/png"):
                    img_resp = client.get(thumb_url)
                    if img_resp.status_code == 200 and len(img_resp.content) > 2000:
                        dest.write_bytes(img_resp.content)
                        return True
    except httpx.HTTPError:
        return False
    return False


def ensure_corpus(download_wikimedia: bool = False) -> List[dict]:
    """Ensure all 48 images listed in manifest.json exist in corpus/images/."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    manifest: List[dict] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    for entry in manifest:
        dest = IMAGES_DIR / entry["filename"]
        if dest.is_file():
            continue
        is_low_conf = "low_confidence" in entry["subject_hint"]
        downloaded = False
        if download_wikimedia and not is_low_conf:
            downloaded = try_wikimedia_download(entry["search_query"], dest)
        if not downloaded:
            generate_synthetic_image(dest, entry)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 48-image corpus for FlyRank Capstone")
    parser.add_argument(
        "--wikimedia",
        action="store_true",
        help="Fetch public-domain/CC photos from Wikimedia Commons (falls back to synthetic fixtures if offline)",
    )
    args = parser.parse_args()
    manifest = ensure_corpus(download_wikimedia=args.wikimedia)
    print(f"Prepared {len(manifest)} corpus images in {IMAGES_DIR}")


if __name__ == "__main__":
    main()
