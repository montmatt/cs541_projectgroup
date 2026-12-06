"""Download web images of golf balls into data/raw/web-test-set-original/test/ and append records to
data/raw/web-test-set.ndjson, each with "defect" set by which URL list it came from
(web-test-set-urls-defect.txt / web-test-set-urls-clean.txt, one URL per line) and an auto-detected
ball box (largest Hough circle). Re-encodes every image to JPEG. Already-listed URLs are skipped.
Verify the new records with scripts/data/review_web_test.py.
Run: uv run scripts/data/fetch_web_test.py
"""
import hashlib
import io
import json
import sys
import urllib.request

import cv2
import numpy as np
from PIL import Image

from golf.common import RAW, load_ndjson

NAME = "web-test-set"
NDJSON = RAW / f"{NAME}.ndjson"
HEADER = {"type": "dataset", "task": "detect", "name": NAME,
          "description": "Test-only web images of golf balls for real-defect evaluation: defective balls (broken, "
                         "cracked, scuffed, dirty, muddy) and normal balls (mostly plain, some with ordinary brand text; balls "
                         "with excessive logos and prints were excluded because prints weren't explicitly included in "
                         "the training data) from the same kind of sources. Each record has defect: true|false and verified: "
                         "true|false (manually reviewed; false = rejected, keep only verified). Boxes auto-detected, "
                         "then checked in review_web_test.py.",
          "class_names": {"0": "Golf-ball"}}
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"


def detect_box(img):
    """[cls, xc, yc, w, h] normalized, from the strongest Hough circle; whole-image fallback."""
    g = np.asarray(img.convert("L"))
    s = 512 / max(g.shape)
    small = cv2.medianBlur(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 5)
    m = min(small.shape)
    c = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.2, minDist=m / 4, param1=120, param2=45,
                         minRadius=m // 10, maxRadius=m // 2)
    H, W = small.shape
    if c is None:  # ponytail: Hough misses split/broken balls; the reviewer redraws those
        return [0, 0.5, 0.5, 0.9, 0.9]
    x, y, r = c[0][0]
    x0, x1 = max(x - r, 0), min(x + r, W)
    y0, y1 = max(y - r, 0), min(y + r, H)
    return [0] + [round(float(v), 5) for v in ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H)]


def main():
    urls = [(u.strip(), defect) for defect in (True, False)
            for u in open(RAW / f"{NAME}-urls-{'defect' if defect else 'clean'}.txt") if u.strip()]
    header, recs = load_ndjson(NDJSON) if NDJSON.exists() else (HEADER, [])
    seen = {r["url"] for r in recs}
    out = RAW / f"{NAME}-original" / "test"
    out.mkdir(parents=True, exist_ok=True)
    new = []
    for url, defect in urls:
        if url in seen:
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                img = Image.open(io.BytesIO(r.read())).convert("RGB")
        except Exception as e:
            print(f"FAILED {url}: {e}")
            continue
        rel = f"{NAME}-original/test/{hashlib.sha1(url.encode()).hexdigest()[:12]}.jpg"
        img.save(RAW / rel, quality=95)
        new.append({"type": "image", "file": rel, "url": url, "width": img.width, "height": img.height,
                     "split": "test", "defect": defect, "annotations": {"boxes": [detect_box(img)]}})
        seen.add(url)
        print(f"ok {rel} {img.size}")
    # re-read so answers saved in review_web_test.py during the download aren't overwritten
    header, recs = load_ndjson(NDJSON) if NDJSON.exists() else (HEADER, [])
    recs += [r for r in new if r["url"] not in {x["url"] for x in recs}]
    NDJSON.write_text("".join(json.dumps(l, ensure_ascii=False, separators=(",", ":")) + "\n"
                              for l in [header, *recs]), encoding="utf-8")
    print(f"{NDJSON.name}: {len(recs)} records")


if __name__ == "__main__":
    main()
