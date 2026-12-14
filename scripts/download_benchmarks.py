"""Download standard public-domain 3D graphics benchmark meshes into assets/benchmarks/.

Fetches:
  - Crytek Sponza (262,267 faces, 25 materials) from jimmiebergmann/Sponza
  - Stanford Bunny (69,451 faces) from alecjacobson/common-3d-test-models
  - Utah Teapot (6,320 faces) from alecjacobson/common-3d-test-models
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "assets" / "benchmarks"

URLS = {
    "stanford-bunny.obj": "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj",
    "teapot.obj": "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/teapot.obj",
    "sponza.obj": "https://raw.githubusercontent.com/jimmiebergmann/Sponza/master/sponza.obj",
    "sponza.mtl": "https://raw.githubusercontent.com/jimmiebergmann/Sponza/master/sponza.mtl",
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS.items():
        dst = OUT_DIR / fname
        if dst.exists() and dst.stat().st_size > 1000:
            print(f"[skip] {dst} ({dst.stat().st_size:,} bytes)")
            continue
        print(f"[download] {url} -> {dst}")
        urllib.request.urlretrieve(url, dst)
        print(f"[ok] {dst} ({dst.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
