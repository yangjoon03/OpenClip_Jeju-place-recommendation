"""
web/build_demo_data.py
======================
processed/spot_index.json → web/demo_data.js

생성된 demo_data.js 덕분에 index.html 을 파일로 그냥 열어도(백엔드 없이)
키워드 유사도 기반 데모 모드로 동작한다. 서버(web/server.py)가 떠 있으면
자동으로 실제 CLIP 추천으로 전환된다.

실행:  python web/build_demo_data.py
"""

import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPOTS_PATH = ROOT / "processed" / "spot_index.json"
OUT = ROOT / "web" / "demo_data.js"
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_image(spot_name: str) -> str:
    folder = ROOT / "data" / spot_name
    if not folder.is_dir():
        return ""
    imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)
    return f"../data/{spot_name}/{imgs[0].name}" if imgs else ""


def main():
    spots = json.loads(SPOTS_PATH.read_text(encoding="utf-8"))
    payload = {
        "generated": date.today().isoformat(),
        "spots": [
            {
                "idx": i,
                "name": s["spot_name"],
                "image": find_image(s["spot_name"]),
                "texts": [t.strip() for t in s.get("texts", []) if t.strip()],
            }
            for i, s in enumerate(spots)
        ],
    }
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    OUT.write_text(
        "// 자동 생성 파일 — python web/build_demo_data.py\n"
        f"window.JEJU_DEMO = {body};\n",
        encoding="utf-8",
    )
    missing = [s["name"] for s in payload["spots"] if not s["image"]]
    print(f"[ok] {OUT.relative_to(ROOT)}  ({len(payload['spots'])}개 관광지, "
          f"{OUT.stat().st_size // 1024} KB)")
    if missing:
        print(f"[warn] 이미지 없음: {', '.join(missing)}")


if __name__ == "__main__":
    main()
