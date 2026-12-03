"""
01_prepare_dataset.py  v10
==========================
캡션 파일만 사용 (CSV 제거)

captions/*.json → train_pairs.json / val_pairs.json / spot_index.json
"""

# ── 리포 루트를 작업 디렉터리로 고정 (어디서 실행해도 상대경로가 동작) ──
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])


import json, yaml
from pathlib import Path

with open("config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

DATA_CFG    = cfg["data"]
IMG_ROOT    = Path(DATA_CFG["image_root"])
OUT_DIR     = Path(DATA_CFG["processed_dir"])
CAPTION_DIR = Path("./captions")

OUT_DIR.mkdir(parents=True, exist_ok=True)

print("📂 캡션 파일 로드 중...")
caption_files = sorted(CAPTION_DIR.glob("*.json"))
print(f"   총 {len(caption_files)}개 관광지\n")

train_pairs = []
val_pairs   = []
spot_index  = []
skip = 0

for cap_file in caption_files:
    data      = json.loads(cap_file.read_text(encoding="utf-8"))
    spot_name = data["spot_name"]
    img_name  = data.get("image", "")
    captions  = data.get("captions", [])

    # 유효 캡션만
    valid = [c for c in captions
             if c.get("caption", "").strip() and "error" not in c]
    if not valid:
        skip += 1
        continue

    # 이미지 경로 확인
    img_path = IMG_ROOT / spot_name / img_name
    if not img_path.exists():
        folder = IMG_ROOT / spot_name
        img_path = next(
            (p for p in folder.iterdir()
             if p.name.lower() == img_name.lower()),
            None
        ) if folder.is_dir() else None
    if not img_path:
        print(f"   ⚠️  이미지 없음: {spot_name}/{img_name}")
        skip += 1
        continue

    # 추론 DB 등록 (대표 캡션 = prompt_id 0)
    repr_cap = next(
        (c["caption"] for c in valid if c.get("prompt_id") == 0),
        valid[0]["caption"]
    )
    spot_index.append({
        "spot_name" : spot_name,
        "category"  : "",
        "address"   : "",
        "lat"       : None,
        "lon"       : None,
        "texts"     : [c["caption"] for c in valid],
        "repr_text" : repr_cap,
    })

    # train / val 분리 (is_val 플래그)
    for c in valid:
        pair = {
            "image"     : img_path.as_posix(),
            "text"      : c["caption"],
            "spot_name" : spot_name,
            "category"  : "",
        }
        if c.get("is_val", False):
            val_pairs.append(pair)
        else:
            train_pairs.append(pair)

print(f"   스킵: {skip}개")
print(f"   Train: {len(train_pairs)}쌍  Val: {len(val_pairs)}쌍")
print(f"   추론 DB: {len(spot_index)}개 관광지\n")

(OUT_DIR / "train_pairs.json").write_text(
    json.dumps(train_pairs, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT_DIR / "val_pairs.json").write_text(
    json.dumps(val_pairs,   ensure_ascii=False, indent=2), encoding="utf-8")
(OUT_DIR / "spot_index.json").write_text(
    json.dumps(spot_index,  ensure_ascii=False, indent=2), encoding="utf-8")

print(f"✅ 저장 완료 → {OUT_DIR}/")
print(f"   다음: python scripts/02_train.py")
