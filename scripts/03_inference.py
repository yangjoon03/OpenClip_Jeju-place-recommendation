"""
03_inference.py
===============
파인튜닝된 CLIP으로 이미지/텍스트/둘다 → 유사 제주 관광지 추천

사용법:
  python scripts/03_inference.py --build_index
  python scripts/03_inference.py --image ./query.jpg
  python scripts/03_inference.py --text "절벽과 에메랄드빛 바다"
  python scripts/03_inference.py --image ./query.jpg --text "화산 지형" --top_k 5
"""

# ── 리포 루트를 작업 디렉터리로 고정 (어디서 실행해도 상대경로가 동작) ──
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])


import argparse, json, warnings, logging
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F
import open_clip
from PIL import Image
from torchvision import transforms
import yaml

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger().setLevel(logging.ERROR)

with open("config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

MODEL_CFG  = cfg["model"]
DATA_CFG   = cfg["data"]
TRAIN_CFG  = cfg["train"]
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# best_val_model.pt 우선, 없으면 best_model.pt
CKPT_PATH  = Path(TRAIN_CFG["output_dir"]) / "best_val_model.pt"
if not CKPT_PATH.exists():
    CKPT_PATH = Path(TRAIN_CFG["output_dir"]) / "best_model.pt"

INDEX_PATH = Path(DATA_CFG["processed_dir"]) / "text_embeddings.npy"
SPOTS_PATH = Path(DATA_CFG["processed_dir"]) / "spot_index.json"


# ── 모델 로드 ────────────────────────────────────────────────────
def load_model():
    model, _, _ = open_clip.create_model_and_transforms(
        MODEL_CFG["name"], pretrained=MODEL_CFG["pretrained"]
    )
    if CKPT_PATH.exists():
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"✅ 모델 로드: {CKPT_PATH.name}")
    else:
        print("⚠️  체크포인트 없음 → 사전학습 CLIP 사용")
    return model.to(DEVICE).eval(), open_clip.get_tokenizer(MODEL_CFG["name"])


# ── 텍스트 인덱스 구축 ───────────────────────────────────────────
def build_text_index(model, tokenizer, force=False):
    if INDEX_PATH.exists() and not force:
        print(f"📦 기존 인덱스 사용 ({np.load(INDEX_PATH).shape[0]}개 관광지)")
        return np.load(INDEX_PATH), json.loads(SPOTS_PATH.read_text(encoding="utf-8"))

    print("🔨 텍스트 임베딩 인덱스 구축 중...")
    spots = json.loads(SPOTS_PATH.read_text(encoding="utf-8"))
    embs  = []

    with torch.no_grad():
        for i in range(0, len(spots), 64):
            batch  = spots[i:i+64]
            tokens = tokenizer([s["repr_text"] for s in batch]).to(DEVICE)
            feats  = F.normalize(model.encode_text(tokens), dim=-1)
            embs.append(feats.cpu().numpy())

    embs = np.concatenate(embs, axis=0)
    np.save(INDEX_PATH, embs)
    print(f"✅ 인덱스 저장: {embs.shape} → {INDEX_PATH}")
    return embs, spots


# ── 임베딩 함수 ──────────────────────────────────────────────────
img_tf = transforms.Compose([
    transforms.Resize(MODEL_CFG["image_size"] + 32),
    transforms.CenterCrop(MODEL_CFG["image_size"]),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.48145466, 0.4578275,  0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    ),
])

@torch.no_grad()
def encode_image(model, path: str) -> np.ndarray:
    t = img_tf(Image.open(path).convert("RGB")).unsqueeze(0).to(DEVICE)
    return F.normalize(model.encode_image(t), dim=-1).cpu().numpy()[0]

@torch.no_grad()
def encode_text(model, tokenizer, text: str) -> np.ndarray:
    t = tokenizer([text]).to(DEVICE)
    return F.normalize(model.encode_text(t), dim=-1).cpu().numpy()[0]


# ── 검색 ─────────────────────────────────────────────────────────
def search(query_emb, text_embs, spots, top_k=5, category=None):
    sims = text_embs @ query_emb
    if category:
        mask = np.array([s.get("category","") == category for s in spots])
        sims = np.where(mask, sims, -np.inf)

    results = []
    for rank, idx in enumerate(np.argsort(sims)[::-1][:top_k], 1):
        score = float(sims[idx])
        if score == -np.inf:
            continue
        spot = spots[idx]
        results.append({
            "rank"        : rank,
            "spot_name"   : spot["spot_name"],
            "category"    : spot.get("category", ""),
            "address"     : spot.get("address", ""),
            "lat"         : spot.get("lat"),
            "lon"         : spot.get("lon"),
            "score"       : round(score, 4),
            "description" : spot.get("texts", [])[:2],
        })
    return results


def print_results(results, query):
    print(f"\n{'─'*60}")
    print(f"🔍 쿼리: {query}")
    print(f"{'─'*60}")
    for r in results:
        bar = "█" * int(r["score"] * 20)
        print(f"\n[{r['rank']}위] {r['spot_name']} ({r['category']})")
        print(f"  유사도: {r['score']:.4f} {bar}")
        print(f"  주소:   {r['address']}")
        for d in r["description"]:
            print(f"  💬 {d[:80]}{'...' if len(d)>80 else ''}")
    print(f"\n{'─'*60}")


# ── 메인 ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="제주 관광지 추천")
    parser.add_argument("--image",       type=str,  default=None)
    parser.add_argument("--text",        type=str,  default=None)
    parser.add_argument("--top_k",       type=int,  default=5)
    parser.add_argument("--category",    type=str,  default=None)
    parser.add_argument("--build_index", action="store_true")
    args = parser.parse_args()

    model, tokenizer   = load_model()
    text_embs, spots   = build_text_index(model, tokenizer, force=args.build_index)

    if args.build_index:
        print("인덱스 구축 완료.")
        return

    if not args.image and not args.text:
        print("--image 또는 --text 를 입력하세요.")
        return

    # 임베딩 생성
    embs = []
    query_desc = []
    if args.image:
        embs.append(encode_image(model, args.image))
        query_desc.append(f"이미지: {args.image}")
    if args.text:
        embs.append(encode_text(model, tokenizer, args.text))
        query_desc.append(f"텍스트: {args.text}")

    # 이미지+텍스트 동시 입력 시 평균
    query_emb = np.mean(embs, axis=0)
    query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-8)

    results = search(query_emb, text_embs, spots, args.top_k, args.category)
    print_results(results, " | ".join(query_desc))

    out = Path("inference_result.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"📄 결과 저장: {out}")


if __name__ == "__main__":
    main()
