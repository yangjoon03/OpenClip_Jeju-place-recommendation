"""
web/server.py
=============
파인튜닝된 OpenCLIP 모델을 웹 UI(web/index.html)에 연결하는 데모 API 서버.

실행:
    pip install -r requirements.txt
    python web/server.py            # http://127.0.0.1:8000

엔드포인트:
    GET  /                    → web/index.html
    GET  /api/status          → 모델/인덱스 상태
    GET  /api/spots           → 관광지 목록(이름, 대표 캡션)
    GET  /api/image/{idx}     → 관광지 대표 이미지
    POST /api/recommend       → 텍스트/이미지 → 추천 Top-K

체크포인트(checkpoints/*.pt)가 없으면 사전학습 CLIP 가중치로 동작하고,
torch/open_clip 이 설치돼 있지 않으면 /api/status 가 unavailable 을 돌려준다
(이 경우 웹 UI 는 키워드 기반 데모 모드로 자동 전환).
"""

import io
import json
import threading
from pathlib import Path

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
MODEL_CFG, DATA_CFG, TRAIN_CFG = CFG["model"], CFG["data"], CFG["train"]

IMG_ROOT = ROOT / "data"
PROCESSED = ROOT / DATA_CFG["processed_dir"].lstrip("./")
CKPT_DIR = ROOT / TRAIN_CFG["output_dir"].lstrip("./")
SPOTS_PATH = PROCESSED / "spot_index.json"
INDEX_PATH = PROCESSED / "text_embeddings.npy"
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SPOTS = json.loads(SPOTS_PATH.read_text(encoding="utf-8")) if SPOTS_PATH.exists() else []


def find_image(spot_name: str):
    """관광지 폴더의 첫 번째 이미지 경로."""
    folder = IMG_ROOT / spot_name
    if not folder.is_dir():
        return None
    imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)
    return imgs[0] if imgs else None


# ══════════════════════════════════════════════════════════════════
# 모델 (최초 요청 때 1회 로드)
# ══════════════════════════════════════════════════════════════════
class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = "idle"          # idle | loading | ready | unavailable
        self.error = ""
        self.device = "cpu"
        self.ckpt = ""
        self.model = self.tokenizer = self.img_tf = None
        self.text_embs = None

    def status(self) -> dict:
        return {
            "state": self.state,
            "error": self.error,
            "device": self.device,
            "checkpoint": self.ckpt,
            "model_name": MODEL_CFG["name"],
            "spots": len(SPOTS),
        }

    def ensure_ready(self):
        if self.state == "ready":
            return
        with self.lock:
            if self.state == "ready":
                return
            self.state = "loading"
            try:
                self._load()
                self.state = "ready"
            except Exception as exc:                     # noqa: BLE001
                self.state = "unavailable"
                self.error = f"{type(exc).__name__}: {exc}"
                raise

    def _load(self):
        import numpy as np
        import open_clip
        import torch
        import torch.nn.functional as F
        from torchvision import transforms

        self.np, self.torch, self.F = np, torch, F
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        model, _, _ = open_clip.create_model_and_transforms(
            MODEL_CFG["name"], pretrained=MODEL_CFG["pretrained"]
        )
        ckpt_path = next(
            (CKPT_DIR / n for n in ("best_val_model.pt", "best_model.pt", "last_model.pt")
             if (CKPT_DIR / n).exists()),
            None,
        )
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            model.load_state_dict(ckpt["model"])
            self.ckpt = ckpt_path.name
        else:
            self.ckpt = "(사전학습 가중치)"

        self.model = model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL_CFG["name"])

        size = MODEL_CFG["image_size"]
        self.img_tf = transforms.Compose([
            transforms.Resize(size + 32),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ])
        self.text_embs = self._build_index()

    def _build_index(self):
        np, torch, F = self.np, self.torch, self.F
        if INDEX_PATH.exists():
            embs = np.load(INDEX_PATH)
            if embs.shape[0] == len(SPOTS):
                return embs

        embs = []
        with torch.no_grad():
            for i in range(0, len(SPOTS), 64):
                batch = SPOTS[i:i + 64]
                toks = self.tokenizer([s["repr_text"] for s in batch]).to(self.device)
                embs.append(F.normalize(self.model.encode_text(toks), dim=-1).cpu().numpy())
        embs = np.concatenate(embs, axis=0)
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.save(INDEX_PATH, embs)
        return embs

    def encode_text(self, text: str):
        torch, F = self.torch, self.F
        with torch.no_grad():
            toks = self.tokenizer([text]).to(self.device)
            return F.normalize(self.model.encode_text(toks), dim=-1).cpu().numpy()[0]

    def encode_image(self, raw: bytes):
        from PIL import Image

        torch, F = self.torch, self.F
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        with torch.no_grad():
            t = self.img_tf(img).unsqueeze(0).to(self.device)
            return F.normalize(self.model.encode_image(t), dim=-1).cpu().numpy()[0]

    def search(self, query_emb, top_k: int):
        np = self.np
        sims = self.text_embs @ query_emb
        order = np.argsort(sims)[::-1][:top_k]
        return [
            {
                "rank": rank,
                "idx": int(i),
                "spot_name": SPOTS[i]["spot_name"],
                "score": round(float(sims[i]), 4),
                "texts": SPOTS[i].get("texts", [])[:2],
            }
            for rank, i in enumerate(order, 1)
        ]


ENGINE = Engine()
app = FastAPI(title="제주 관광지 추천 (OpenCLIP)", docs_url="/api/docs")


@app.get("/api/status")
def api_status():
    return ENGINE.status()


@app.get("/api/spots")
def api_spots():
    return [
        {
            "idx": i,
            "spot_name": s["spot_name"],
            "repr_text": s.get("repr_text", ""),
            "has_image": find_image(s["spot_name"]) is not None,
        }
        for i, s in enumerate(SPOTS)
    ]


@app.get("/api/image/{idx}")
def api_image(idx: int):
    if not 0 <= idx < len(SPOTS):
        raise HTTPException(404, "관광지 인덱스 범위를 벗어났습니다.")
    path = find_image(SPOTS[idx]["spot_name"])
    if not path:
        raise HTTPException(404, "이미지가 없습니다.")
    return FileResponse(path)


@app.post("/api/recommend")
async def api_recommend(
    text: str = Form(""),
    top_k: int = Form(5),
    image: UploadFile | None = File(None),
):
    text = (text or "").strip()
    raw = await image.read() if image is not None else b""
    if not text and not raw:
        raise HTTPException(400, "텍스트 또는 이미지를 입력하세요.")
    if not SPOTS:
        raise HTTPException(503, "processed/spot_index.json 이 없습니다. 01_prepare_dataset.py 를 먼저 실행하세요.")

    try:
        ENGINE.ensure_ready()
    except Exception:                                    # noqa: BLE001
        return JSONResponse(
            {"detail": "모델을 사용할 수 없습니다.", "reason": ENGINE.error},
            status_code=503,
        )

    embs, query = [], []
    if text:
        embs.append(ENGINE.encode_text(text))
        query.append(f"텍스트: {text}")
    if raw:
        embs.append(ENGINE.encode_image(raw))
        query.append(f"이미지: {image.filename}")

    np = ENGINE.np
    q = np.mean(embs, axis=0)
    q = q / (np.linalg.norm(q) + 1e-8)

    return {
        "mode": "clip",
        "query": " | ".join(query),
        "checkpoint": ENGINE.ckpt,
        "device": ENGINE.device,
        "results": ENGINE.search(q, max(1, min(int(top_k), len(SPOTS)))),
    }


# 정적 파일 — 라우트 등록 뒤에 마운트
app.mount("/data", StaticFiles(directory=IMG_ROOT), name="data")   # 데모 모드 이미지
app.mount("/", StaticFiles(directory=WEB, html=True), name="web")   # index.html, demo_data.js


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
