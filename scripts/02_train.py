"""
02_train.py  v7
===============
v6의 val 텍스트 노출 방식 제거 (느리고 효과 없었음)
이미지 단위 train/val 분리 후 깔끔한 학습

저장:
  best_val_model.pt ← val loss 기준 (추론에 사용)
  best_model.pt     ← train loss 기준
  last_model.pt     ← 마지막 에폭
"""

# ── 리포 루트를 작업 디렉터리로 고정 (어디서 실행해도 상대경로가 동작) ──
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])


import json, math, yaml, time, random, warnings, logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFile
import open_clip
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger().setLevel(logging.ERROR)
ImageFile.LOAD_TRUNCATED_IMAGES = True

with open("config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

DATA_CFG  = cfg["data"]
TRAIN_CFG = cfg["train"]
MODEL_CFG = cfg["model"]
AUG_CFG   = cfg["augmentation"]

DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = Path(TRAIN_CFG["output_dir"])
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"🖥  Device: {DEVICE}")


# ══════════════════════════════════════════════════════════════════
# 1. Dataset
# ══════════════════════════════════════════════════════════════════
class JejuCLIPDataset(Dataset):
    def __init__(self, pairs_path, tokenizer, image_transform, label=""):
        with open(pairs_path, "r", encoding="utf-8") as f:
            self.pairs = json.load(f)
        for p in self.pairs:                      # 윈도우/리눅스 경로 호환
            p["image"] = str(p["image"]).replace("\\", "/")
        self.pairs     = [p for p in self.pairs if Path(p["image"]).exists()]
        self.tokenizer = tokenizer
        self.tf        = image_transform
        print(f"  [{label}] 유효 쌍: {len(self.pairs)}개")

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        try:
            img = Image.open(pair["image"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), 0)
        return self.tf(img), self.tokenizer([pair["text"]])[0], pair["spot_name"]


def build_transforms(is_train, image_size=224):
    mean = (0.48145466, 0.4578275,  0.40821073)
    std  = (0.26862954, 0.26130258, 0.27577711)
    if is_train:
        # 이미지 1장을 캡션 수만큼 반복 사용
        # → 매번 다른 augmentation으로 이미지를 다르게 만들어 False Negative 완화
        # 반전(flip)은 풍경 사진에 부자연스러우므로 제거
        t = [
            transforms.RandomResizedCrop(image_size, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
            transforms.ColorJitter(brightness=0.4, contrast=0.4,
                                   saturation=0.3, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
        ]
    else:
        t = [transforms.Resize(image_size+32), transforms.CenterCrop(image_size),
             transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(t)


# ══════════════════════════════════════════════════════════════════
# 2. Loss
# ══════════════════════════════════════════════════════════════════
class CLIPLoss(nn.Module):
    def forward(self, img_feat, txt_feat, logit_scale):
        img_feat = F.normalize(img_feat, dim=-1)
        txt_feat = F.normalize(txt_feat, dim=-1)
        logits   = logit_scale * img_feat @ txt_feat.T
        labels   = torch.arange(img_feat.shape[0], device=img_feat.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


# ══════════════════════════════════════════════════════════════════
# 3. 모델 / 옵티마이저 / 스케줄러
# ══════════════════════════════════════════════════════════════════
def build_model():
    return open_clip.create_model(
        MODEL_CFG["name"], pretrained=MODEL_CFG["pretrained"]).to(DEVICE)

def build_optimizer(model, phase):
    base_lr = TRAIN_CFG["learning_rate"]
    wd      = TRAIN_CFG["weight_decay"]
    vis_p   = list(model.visual.parameters())
    txt_p   = [p for n, p in model.named_parameters() if "visual" not in n]
    if phase == 1:
        for p in vis_p: p.requires_grad_(False)
        for p in txt_p: p.requires_grad_(True)
        print("  [Phase 1] 텍스트 인코더만 학습")
        return torch.optim.AdamW([{"params": txt_p, "lr": base_lr}], weight_decay=wd)
    else:
        for p in vis_p: p.requires_grad_(True)
        mult = TRAIN_CFG.get("visual_lr_multiplier", 0.05)
        print(f"  [Phase 2] 전체 학습 (visual lr={base_lr*mult:.1e})")
        return torch.optim.AdamW([
            {"params": vis_p, "lr": base_lr * mult},
            {"params": txt_p, "lr": base_lr}], weight_decay=wd)

def build_scheduler(optimizer, total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


# ══════════════════════════════════════════════════════════════════
# 4. 학습 / 검증
# ══════════════════════════════════════════════════════════════════
def run_epoch(model, loader, optimizer, scaler, scheduler, loss_fn, train=True):
    model.train() if train else model.eval()
    total, steps = 0.0, 0
    ctx  = torch.enable_grad() if train else torch.no_grad()
    desc = "  Train" if train else "  Val  "
    with ctx:
        for imgs, toks, _ in tqdm(loader, desc=desc, leave=False):
            imgs, toks = imgs.to(DEVICE), toks.to(DEVICE)
            if train: optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE=="cuda")):
                loss = loss_fn(model.encode_image(imgs), model.encode_text(toks),
                               model.logit_scale.exp().clamp(max=100))
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
            total += loss.item(); steps += 1
    return total / max(steps, 1)


# ══════════════════════════════════════════════════════════════════
# 5. 메인
# ══════════════════════════════════════════════════════════════════
def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    tokenizer = open_clip.get_tokenizer(MODEL_CFG["name"])
    sz        = MODEL_CFG["image_size"]
    processed = Path(DATA_CFG["processed_dir"])

    train_ds = JejuCLIPDataset(processed / "train_pairs.json",
                               tokenizer, build_transforms(True,  sz), "Train")
    val_ds   = JejuCLIPDataset(processed / "val_pairs.json",
                               tokenizer, build_transforms(False, sz), "Val")

    bs           = TRAIN_CFG["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=bs, shuffle=False,
                              num_workers=2, pin_memory=True)

    total_epochs = TRAIN_CFG["epochs"]
    p1_epochs    = max(1, int(total_epochs * 0.4))
    p2_epochs    = total_epochs - p1_epochs
    patience     = TRAIN_CFG["early_stop_patience"]

    model   = build_model()
    loss_fn = CLIPLoss()
    scaler  = torch.amp.GradScaler("cuda", enabled=(DEVICE=="cuda"))

    history          = {"train_loss": [], "val_loss": [], "phase": []}
    best_train_loss  = float("inf")
    best_val_loss    = float("inf")
    patience_counter = 0
    global_epoch     = 0
    stop_training    = False

    print(f"\n🚀 학습 시작  train={len(train_ds)}쌍  val={len(val_ds)}쌍")
    print(f"   Phase1={p1_epochs}ep / Phase2={p2_epochs}ep  patience={patience}\n")

    for phase, n_ep in [(1, p1_epochs), (2, p2_epochs)]:
        if stop_training: break
        print(f"\n{'━'*60}")
        optimizer = build_optimizer(model, phase)
        warmup    = TRAIN_CFG["warmup_steps"] if phase == 1 else TRAIN_CFG["warmup_steps"] // 2
        scheduler = build_scheduler(optimizer, len(train_loader) * n_ep, warmup)

        for ep in range(1, n_ep + 1):
            global_epoch += 1
            t0      = time.time()
            tr_loss = run_epoch(model, train_loader, optimizer, scaler, scheduler, loss_fn, True)
            vl_loss = run_epoch(model, val_loader,   optimizer, scaler, scheduler, loss_fn, False)
            elapsed = time.time() - t0

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(vl_loss)
            history["phase"].append(phase)

            lr_now = optimizer.param_groups[-1]["lr"]
            print(f"[P{phase}] Ep {global_epoch:3d}/{total_epochs} │ "
                  f"train={tr_loss:.4f}  val={vl_loss:.4f}  "
                  f"patience={patience_counter}/{patience}  "
                  f"lr={lr_now:.2e}  [{elapsed:.0f}s]")

            if tr_loss < best_train_loss:
                best_train_loss = tr_loss
                torch.save({"epoch": global_epoch, "model": model.state_dict(),
                            "train_loss": tr_loss, "config": cfg},
                           OUT_DIR / "best_model.pt")
                print(f"  ✅ best_model.pt     (train={best_train_loss:.4f})")

            if vl_loss < best_val_loss:
                best_val_loss    = vl_loss
                patience_counter = 0
                torch.save({"epoch": global_epoch, "model": model.state_dict(),
                            "val_loss": vl_loss, "config": cfg},
                           OUT_DIR / "best_val_model.pt")
                print(f"  ✅ best_val_model.pt (val={best_val_loss:.4f})  ← 추론용")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n⏹  Early stop! val loss {patience}에폭 동안 개선 없음")
                    stop_training = True
                    break

            if global_epoch % TRAIN_CFG["save_every"] == 0:
                torch.save({"epoch": global_epoch, "model": model.state_dict()},
                           OUT_DIR / f"ckpt_epoch{global_epoch:03d}.pt")

    torch.save({"epoch": global_epoch, "model": model.state_dict(),
                "config": cfg}, OUT_DIR / "last_model.pt")
    (OUT_DIR / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2))

    print(f"\n🎉 완료!")
    print(f"   best_val_model.pt → val_loss={best_val_loss:.4f}  ← 추론에 사용")
    print(f"   best_model.pt     → train_loss={best_train_loss:.4f}")
    print(f"   last_model.pt     → epoch {global_epoch}")
    print(f"   → 다음: python scripts/03_inference.py --build_index")


if __name__ == "__main__":
    main()
