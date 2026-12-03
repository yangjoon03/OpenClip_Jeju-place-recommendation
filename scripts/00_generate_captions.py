"""
00_generate_captions.py  v5
============================
이미지 1장 → 한국어 캡션 10개 (다양한 관점)
40개 관광지 × 10캡션 = 400쌍

train/val: 캡션 단위 분리
  캡션 0~7 → train (8개)
  캡션 8~9 → val   (2개)
"""

# ── 리포 루트를 작업 디렉터리로 고정 (어디서 실행해도 상대경로가 동작) ──
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])


import json, argparse, time
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)

MODEL_ID    = "Qwen/Qwen2-VL-7B-Instruct"
IMG_ROOT    = Path("./data")
CAPTION_DIR = Path("./captions")
SUPPORTED   = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_NEW_TOK = 512   # 늘림 (문장 잘림 방지)

CAPTION_DIR.mkdir(exist_ok=True)

# ── 프롬프트 10종 ────────────────────────────────────────────────
# 공통 규칙: "이 사진은..." 금지, 바로 묘사 시작, 관광지명 금지
PROMPTS = [
    # 0: 전체 풍경 (대표 캡션)
    "아래 이미지를 보고 제주 자연경관을 소개하는 문장을 한국어로 작성해줘. "
    "반드시 풍경 묘사로 바로 시작해 (예: '탁 트인 바다가...', '푸른 초원이...'). "
    "'이 사진은', '이 이미지는' 같은 표현은 쓰지 마. "
    "3~4문장, 관광지 이름 금지.",

    # 1: 지형 / 지질
    "아래 이미지의 지형과 지질 특징을 한국어로 묘사해줘. "
    "화산암, 현무암, 분화구, 절벽, 오름 등 보이는 지형 요소를 구체적으로 써줘. "
    "문장은 지형 묘사로 바로 시작해. 3~4문장, 관광지 이름 금지.",

    # 2: 색감 / 빛
    "아래 이미지의 색감과 빛을 한국어로 묘사해줘. "
    "하늘색, 초록빛, 바다색, 암석색 등 구체적인 색과 빛의 방향을 써줘. "
    "색감 묘사로 바로 시작해. 3~4문장, 관광지 이름 금지.",

    # 3: 식생
    "아래 이미지에 보이는 식물과 자연 요소를 한국어로 묘사해줘. "
    "억새, 곰솔, 유채꽃, 잔디, 관목 등 구체적 식물명을 포함해줘. "
    "식물 묘사로 바로 시작해. 3~4문장, 관광지 이름 금지.",

    # 4: 물 / 바다 / 하늘
    "아래 이미지에서 바다, 물, 하늘, 구름 요소를 한국어로 묘사해줘. "
    "색, 파도, 수평선, 구름 형태 등을 구체적으로 써줘. "
    "바로 묘사로 시작해. 3~4문장, 관광지 이름 금지.",

    # 5: 분위기 / 계절
    "아래 이미지에서 느껴지는 계절과 분위기를 한국어로 묘사해줘. "
    "봄/여름/가을/겨울 중 어느 계절인지, 날씨와 기온감도 포함해줘. "
    "분위기 묘사로 바로 시작해. 3~4문장, 관광지 이름 금지.",

    # 6: 관광 경험
    "아래 이미지 장소를 방문한 관광객 입장에서 한국어로 묘사해줘. "
    "발걸음, 시선, 냄새, 바람, 소리 등 감각적 경험을 포함해줘. "
    "경험 묘사로 바로 시작해. 3~4문장, 관광지 이름 금지.",

    # 7: 공간감 / 규모
    "아래 이미지의 공간감과 규모를 한국어로 묘사해줘. "
    "얼마나 넓은지, 높은지, 탁 트인지, 아늑한지 구체적으로 써줘. "
    "공간감 묘사로 바로 시작해. 3~4문장, 관광지 이름 금지.",

    # 8: 구체적 사물 (val용)
    "아래 이미지에 보이는 모든 사물과 요소를 한국어로 나열하며 묘사해줘. "
    "암석, 풀, 나무, 길, 울타리, 건물 등 눈에 보이는 것을 빠짐없이 써줘. "
    "사물 나열로 바로 시작해. 3~4문장, 관광지 이름 금지.",

    # 9: 비유 묘사 (val용)
    "아래 이미지 풍경을 비유와 감성적 표현을 써서 한국어로 묘사해줘. "
    "시적인 표현이나 비유를 활용하되 구체적 풍경 묘사도 포함해줘. "
    "감성 묘사로 바로 시작해. 3~4문장, 관광지 이름 금지.",
]

VAL_PROMPT_IDS = {8, 9}   # val로 쓸 캡션 번호

# ── 모델 로드 ────────────────────────────────────────────────────
print("📦 Qwen2-VL-7B 로드 중...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,
    device_map="auto",
    quantization_config=bnb_config,
    trust_remote_code=True,
)
model.eval()
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
print(f"✅ 모델 로드 완료  ({len(PROMPTS)}종 프롬프트)\n")


def generate_caption(image: Image.Image, prompt: str) -> str:
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text",  "text":  prompt},
        ]
    }]
    text   = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=[image],
        return_tensors="pt", padding=True,
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOK,
            do_sample=False,
            repetition_penalty=1.1,
        )
    generated = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


def find_image(spot_dir: Path):
    imgs = sorted([p for p in spot_dir.iterdir()
                   if p.suffix.lower() in SUPPORTED])
    return imgs[0] if imgs else None


def main(resume: bool, target_spot: str):
    spot_dirs = sorted([
        d for d in IMG_ROOT.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ])
    if target_spot:
        spot_dirs = [d for d in spot_dirs if d.name == target_spot]
        if not spot_dirs:
            print(f"❌ '{target_spot}' 폴더 없음"); return

    total = len(spot_dirs)
    done = skipped = errors = 0

    print(f"📂 {total}개 관광지 × {len(PROMPTS)}캡션 = {total*len(PROMPTS)}쌍")
    print(f"   train: × {len(PROMPTS)-len(VAL_PROMPT_IDS)}  "
          f"val: × {len(VAL_PROMPT_IDS)}\n{'─'*55}")

    for idx, spot_dir in enumerate(spot_dirs, 1):
        spot_name = spot_dir.name
        out_path  = CAPTION_DIR / f"{spot_name}.json"

        if resume and out_path.exists():
            data = json.loads(out_path.read_text(encoding="utf-8"))
            if len(data.get("captions", [])) >= len(PROMPTS):
                skipped += 1
                print(f"[{idx:3d}/{total}] ⏭  {spot_name}")
                continue

        img_path = find_image(spot_dir)
        if not img_path:
            print(f"[{idx:3d}/{total}] ⚠️  {spot_name} 이미지 없음")
            continue

        print(f"[{idx:3d}/{total}] 🖼  {spot_name}")
        image    = Image.open(img_path).convert("RGB")
        captions = []
        t0       = time.time()

        for pid, prompt in enumerate(PROMPTS):
            try:
                caption = generate_caption(image, prompt)
                captions.append({
                    "prompt_id" : pid,
                    "is_val"    : pid in VAL_PROMPT_IDS,
                    "caption"   : caption,
                })
                tag = "val" if pid in VAL_PROMPT_IDS else "train"
                print(f"   [{pid}|{tag}] {caption}")
            except Exception as e:
                print(f"   [{pid}] ❌ {e}")
                captions.append({"prompt_id": pid, "caption": "", "error": str(e)})
                errors += 1

        out_path.write_text(
            json.dumps({
                "spot_name": spot_name,
                "image"    : img_path.name,
                "captions" : captions,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        done += 1
        print(f"   ✅ {len(PROMPTS)}개 캡션 저장 ({time.time()-t0:.0f}s)\n")

    print(f"{'─'*55}")
    print(f"🎉 완료!  처리={done}  스킵={skipped}  오류={errors}")
    print(f"   총 쌍: {done*len(PROMPTS)}  "
          f"(train={done*(len(PROMPTS)-len(VAL_PROMPT_IDS))} / val={done*len(VAL_PROMPT_IDS)})")
    print(f"   다음: python scripts/01_prepare_dataset.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--spot",   type=str, default="")
    args = parser.parse_args()
    main(args.resume, args.spot)
