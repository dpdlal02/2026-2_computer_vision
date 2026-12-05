from pathlib import Path
from collections import Counter

# 프로젝트 루트 경로
ROOT = Path(__file__).resolve().parents[2]

# 데이터셋 경로
DATA_DIR = ROOT / "data" / "CASIA2"

AU_DIR = DATA_DIR / "Au"
TP_DIR = DATA_DIR / "Tp"
GT_DIR = DATA_DIR / "CASIA 2 Groundtruth"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def check_folder(folder):
    print(f"\n[{folder.name}]")

    if not folder.exists():
        print("폴더가 존재하지 않습니다.")
        return

    files = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]

    print(f"이미지 파일 수: {len(files)}")
    print(f"확장자 분포: {dict(Counter(p.suffix.lower() for p in files))}")

    print("\n샘플 파일명:")
    for p in files[:5]:
        print(" -", p.name)

check_folder(AU_DIR)
check_folder(TP_DIR)
check_folder(GT_DIR)

from PIL import Image
import numpy as np

tp_files = sorted(
    p for p in TP_DIR.iterdir()
    if p.suffix.lower() in IMAGE_EXTS
)

missing_masks = []
size_mismatch = []
mask_modes = Counter()
mask_values = Counter()

for tp_path in tp_files:
    gt_path = GT_DIR / f"{tp_path.stem}_gt.png"

    if not gt_path.exists():
        missing_masks.append(tp_path.name)
        continue

    with Image.open(tp_path) as img, Image.open(gt_path) as mask:
        if img.size != mask.size:
            size_mismatch.append(
                (tp_path.name, img.size, mask.size)
            )

        mask_modes[mask.mode] += 1

        # 마스크에 실제로 등장하는 픽셀값 확인
        values = np.unique(np.array(mask))
        mask_values.update(values.tolist())

print("\n[GT Mask 검증 결과]")
print("전체 조작 이미지:", len(tp_files))
print("매칭 실패:", len(missing_masks))
print("이미지–마스크 크기 불일치:", len(size_mismatch))
print("마스크 이미지 모드:", dict(mask_modes))
print("마스크 픽셀값 종류:", dict(mask_values))

if missing_masks:
    print("\n매칭 실패 예시:", missing_masks[:5])

if size_mismatch:
    print("\n크기 불일치 예시:", size_mismatch[:5])