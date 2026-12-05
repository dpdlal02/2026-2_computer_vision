
from pathlib import Path
from PIL import Image
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

TP_DIR = ROOT / "data" / "CASIA2" / "Tp"
GT_DIR = ROOT / "data" / "CASIA2" / "CASIA 2 Groundtruth"

IMAGE_EXTS = {".jpg", ".jpeg", ".tif", ".tiff"}

total_counts = Counter()
valid_counts = Counter()
missing_counts = Counter()
mismatch_counts = Counter()

for tp_path in sorted(TP_DIR.iterdir()):
    if tp_path.suffix.lower() not in IMAGE_EXTS:
        continue

    parts = tp_path.stem.split("_")
    manipulation_code = parts[1]

    total_counts[manipulation_code] += 1

    gt_path = GT_DIR / f"{tp_path.stem}_gt.png"

    if not gt_path.exists():
        missing_counts[manipulation_code] += 1
        continue

    with Image.open(tp_path) as img, Image.open(gt_path) as gt:
        if img.size != gt.size:
            mismatch_counts[manipulation_code] += 1
            continue

    valid_counts[manipulation_code] += 1

print("\n[조작 유형 코드별 데이터 분포]")

for code in sorted(total_counts):
    print(f"\nType: {code}")
    print("전체 이미지:", total_counts[code])
    print("GT 매칭 실패:", missing_counts[code])
    print("크기 불일치:", mismatch_counts[code])
    print("사용 가능 후보:", valid_counts[code])

print("\n전체 사용 가능 후보:", sum(valid_counts.values()))
