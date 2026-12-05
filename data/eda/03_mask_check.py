from pathlib import Path
from PIL import Image
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GT_DIR = ROOT / "data" / "CASIA2" / "CASIA 2 Groundtruth"

# 이미지 모드별 샘플 수집
samples = defaultdict(list)

for path in sorted(GT_DIR.glob("*.png")):
    with Image.open(path) as img:
        if len(samples[img.mode]) < 3:
            samples[img.mode].append(path)

# 각 모드별 채널값 확인
for mode, paths in samples.items():

    print(f"\n{'=' * 50}")
    print(f"[{mode} Mode]")
    print(f"{'=' * 50}")

    for path in paths:

        with Image.open(path) as img:
            arr = np.array(img)

        print(f"\n파일명: {path.name}")
        print(f"Shape: {arr.shape}")
        print(f"Data type: {arr.dtype}")

        if arr.ndim == 2:
            values, counts = np.unique(
                arr, return_counts=True
            )

            print("Pixel values:", values[:20])
            print("Pixel counts:", counts[:20])

        else:
            for c in range(arr.shape[2]):

                channel = arr[:, :, c]

                values, counts = np.unique(
                    channel, return_counts=True
                )

                print(f"\nChannel {c}")
                print("Pixel values:", values[:20])
                print("Pixel counts:", counts[:20])

            # RGB 채널이 동일한지 확인
            rgb_equal = (
                np.array_equal(arr[:, :, 0], arr[:, :, 1])
                and np.array_equal(arr[:, :, 1], arr[:, :, 2])
            )

            print("\nRGB channels identical:", rgb_equal)

            if arr.shape[2] == 4:
                alpha = arr[:, :, 3]

                print(
                    "Alpha min/max:",
                    alpha.min(),
                    alpha.max()
                )