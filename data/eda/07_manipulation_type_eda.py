
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results" / "eda"

df = pd.read_csv(
    OUTPUT_DIR / "mask_area_statistics.csv"
)

# 파일명에서 S/D 추출
df["type_code"] = df["filename"].str.split("_").str[1]

type_names = {
    "S": "Copy-Move",
    "D": "Splicing"
}

df["manipulation_type"] = df["type_code"].map(type_names)

print("\n[조작 유형별 이미지 수]")
print(df["manipulation_type"].value_counts(dropna=False))

print("\n[조작 유형별 조작 영역 비율 (%)]")
print(
    df.groupby("manipulation_type")["area_percent"]
    .describe()
    .round(2)
    .to_string()
)

print("\n[조작 영역 5% 이하 비율]")
for name, group in df.groupby("manipulation_type"):
    small = (group["area_percent"] <= 5).mean() * 100
    print(f"{name}: {small:.2f}%")

# Boxplot
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

order = ["Copy-Move", "Splicing"]

data = [
    df.loc[
        df["manipulation_type"] == name,
        "area_percent"
    ]
    for name in order
]

axes[0].boxplot(data, tick_labels=order)
axes[0].set_title("Manipulated Area by Type")
axes[0].set_ylabel("Manipulated Area (%)")

# Histogram
for name in order:
    subset = df[
        df["manipulation_type"] == name
    ]

    axes[1].hist(
        subset["area_percent"],
        bins=40,
        alpha=0.5,
        label=name,
        density=True
    )

axes[1].set_title("Area Distribution by Type")
axes[1].set_xlabel("Manipulated Area (%)")
axes[1].set_ylabel("Density")
axes[1].legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "manipulation_type_area.png",
    dpi=200
)

plt.show()

df.to_csv(
    OUTPUT_DIR / "manipulation_type_statistics.csv",
    index=False
)
