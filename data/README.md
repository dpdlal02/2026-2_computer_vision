# Dataset & Preprocessing

이미지 조작 영역 탐지(Image Manipulation Localization)를 위한 CASIA v2 데이터셋의 탐색적 데이터 분석(EDA) 및 전처리 과정을 정리합니다.

U-Net과 DINOv2 기반 모델의 공정한 성능 비교를 위해 동일한 전처리 데이터와 Train/Validation/Test Split을 사용합니다.

## 1. Dataset

### 1.1. CASIA v2

CASIA v2는 이미지 조작 탐지 및 조작 영역 탐지에 사용되는
데이터셋으로, 정상 이미지(Authentic)와 조작 이미지(Tampered)로
구성됩니다.

**Dataset Download**
- [CASIA v2 Dataset](https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-detection-dataset)

본 프로젝트에서는 조작 영역을 픽셀 단위로 탐지하는
Segmentation Task를 수행하므로, Ground Truth Mask가 존재하는
조작 이미지를 학습 및 평가에 사용합니다.

### 1.2. Manipulation Types

- **Copy-Move**: 동일한 이미지 내 특정 영역을 복사하여 다른 위치에 붙여넣는 조작
- **Splicing**: 서로 다른 이미지의 일부 영역을 결합하는 조작

CASIA v2의 파일명에 포함된 유형 코드 `S`(Copy-Move)와 `D`(Splicing)를 기준으로 조작 유형을 구분합니다.

## 2. Exploratory Data Analysis (EDA)

### 2.1. Data Validation

조작 이미지와 Ground Truth Mask의 매칭 여부 및 크기 일치 여부를 검증하였습니다.

| Category | Copy-Move | Splicing | Total |
| --- | ---: | ---: | ---: |
| Original Images | 3,274 | 1,849 | 5,123 |
| GT Matching Failure | 58 | 84 | 142 |
| Size Mismatch | 11 | 6 | 17 |
| Valid Images | 3,205 | 1,759 | 4,964 |

전체 조작 이미지 5,123장 중 GT 매칭에 실패한 142장과 이미지-마스크 크기가 일치하지 않는 17장을 제외하여 최종적으로 4,964장을 사용합니다.

### 2.2. Manipulation Area Distribution

조작 영역 비율은 전체 이미지 픽셀 중 Ground Truth Mask에서 조작 영역으로 표시된 픽셀의 비율로 정의합니다.

| Metric | Overall | Copy-Move | Splicing |
| --- | ---: | ---: | ---: |
| Number of Images | 4,964 | 3,205 | 1,759 |
| Mean Area Ratio | 8.89% | 6.52% | 13.20% |
| Median Area Ratio | 3.10% | 2.33% | 6.13% |
| Area Ratio ≤ 5% | 약 61.8% | 70.83% | 45.31% |
| Maximum Area Ratio | 96.30% | 64.58% | 96.30% |

주요 분석 결과는 다음과 같습니다.

- 전체 이미지의 약 61.8%에서 조작 영역이 이미지 면적의 5% 이하로 나타납니다.
- Copy-Move는 Splicing보다 상대적으로 작은 조작 영역을 포함하는 경우가 많습니다.
- 정상 픽셀에 비해 조작 픽셀이 적어 픽셀 단위 클래스 불균형이 존재합니다.
- 조작 유형별 성능 차이를 해석할 때 조작 영역 크기의 차이를 함께 고려해야 합니다.

이러한 데이터 특성을 고려하여 Pixel Accuracy 대신 Pixel F1, IoU, AUROC를 주요 평가지표로 사용하며, 조작 유형별 및 조작 영역 크기별 성능을 추가로 분석합니다.

### 2.3. Image Resolution

| Metric | Authentic | Tampered |
| --- | ---: | ---: |
| Mean Width | 381.79 | 450.29 |
| Mean Height | 316.14 | 343.99 |
| Median Width | 384 | 384 |
| Median Height | 256 | 256 |
| Mean Aspect Ratio | 1.27 | 1.36 |

전체 12,614장 중 9,740장이 384×256 또는 256×384 해상도를 가지며, 대부분의 이미지가 정사각형이 아닌 형태로 구성되어 있습니다.

따라서 이미지의 형태 왜곡과 조작 영역의 손실을 최소화하기 위해 종횡비를 유지하는 Resize + Padding 방식을 적용합니다.

## 3. Preprocessing

### 3.1. Image and Mask Validation

조작 이미지와 Ground Truth Mask를 매칭하고 다음 조건을 검증합니다.

- GT 파일 존재 여부
- 이미지 및 마스크 읽기 가능 여부
- 이미지와 마스크의 크기 일치 여부
- RGB 마스크의 채널 일치 여부
- RGBA 마스크의 Alpha 채널 검증
- 빈 마스크 및 전체 영역 마스크 여부
- 조작 유형 식별 가능 여부

GT 파일은 원본 이미지의 stem을 기준으로 `{image_stem}_gt.png` 형식으로 매칭합니다.

EDA에서 생성한 `mask_area_statistics.csv`와 전처리 대상 파일 목록을 비교하여 데이터의 일관성을 확인합니다.

### 3.2. Resize and Padding

모든 이미지와 마스크는 종횡비를 유지하면서 280×280 크기로 변환합니다.

| Parameter | Configuration |
| --- | --- |
| Input Size | 280 × 280 |
| Image Resize | Aspect Ratio 유지 |
| Image Interpolation | Bilinear |
| Mask Interpolation | Nearest Neighbor |
| Padding | 중앙 정렬, Zero Padding |
| Image Format | RGB PNG |
| Mask Format | Binary PNG (0/1) |

280×280은 DINOv2 ViT-S/14의 Patch Size인 14의 배수이며, U-Net과 DINOv2에 동일한 입력 크기를 적용하기 위해 사용합니다.

리사이즈 이후 조작 영역이 완전히 사라지는 이미지가 존재하는지 추가로 검사합니다. 조작 영역이 작다는 이유만으로 이미지를 제거하거나 마스크를 팽창시키지 않습니다.

### 3.3. Ground Truth Mask

L, RGB, RGBA 형식의 Ground Truth Mask를 단일 채널 Grayscale로 변환한 후 이진화합니다.

```python
mask = (np.asarray(gt.convert("L")) > 127).astype(np.uint8)
```

- 0: 정상 영역
- 1: 조작 영역

Nearest Neighbor Interpolation을 사용하여 리사이즈 과정에서도 이진 마스크의 값을 유지합니다.

### 3.4. Valid Mask

Resize + Padding 과정에서 추가된 패딩 영역이 학습 및 평가에 영향을 주지 않도록 Valid Mask를 생성합니다.

- 1: 실제 이미지 영역
- 0: 패딩 영역

Loss 및 평가지표 계산 시 Valid Mask를 사용하여 패딩 영역을 제외합니다.

### 3.5. Normalization and Augmentation

전처리 단계에서는 이미지 정규화 및 데이터 증강을 적용하지 않습니다.

- RGB 이미지는 uint8 형식(0~255)으로 저장합니다.
- 학습 시 RGB 픽셀값을 0~1 범위로 변환하고 모델별 mean/std 정규화를 적용합니다.
- Ground Truth Mask와 Valid Mask는 0/1 값을 그대로 사용합니다.
- 데이터 증강은 학습 코드에서 Train Split에만 적용하며, 공간 변환은 이미지와 두 마스크에 동일하게 적용합니다.

## 4. Data Split

### 4.1. Source Group-based Split

이미지 단위의 무작위 분할은 동일한 원본 이미지에서 생성된 조작 이미지가 서로 다른 Split에 포함될 수 있다는 문제가 있습니다.

이를 방지하기 위해 원본 이미지의 연결 관계를 기반으로 그룹을 생성하고, 그룹 단위로 Train/Validation/Test를 분할합니다.

1. CASIA v2 파일명의 원본 참조 ID 후보를 추출합니다.
2. 원본 ID를 하나라도 공유하는 이미지들을 동일한 그룹으로 연결합니다.
3. Splicing 이미지의 경우 두 원본 ID를 모두 고려합니다.
4. 동일한 RGB 이미지 해시를 가지는 이미지도 동일한 그룹으로 연결합니다.
5. Union-Find를 이용하여 연결요소를 구성합니다.
6. 그룹을 분리하지 않는 조건에서 유형별 70/15/15 목표 비율에 가까워지도록 데이터를 분할합니다.

Random Seed는 42로 설정하며, 200개의 분할 후보 중 유형별 목표 개수와의 오차가 가장 작은 유효한 분할을 선택합니다.

모델 성능은 데이터 분할 과정에 사용하지 않습니다.

### 4.2. Split Configuration

| Parameter | Configuration |
| --- | --- |
| Split Method | Source Group-based Split |
| Target Train Ratio | 70% |
| Target Validation Ratio | 15% |
| Target Test Ratio | 15% |
| Random Seed | 42 |
| Split Candidates | 200 |
| Number of Source Groups | 992 |
| Largest Group Size | 2,874 |

큰 연결 그룹이 존재하기 때문에 실제 분할 비율은 목표 비율인 70/15/15와 차이가 발생할 수 있습니다.

정확한 분할 비율보다 동일 원본 그룹이 서로 다른 Split에 포함되지 않는 것을 우선하며, 실제 분할 개수 및 비율은 전처리 과정에서 생성되는 `split_summary.csv`를 통해 확인할 수 있습니다.

### 4.3. Data Leakage Validation

| Validation Item | Result |
| --- | ---: |
| Valid Image-Mask Pairs | 4,964 |
| Excluded Images | 159 |
| Disappeared Masks after Resize | 0 |
| Source Groups | 992 |
| Shared Source ID Candidates across Splits | 0 |
| Identical RGB Duplicates across Splits | 0 |

파일명에서 추출한 원본 ID 후보 및 동일 RGB 이미지 해시를 기준으로 Split 간 중복이 존재하지 않음을 확인하였습니다.

다만 파일명에 기록되지 않은 원본 관계나 서로 다른 ID로 등록된 유사 이미지까지 완전히 검증하는 것은 아니므로, 모든 형태의 데이터 누수가 제거되었다고 단정하지 않습니다.

## 5. Project Structure

```text
data/
├── eda/
│   ├── 01_dataset_check.py
│   ├── 02_visualize_masks.py
│   ├── 03_mask_check.py
│   ├── 04_mask_area_eda.py
│   ├── 05_image_resolution_eda.py
│   ├── 06_filename_analysis.py
│   └── 07_manipulation_type_eda.py
├── casia2_preprocessing.ipynb
└── README.md
```

### EDA Scripts

| File | Description |
| --- | --- |
| `01_dataset_check.py` | 데이터셋 구성 및 이미지-GT 매칭 검사 |
| `02_visualize_masks.py` | 원본 이미지, GT Mask 및 Overlay 시각화 |
| `03_mask_check.py` | GT Mask 채널 및 픽셀값 검사 |
| `04_mask_area_eda.py` | 조작 영역 비율 분석 및 통계 CSV 생성 |
| `05_image_resolution_eda.py` | 이미지 해상도 및 종횡비 분석 |
| `06_filename_analysis.py` | 파일명 패턴 및 조작 유형별 데이터 검증 |
| `07_manipulation_type_eda.py` | 조작 유형별 이미지 수 및 조작 영역 분포 분석 |

### Preprocessing Notebook

| File | Description |
| --- | --- |
| `casia2_preprocessing.ipynb` | 데이터 검증, Resize + Padding, Binary/Valid Mask 생성, 그룹 기반 분할 및 결과 저장 |

원본 데이터셋과 EDA 및 전처리 과정에서 생성되는 결과물은 저장소에 포함하지 않습니다.

## 6. Running EDA & Preprocessing

### 6.1. Dependencies

```bash
python -m pip install numpy pandas pillow matplotlib tqdm ipykernel
```

노트북 마지막의 PyTorch 기반 학습 보조 함수를 사용하는 경우 PyTorch가 추가로 필요합니다.

### 6.2. Dataset Preparation

1.1절의 다운로드 링크를 통해 CASIA v2 원본 데이터셋과 Ground Truth Mask를 준비한 후 다음과 같이 배치합니다.

```text
PROJECT_ROOT/
└── data/
    ├── CASIA2/
    │   ├── Au/
    │   ├── Tp/
    │   └── CASIA 2 Groundtruth/
    ├── eda/
    ├── casia2_preprocessing.ipynb
    └── README.md
```

- `Au/`: 정상 이미지
- `Tp/`: 조작 이미지
- `CASIA 2 Groundtruth/`: 조작 영역 Ground Truth Mask

원본 데이터셋은 별도로 준비해야 하며, 전처리 과정에서 원본 이미지 및 마스크를 변경하지 않습니다.

### 6.3. Running EDA

프로젝트 루트 디렉터리에서 다음 명령어를 순서대로 실행합니다.

```bash
python data/eda/01_dataset_check.py
python data/eda/02_visualize_masks.py
python data/eda/03_mask_check.py
python data/eda/04_mask_area_eda.py
python data/eda/05_image_resolution_eda.py
python data/eda/06_filename_analysis.py
python data/eda/07_manipulation_type_eda.py
```

EDA 과정에서 생성되는 통계 파일 및 시각화 결과는 `results/eda/`에 저장됩니다.

특히 `04_mask_area_eda.py` 실행 시 다음 파일이 생성됩니다.

```text
results/eda/mask_area_statistics.csv
```

해당 CSV는 이미지별 조작 영역 비율 및 마스크 검증 정보를 포함하며, 이후 전처리 과정에서 EDA 결과와 전처리 대상 이미지 목록을 대조하는 데 사용됩니다.

`07_manipulation_type_eda.py` 역시 해당 CSV를 사용하므로 `04_mask_area_eda.py`를 먼저 실행해야 합니다.

EDA 결과 파일은 저장소에 포함하지 않으므로 전처리 실행 전에 직접 생성해야 합니다.

### 6.4. Running Preprocessing

`casia2_preprocessing.ipynb`를 열고 설정 셀의 프로젝트 경로를 실행 환경에 맞게 변경합니다.

```python
PROJECT_ROOT = Path("YOUR_PROJECT_PATH")
TARGET_SIZE = 280
SEED = 42
ALLOW_DISAPPEARED_EXCLUSION = False
```

노트북을 위에서부터 순서대로 실행하면 다음 과정이 수행됩니다.

1. 이미지 및 Ground Truth Mask 검증
2. 기존 EDA 결과와 파일 목록 대조
3. 원본 연결 그룹 생성
4. Train/Validation/Test 분할
5. 이미지, GT Mask, Valid Mask 저장
6. 전처리 결과 검증 및 시각화

실행할 때마다 새로운 `RUN_ID`를 생성하여 기존 전처리 결과를 덮어쓰지 않습니다.

모든 모델의 공정한 비교를 위해 팀에서 생성한 동일한 전처리 결과를 사용하며, 모델별로 데이터를 다시 분할하지 않습니다.

## 7. Preprocessing Outputs

전처리 결과는 `data/processed/casia2_280_<RUN_ID>/`에 저장됩니다.

```text
casia2_280_<RUN_ID>/
├── train/
│   ├── images/
│   ├── masks/
│   └── valid_masks/
├── val/
│   ├── images/
│   ├── masks/
│   └── valid_masks/
├── test/
│   ├── images/
│   ├── masks/
│   └── valid_masks/
├── manifest.csv
├── train.csv
├── val.csv
├── test.csv
└── config.json
```

| File | Description |
| --- | --- |
| `manifest.csv` | 전체 이미지 정보, 조작 유형, 영역 비율, 그룹 및 Split 정보 |
| `train.csv` | 학습 데이터 목록 |
| `val.csv` | 검증 데이터 목록 |
| `test.csv` | 테스트 데이터 목록 |
| `config.json` | 전처리 설정 및 분할 결과 |

### Validation Reports

데이터 검증 및 분할 관련 보고서는 `results/preprocessing/<RUN_ID>/`에 저장됩니다.

| File | Description |
| --- | --- |
| `excluded_files.csv` | 제외된 이미지 및 제외 사유 |
| `validated_pairs.csv` | 검증된 이미지-마스크 정보 |
| `eda_comparison.csv` | 기존 EDA와 전처리 파일 목록 비교 |
| `disappeared_masks.csv` | 리사이즈 후 조작 영역 소실 검사 |
| `source_group_sizes.csv` | 원본 연결 그룹별 이미지 수 |
| `source_membership.csv` | 이미지, 원본 ID 후보 및 그룹 대응 관계 |
| `cross_split_duplicates.csv` | Split 간 동일 RGB 이미지 검사 |
| `shared_source_candidates.csv` | Split 간 공유 원본 ID 후보 검사 |
| `split_summary.csv` | Split 및 조작 유형별 데이터 분포 |
| `preprocessing_samples.png` | 전처리 이미지, 마스크 및 Overlay 시각화 |

## 8. Notes for Model Training

- Ground Truth Mask와 Valid Mask는 0/1로 저장되므로 255로 나누지 않습니다.
- BCE, Dice Loss 및 평가지표 계산 시 패딩 영역을 제외합니다.
- 모델별 사전학습 가중치에 맞는 mean/std 정규화를 적용합니다.
- 모든 모델에서 동일한 Train/Validation/Test Split을 사용합니다.
- Test 데이터는 모델 학습 및 하이퍼파라미터 선정에 사용하지 않습니다.

원본 데이터셋, EDA 결과, 전처리 결과 및 생성된 검증 보고서는 Git 추적 대상에서 제외하며, 제공된 코드를 통해 재생성할 수 있습니다.