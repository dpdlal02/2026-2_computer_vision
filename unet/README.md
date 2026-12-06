# U-Net Baseline

CASIA v2 데이터셋을 이용한 이미지 조작 영역 탐지(Image Manipulation Localization)의 CNN 기반 Baseline 모델입니다.

U-Net의 Encoder-Decoder 구조와 Skip Connection을 활용하여 이미지 내 조작 영역을 픽셀 단위로 탐지합니다. DINOv2 기반 모델과의 공정한 성능 비교를 위해 동일한 전처리 데이터 및 Train/Validation/Test Split을 사용합니다.

## 1. Model Architecture

사전학습된 Backbone을 사용하지 않고 기본 U-Net 구조를 직접 구현합니다.

| Component | Configuration |
| --- | --- |
| Model | U-Net |
| Architecture | CNN-based Encoder-Decoder |
| Input Size | 3 × 280 × 280 |
| Encoder Channels | 32 → 64 → 128 → 256 → 512 |
| Convolution Block | [3×3 Conv → BatchNorm → ReLU] × 2 |
| Downsampling | Max Pooling |
| Upsampling | Bilinear Interpolation |
| Skip Connection | Encoder-Decoder Concatenation |
| Output Size | 1 × 280 × 280 |
| Pretrained Weights | None |

Encoder에서는 공간 해상도를 점진적으로 줄이면서 특징을 추출하고, Decoder에서는 공간 해상도를 복원합니다.

Skip Connection을 통해 Encoder의 특징을 Decoder에 전달하여 조작 영역 탐지에 필요한 공간적 세부 정보와 경계 정보를 보존합니다.

최종 출력은 입력 이미지와 동일한 공간 해상도의 1채널 Logits이며, Sigmoid를 적용하여 픽셀별 조작 확률을 계산합니다.

## 2. Dataset

CASIA v2의 전처리된 280×280 이미지와 Ground Truth Mask, Valid Mask를 사용합니다.

- Copy-Move: 동일 이미지 내 영역을 복사하여 붙여넣는 조작
- Splicing: 서로 다른 이미지의 일부 영역을 결합하는 조작

데이터셋 구성 및 전처리 방법은 [Dataset & Preprocessing](../data/README.md)을 참고합니다.

### 2.1. Data Loading

전처리 과정에서 생성된 `manifest.csv`, `train.csv`, `val.csv`, `test.csv`를 이용하여 데이터를 로딩합니다.

학습 전 다음 항목을 검증합니다.

- CSV와 실제 이미지 및 마스크 파일의 일치 여부
- 이미지 및 마스크의 크기와 픽셀값 범위
- Train/Validation/Test 간 원본 그룹 중복 여부
- Train/Validation/Test 간 동일 RGB 이미지 중복 여부

기존 데이터 분할을 그대로 사용하며, 모델 학습 과정에서 데이터를 다시 분할하지 않습니다.

### 2.2. Normalization

- RGB Image: 픽셀값을 255로 나누어 0~1 범위로 변환
- Ground Truth Mask: 0/1 유지
- Valid Mask: 0/1 유지

별도의 mean/std 정규화는 적용하지 않습니다.

### 2.3. Data Augmentation

Train Split에만 다음 데이터 증강을 적용합니다.

| Augmentation | Configuration |
| --- | --- |
| Horizontal Flip | Probability = 0.5 |
| Vertical Flip | Probability = 0.5 |
| Random Rotation | 0°, 90°, 180°, 270° |

이미지와 Ground Truth Mask, Valid Mask에 동일한 공간 변환을 적용하여 픽셀 간 위치 관계를 유지합니다.

Validation 및 Test Split에는 데이터 증강을 적용하지 않습니다.

## 3. Training Configuration

| Parameter | Configuration |
| --- | --- |
| Input Size | 280 × 280 |
| Base Channels | 32 |
| Batch Size | 8 |
| Maximum Epochs | 150 |
| Optimizer | AdamW |
| Learning Rate | 3e-4 |
| Weight Decay | 1e-4 |
| Loss Function | Masked BCE + Dice Loss |
| Early Stopping Patience | 15 |
| Model Selection | Minimum Validation Loss |
| Random Seed | 42 |
| Mixed Precision (AMP) | Enabled on CUDA |
| Number of Workers | 0 |

### 3.1. Loss Function

픽셀 단위 클래스 불균형을 고려하여 Binary Cross Entropy(BCE)와 Dice Loss를 결합하여 사용합니다.

```text
Total Loss = Masked BCE Loss + Masked Dice Loss
```

- BCE Loss: 각 픽셀의 조작 여부에 대한 분류 오차를 계산합니다.
- Dice Loss: 예측 영역과 실제 조작 영역 간의 중첩 정도를 반영합니다.
- Valid Mask: Resize + Padding 과정에서 추가된 패딩 영역을 손실 계산에서 제외합니다.

### 3.2. Model Selection

Validation Loss가 가장 낮은 모델을 Best Checkpoint로 저장합니다.

Validation Loss가 15 Epoch 동안 개선되지 않으면 Early Stopping을 적용합니다.

학습 과정에서 Validation F1 및 IoU는 Threshold 0.5를 기준으로 계산하며, Best Checkpoint 선정에는 Validation Loss만 사용합니다.

## 4. Threshold Selection & Evaluation

### 4.1. Threshold Selection

학습 완료 후 Best Checkpoint를 불러와 Validation Split에서 Threshold를 탐색합니다.

| Parameter | Configuration |
| --- | --- |
| Threshold Candidates | 0.1, 0.2, ..., 0.9 |
| Selection Split | Validation |
| Selection Metric | Macro F1 |
| Tie-breaking | Smaller Threshold |

Validation F1이 가장 높은 Threshold를 선택하며, 동일한 성능을 보이는 후보가 존재할 경우 더 작은 Threshold를 사용합니다.

선택한 Threshold를 Test Split에 동일하게 적용합니다. Test 데이터는 모델 및 Threshold 선정에 사용하지 않습니다.

### 4.2. Evaluation Metrics

| Metric | Description |
| --- | --- |
| Pixel F1 | 예측 조작 영역과 실제 조작 영역의 일치 정도 |
| IoU | 예측 영역과 실제 영역의 합집합에 대한 교집합의 비율 |
| AUROC | 픽셀별 조작 확률의 정상/조작 영역 구분 능력 |
| Precision | 조작 영역으로 예측한 픽셀 중 실제 조작 픽셀의 비율 |
| Recall | 실제 조작 픽셀 중 올바르게 탐지한 픽셀의 비율 |

모든 평가지표는 Valid Mask를 적용하여 패딩 영역을 제외한 실제 이미지 영역에서 계산합니다.

각 이미지의 평가지표를 계산한 후 이미지별 평균(Macro Average)을 사용합니다. AUROC 계산이 불가능한 이미지는 AUROC 평균에서 제외하며, 제외된 이미지 수를 별도로 기록합니다.

### 4.3. Evaluation Groups

전체 성능뿐만 아니라 조작 유형별 및 조작 영역 크기별 성능을 분석합니다.

| Category | Groups |
| --- | --- |
| Overall | All Images |
| Manipulation Type | Copy-Move, Splicing |
| Manipulation Area | 0–1%, 1–5%, 5–10%, 10-20%, >20% |

조작 영역 비율은 Valid Mask로 정의된 실제 이미지 영역에서 Ground Truth Mask의 조작 픽셀이 차지하는 비율로 계산합니다.

이를 통해 조작 유형 및 조작 영역 크기에 따른 모델의 탐지 성능 차이를 분석합니다.

## 5. Project Structure

```text
unet/
├── unet_baseline.ipynb
└── README.md
```

`unet_baseline.ipynb`는 다음 과정을 포함합니다.

1. 실행 환경 및 학습 설정
2. 데이터 검증 및 DataLoader 구성
3. U-Net 모델 정의
4. 손실 함수 및 평가지표 정의
5. 모델 학습 및 Checkpoint 저장
6. Validation Threshold 탐색
7. Test 성능 평가
8. 학습 결과 및 예측 영역 시각화

학습 결과, Checkpoint 및 생성된 평가 파일은 저장소에 포함하지 않습니다.

## 6. Installation & Execution

### 6.1. Dependencies

```bash
python -m pip install torch numpy pandas pillow matplotlib scikit-learn tqdm ipykernel
```

GPU를 사용하는 경우 실행 환경에 맞는 CUDA 지원 PyTorch를 설치합니다.

### 6.2. Dataset Preparation

[data/README.md](../data/README.md)의 안내에 따라 CASIA v2 데이터셋을 준비하고 전처리를 수행합니다.

전처리 결과는 다음과 같은 구조를 가져야 합니다.

```text
PROJECT_ROOT/
├── data/
│   └── processed/
│       └── casia2_280_<RUN_ID>/
│           ├── train/
│           ├── val/
│           ├── test/
│           ├── manifest.csv
│           ├── train.csv
│           ├── val.csv
│           ├── test.csv
│           └── config.json
└── unet/
    ├── unet_baseline.ipynb
    └── README.md
```

각 Split 폴더에는 `images/`, `masks/`, `valid_masks/`가 포함되어야 합니다.

### 6.3. Environment Configuration

`unet_baseline.ipynb`의 첫 번째 코드 셀에서 실행 환경과 데이터 경로를 설정합니다.

#### Local Environment

```python
ENVIRONMENT = "LOCAL"
PROJECT_ROOT = "YOUR_PROJECT_PATH"
DATASET_VERSION = "casia2_280_<RUN_ID>"
COPY_DATA_TO_CONTENT = False
```

#### Google Colab

```python
ENVIRONMENT = "COLAB"
PROJECT_ROOT = "/content/drive/MyDrive/CV_Project"
DATASET_VERSION = "casia2_280_<RUN_ID>"
MOUNT_GOOGLE_DRIVE = True
COPY_DATA_TO_CONTENT = True
```

`COPY_DATA_TO_CONTENT=True`로 설정하면 전처리된 데이터셋을 Colab 런타임의 로컬 저장소에 복사하여 데이터 로딩 속도를 개선할 수 있습니다.

학습 결과 및 Checkpoint는 Google Drive에 저장되며, 복사된 데이터 캐시는 런타임 종료 시 삭제됩니다.

데이터셋이 기본 경로와 다른 위치에 존재하는 경우 `DATA_ROOT_OVERRIDE`를 통해 데이터 경로를 직접 지정할 수 있습니다.

### 6.4. Execution Modes

| Mode | Description |
| --- | --- |
| `SMOKE_TEST` | 소량의 데이터로 1 Epoch 학습 및 코드 동작 검증 |
| `FULL_TRAIN` | 전체 데이터셋을 이용한 모델 학습 및 평가 |
| `EVALUATE_ONLY` | 저장된 Checkpoint를 이용한 평가 |

#### Full Training

```python
CFG["mode"] = "FULL_TRAIN"
CFG["resume"] = False
CFG["checkpoint"] = None
```

노트북을 위에서부터 순서대로 실행하면 학습, Threshold 선정, Test 평가 및 결과 시각화가 수행됩니다.

#### Smoke Test

```python
CFG["mode"] = "SMOKE_TEST"
CFG["resume"] = False
CFG["checkpoint"] = None
```

소량의 데이터를 이용하여 전체 파이프라인의 정상 동작 여부를 확인합니다.

Smoke Test 결과는 모델의 실제 성능으로 해석하지 않습니다.

#### Evaluation Only

```python
CFG["mode"] = "EVALUATE_ONLY"
CFG["checkpoint"] = "PATH_TO_BEST_MODEL.pth"
```

저장된 모델을 불러와 추가 학습 없이 Validation Threshold 선정 및 Test 평가를 수행합니다.

#### Resume Training

```python
CFG["mode"] = "FULL_TRAIN"
CFG["resume"] = True
```

기존 `last_model.pth`를 이용하여 중단된 학습을 이어서 진행합니다.

모델 가중치뿐만 아니라 Optimizer, AMP Scaler, 학습 기록 및 난수 상태도 함께 복원합니다.

## 7. Experiment Outputs

실험 결과는 실행 시각을 기반으로 생성된 고유한 RUN_ID 디렉터리에 저장되며, 기존 실험 결과를 덮어쓰지 않습니다.

```text
results/unet/<RUN_ID>/
├── checkpoints/
│   ├── best_model.pth
│   └── last_model.pth
├── metrics/
│   ├── data_audit.csv
│   ├── training_history.csv
│   ├── threshold_results.csv
│   ├── best_threshold.json
│   ├── test_predictions.csv
│   ├── test_metrics.csv
│   └── run_config.json
└── visualizations/
    ├── learning_curves.png
    ├── prediction_00.png
    ├── prediction_01.png
    ├── prediction_02.png
    └── prediction_03.png
```

### 7.1. Checkpoints

| File | Description |
| --- | --- |
| `best_model.pth` | Validation Loss가 가장 낮은 모델 |
| `last_model.pth` | 마지막 Epoch의 모델 및 학습 상태 |

### 7.2. Metrics

| File | Description |
| --- | --- |
| `data_audit.csv` | 데이터 분할 및 검증 결과 |
| `training_history.csv` | Epoch별 Train/Validation Loss, Validation F1 및 IoU |
| `threshold_results.csv` | Validation Threshold 후보별 성능 |
| `best_threshold.json` | 최종 선택된 Threshold 및 Checkpoint 정보 |
| `test_predictions.csv` | Test 이미지별 평가지표 |
| `test_metrics.csv` | 전체, 조작 유형별, 조작 영역 크기별 평균 성능 |
| `run_config.json` | 실행 설정, 라이브러리 버전 및 데이터 식별 정보 |

### 7.3. Visualizations

- `learning_curves.png`: Train/Validation Loss 및 Validation F1/IoU 변화
- `prediction_*.png`: 원본 이미지, Ground Truth Mask, Prediction Mask 및 Overlay 비교

Smoke Test 결과는 별도의 `smoke_test/` 하위 폴더에 저장됩니다.

## 8. Notes

- 모든 모델은 동일한 전처리 데이터 및 데이터 분할을 사용합니다.
- 손실 함수와 평가지표 계산 시 Valid Mask를 적용하여 패딩 영역을 제외합니다.
- Best Checkpoint 및 Threshold 선정에는 Validation Split만 사용합니다.
- Test Split은 최종 성능 평가에만 사용합니다.
- 데이터셋, 모델 Checkpoint 및 생성된 실험 결과는 Git 추적 대상에서 제외합니다.