# Image Manipulation Localization: CNN vs. Transformer

2026-2 Computer Vision Team Project

## 1. Project Overview

본 프로젝트는 이미지 내 조작 영역을 픽셀 단위로 탐지하는 Image Manipulation Localization을 수행하고, CNN 기반 모델과 Transformer 기반 모델의 성능 및 특징 표현 방식의 차이를 분석하는 것을 목표로 합니다.

CASIA v2 데이터셋을 기반으로 대표적인 이미지 조작 유형인 Copy-Move와 Splicing을 탐지하며, U-Net과 DINOv2 기반 모델을 비교합니다.

초기 실험에서 사전학습된 DINOv2 기반 모델이 CNN 기반 U-Net보다 낮은 성능을 보임에 따라, DINOv2의 특징 추출 방식과 공간적 세부 정보 보존의 한계를 분석하고 이를 보완하기 위한 단계적 실험을 수행합니다.

### Research Objectives

- CNN 기반 U-Net과 Transformer 기반 DINOv2의 조작 영역 탐지 성능 비교
- Threshold에 따른 조작 영역 탐지 성능 변화 분석
- Multi-layer Feature Fusion을 통한 특징 표현 보완
- Partial Fine-Tuning을 통한 Task-specific Feature 학습
- CNN Spatial Skip Connection을 통한 공간적 세부 정보 보완
- 조작 유형 및 조작 영역 크기에 따른 모델별 성능 차이 분석

## 2. Dataset

### 2.1. CASIA v2

본 프로젝트에서는 CASIA v2 Image Tampering Detection Dataset을 사용합니다.

| Category | Number of Images |
| --- | ---: |
| Authentic Images | 7,491 |
| Tampered Images | 5,123 |
| Total | 12,614 |

조작 영역 탐지를 위해 Ground Truth Mask가 존재하는 Tampered Image를 대상으로 실험을 수행합니다.

Ground Truth 매칭 실패 및 이미지와 마스크의 크기 불일치 사례를 제외하여 총 4,964장의 조작 이미지를 사용합니다.

### 2.2. Manipulation Types

| Manipulation Type | Description | Number of Images |
| --- | --- | ---: |
| Copy-Move | 동일 이미지 내 특정 영역을 복사하여 다른 위치에 삽입 | 3,205 |
| Splicing | 서로 다른 이미지의 영역을 결합 | 1,759 |
| Total | | 4,964 |

### 2.3. Manipulation Area Distribution

| Manipulation Type | Mean Area Ratio | Median Area Ratio | Area ≤ 5% |
| --- | ---: | ---: | ---: |
| Overall | 8.89% | 3.10% | 61.80% |
| Copy-Move | 6.52% | 2.33% | 70.83% |
| Splicing | 13.20% | 6.13% | 45.31% |

전체 데이터셋에서 작은 조작 영역이 높은 비중을 차지하며, 특히 Copy-Move는 Splicing보다 상대적으로 작은 조작 영역을 포함합니다.

이러한 데이터 특성을 바탕으로 조작 유형 및 조작 영역 크기에 따른 모델의 탐지 성능을 분석합니다.

## 3. Data Preprocessing

모든 모델은 동일한 전처리 데이터와 Train/Validation/Test Split을 사용합니다.

### Preprocessing Pipeline

```text
CASIA v2 Dataset
        ↓
Image & Ground Truth Matching
        ↓
Data Validation
        ↓
Aspect Ratio-preserving Resize
        ↓
Zero Padding (280 × 280)
        ↓
Binary Ground Truth & Valid Mask
        ↓
Source Group-based Data Split
        ↓
Train / Validation / Test
```

| Component | Configuration |
| --- | --- |
| Input Size | 280 × 280 |
| Resize | Aspect Ratio Preserving |
| Image Interpolation | Bilinear |
| Mask Interpolation | Nearest Neighbor |
| Padding | Zero Padding |
| Ground Truth Mask | Binary (0/1) |
| Valid Mask | Original Image Region = 1, Padding = 0 |
| Data Split | Source Group-based Split |
| Random Seed | 42 |

동일한 원본 이미지에서 파생된 조작 이미지가 서로 다른 Split에 포함되는 문제를 줄이기 위해 Source ID 및 이미지 Hash를 기반으로 그룹을 구성하고 데이터를 분할합니다.

Valid Mask를 활용하여 손실 및 평가지표 계산 시 패딩 영역을 제외합니다.

상세한 EDA, 전처리 과정 및 데이터 생성 방법은 [data/README.md](data/README.md)를 참고합니다.

## 4. Methodology

### 4.1. U-Net Baseline

CNN 기반 Encoder-Decoder 구조인 U-Net을 Baseline으로 사용합니다.

Encoder에서 단계적으로 특징을 추출하고, Decoder에서 공간 해상도를 복원합니다. Encoder와 Decoder 사이의 Skip Connection을 통해 고해상도 특징을 전달하여 조작 영역의 위치 및 경계 정보를 보존합니다.

- CNN-based Encoder-Decoder
- Multi-resolution Feature Maps
- Encoder-Decoder Skip Connections
- Pixel-level Binary Segmentation

상세 모델 구조 및 실행 방법: [unet/README.md](unet/README.md)

### 4.2. DINOv2 Baseline

사전학습된 DINOv2 ViT-S/14를 Backbone으로 사용하고 SegFormer 방식의 Decoder를 결합합니다.

Backbone 전체를 Freeze한 상태에서 마지막 Transformer Block의 특징을 이용하여 조작 영역을 예측합니다.

| Component | Configuration |
| --- | --- |
| Backbone | DINOv2 ViT-S/14 |
| Patch Size | 14 × 14 |
| Feature Resolution | 20 × 20 |
| Feature Extraction | Block 12 |
| Backbone Training | Frozen |
| Decoder | SegFormer-style Decoder |

### 4.3. Threshold Sensitivity Analysis

Frozen Multi-layer Feature Fusion 모델의 픽셀별 조작 확률에 대해 다양한 Threshold를 적용하여 성능 변화를 분석합니다.

Validation Split에서 Macro F1을 기준으로 최적 Threshold를 선정하고, 해당 Threshold를 Test Split에 고정하여 적용합니다.

고정 Threshold 0.5와 최적 Threshold 적용 결과를 비교하여 모델 구조 변경 없이 얻을 수 있는 성능 개선을 분석합니다.

### 4.4. Multi-layer Feature Fusion

DINOv2의 마지막 Transformer Block 특징만 사용하는 대신 Block 3, 6, 9, 12의 특징을 추출하여 Decoder에서 결합합니다.

서로 다른 깊이에서 추출한 특징을 활용하여 마지막 Block에만 의존하는 특징 표현의 한계를 보완하고자 합니다.

Backbone 전체는 Freeze 상태로 유지하며 Decoder만 학습합니다.

### 4.5. Partial Fine-Tuning

Multi-layer Feature Fusion 구조를 유지하면서 DINOv2 Backbone의 마지막 일부 Transformer Block을 Unfreeze합니다.

| Experiment | Feature Blocks | Trainable Backbone Blocks |
| --- | --- | --- |
| Frozen Feature Fusion | 3, 6, 9, 12 | None |
| Partial FT Last 2 | 3, 6, 9, 12 | 11, 12 |
| Partial FT Last 3 | 3, 6, 9, 12 | 10, 11, 12 |
| Partial FT Last 4 | 3, 6, 9, 12 | 9, 10, 11, 12 |

Backbone과 Decoder에 서로 다른 Learning Rate를 적용하며, Decoder의 Learning Rate는 Validation Macro F1을 기준으로 선정합니다.

이를 통해 사전학습된 DINOv2의 특징 표현을 이미지 조작 영역 탐지 Task에 적응시키고, Fine-Tuning 범위에 따른 성능 변화를 분석합니다.

DINOv2 Baseline, Threshold Sensitivity Analysis, Multi-layer Feature Fusion 및 Partial Fine-Tuning의 상세 내용은 [dinov2/README.md](dinov2/README.md)를 참고합니다.

### 4.6. CNN Spatial Skip Connection

DINOv2의 Patch 기반 특징 추출 과정에서 발생할 수 있는 공간적 세부 정보 손실을 보완하기 위해 CNN 기반 Spatial Skip Connection을 추가합니다.

Partial Fine-Tuning Last 4 Blocks 모델을 기반으로 CNN에서 추출한 고해상도 특징을 Decoder에 결합합니다.

| Experiment | DINOv2 Feature Resolution | CNN Skip Resolution |
| --- | --- | --- |
| Single-stage | 20 × 20 | 70 × 70 |
| Two-stage | 20 × 20 | 70 × 70, 140 × 140 |

Single-stage는 70×70 CNN Feature를 결합하고, Two-stage는 70×70 및 140×140 CNN Feature를 단계적으로 결합합니다.

두 모델 모두 DINOv2의 마지막 4개 Transformer Block과 Decoder, CNN Branch를 함께 학습합니다.

Head/CNN의 초기 Learning Rate는 Partial Fine-Tuning Last 4 Blocks 실험에서 Validation F1을 기준으로 선정한 0.001을 사용합니다. 최종 CNN Spatial Skip Connection 실험에서는 별도의 Learning Rate Search를 통한 재선정 없이 두 모델에 동일한 초기 Learning Rate를 적용합니다.

상세 모델 구조 및 실행 방법: [dino_cnn_spatial_skip/README.md](dino_cnn_spatial_skip/README.md)

## 5. Experiment Pipeline

```text
                 CASIA v2 Dataset
                         │
                  Data Preprocessing
                         │
              ┌──────────┴──────────┐
              │                     │
        U-Net Baseline       DINOv2 Baseline
              │                     │
              │              Performance Analysis
              │                     │
              │           Multi-layer Feature Fusion
              │                     │
              │           Threshold Sensitivity Analysis
              │                     │
              │              Partial Fine-Tuning
              │              (Last 2 / 3 / 4)
              │                     │
              │           CNN Spatial Skip Connection
              │              (Single / Two-stage)
              │                     │
              └──────────┬──────────┘
                         │
               Final Performance Analysis
```

CNN 기반 U-Net과 Transformer 기반 DINOv2의 초기 성능을 비교한 후, DINOv2의 특징 표현 및 공간적 세부 정보 보존을 개선하기 위한 실험을 단계적으로 수행합니다.

최종적으로 각 개선 방법의 효과와 한계를 분석하고, 이미지 조작 영역 탐지 Task에서 CNN과 Transformer의 특징 표현 방식이 성능에 미치는 영향을 비교합니다.

## 6. Evaluation

### 6.1. Evaluation Metrics

| Metric | Description |
| --- | --- |
| Pixel F1 | Precision과 Recall의 조화평균 |
| IoU | 예측 조작 영역과 실제 조작 영역의 합집합에 대한 교집합의 비율 |
| AUROC | 픽셀별 조작 확률의 정상/조작 영역 구분 능력 |

모든 평가지표는 Valid Mask를 적용하여 패딩 영역을 제외한 실제 이미지 영역에서 계산합니다.

이미지별 평가지표를 계산한 후 Macro Average를 사용합니다.

### 6.2. Evaluation Groups

| Category | Groups |
| --- | --- |
| Overall | All Images |
| Manipulation Type | Copy-Move, Splicing |
| Manipulation Area | 조작 영역 비율에 따른 그룹 |

전체 성능뿐만 아니라 조작 유형 및 조작 영역 크기에 따른 성능을 비교하여 각 모델의 강점과 한계를 분석합니다.

### 6.3. Evaluation Protocol

- 모든 모델에서 동일한 280×280 전처리 데이터를 사용합니다.
- 동일한 Train/Validation/Test Split을 사용합니다.
- 최종 Test Split은 583장의 이미지로 구성됩니다.
- 모델 및 하이퍼파라미터 선정에는 Validation Split을 사용합니다.
- Threshold는 Validation Split을 기준으로 선정합니다.
- Test Split은 최종 성능 평가에 사용합니다.
- Valid Mask를 적용하여 패딩 영역을 평가에서 제외합니다.

## 7. Project Structure

```text
2026-2_computer_vision/
│
├── data/
│   ├── eda/
│   ├── casia2_preprocessing.ipynb
│   └── README.md
│
├── unet/
│   ├── unet_baseline.ipynb
│   └── README.md
│
├── dinov2/
│   ├── configs/
│   │   ├── dino_base.yaml
│   │   ├── dino_feature_fusion.yaml
│   │   ├── dino_ft_last2.yaml
│   │   ├── dino_ft_last3.yaml
│   │   └── dino_ft_last4.yaml
│   ├── connect.py
│   ├── data.py
│   ├── metrics.py
│   ├── models.py
│   ├── prepare_weights.py
│   ├── reporting.py
│   ├── requirements.txt
│   ├── test_protocol.py
│   ├── threshold_sensitivity_analysis.ipynb
│   ├── train.py
│   ├── verify_partial.py
│   ├── weights_provenance.json
│   └── README.md
│
├── dino_cnn_spatial_skip/
│   ├── configs/
│   │   ├── dino_skip_single.yaml
│   │   └── dino_skip_two.yaml
│   ├── connect.py
│   ├── data.py
│   ├── evaluate.py
│   ├── metrics.py
│   ├── models.py
│   ├── reporting.py
│   ├── requirements.txt
│   ├── test_skip.py
│   ├── train.py
│   ├── VALIDATION.txt
│   └── README.md
│
├── .gitignore
└── README.md
```

| Directory | Description |
| --- | --- |
| [data/](data/) | CASIA v2 EDA 및 데이터 전처리 |
| [unet/](unet/) | CNN 기반 U-Net Baseline |
| [dinov2/](dinov2/) | DINOv2 Baseline, Threshold Analysis, Feature Fusion 및 Partial Fine-Tuning |
| [dino_cnn_spatial_skip/](dino_cnn_spatial_skip/) | CNN Spatial Skip Connection Single-stage 및 Two-stage |

## 8. Installation & Execution

### 8.1. Clone Repository

```bash
git clone https://github.com/dpdlal02/2026-2_computer_vision.git
cd 2026-2_computer_vision
```

### 8.2. Dataset Preparation

[data/README.md](data/README.md)의 안내에 따라 CASIA v2 데이터셋을 다운로드하고 EDA 및 전처리를 수행합니다.

전처리 과정에서 생성된 동일한 데이터셋을 모든 모델의 학습 및 평가에 사용합니다.

### 8.3. U-Net Baseline

`unet/unet_baseline.ipynb`를 실행합니다.

노트북 내부의 데이터 경로와 실행 환경을 설정한 후 학습 및 평가를 수행합니다.

상세 실행 방법: [U-Net README](unet/README.md)

### 8.4. DINOv2 Experiments

```bash
cd dinov2
python -m pip install -r requirements.txt
```

사전학습 가중치를 준비하고 각 YAML 파일의 데이터 경로를 설정합니다.

**DINOv2 Baseline**

```bash
python -u train.py train --config configs/dino_base.yaml
```

**Multi-layer Feature Fusion**

```bash
python -u train.py train --config configs/dino_feature_fusion.yaml
```

**Partial Fine-Tuning & Learning Rate Search**

```bash
python -u train.py search --config configs/dino_ft_last2.yaml
python -u train.py search --config configs/dino_ft_last3.yaml
python -u train.py search --config configs/dino_ft_last4.yaml
```

**Final Evaluation**

```bash
python -u train.py evaluate --checkpoint "PATH_TO_BEST_PT"
```

**Threshold Sensitivity Analysis**

`threshold_sensitivity_analysis.ipynb`를 실행합니다.

상세 실행 방법: [DINOv2 README](dinov2/README.md)

### 8.5. CNN Spatial Skip Connection

프로젝트 루트에서 다음 명령어를 실행합니다.

```bash
cd dino_cnn_spatial_skip
python -m pip install -r requirements.txt
```

**Single-stage**

```bash
python -u train.py train --config configs/dino_skip_single.yaml --data-root "DATA_PATH" --device auto
```

**Two-stage**

```bash
python -u train.py train --config configs/dino_skip_two.yaml --data-root "DATA_PATH" --device auto
```

**Final Evaluation**

```bash
python evaluate.py --checkpoint "PATH_TO_BEST_PT" --data-root "DATA_PATH" --device auto
```

상세 실행 방법: [CNN Spatial Skip Connection README](dino_cnn_spatial_skip/README.md)

## 9. Reproducibility

실험의 재현성을 위해 다음 사항을 공통적으로 적용합니다.

- 동일한 전처리 데이터셋 및 데이터 분할
- 실험별 Configuration 관리
- Random Seed 고정
- Validation 기반 모델 및 Threshold 선정
- Checkpoint 및 학습 Configuration 저장
- 이미지별 평가 결과 저장
- Valid Mask 기반 손실 및 평가지표 계산

각 모델의 상세 하이퍼파라미터, 실행 환경, 결과 저장 형식은 개별 디렉터리의 README를 참고합니다.

원본 데이터셋, 전처리 데이터, 사전학습 가중치, 모델 Checkpoint, 캐시 및 생성된 실험 결과는 저장소에 포함하지 않습니다.

## 10. References

- Dong et al., CASIA Image Tampering Detection Evaluation Database, 2013.
- Ronneberger et al., [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), MICCAI 2015.
- Oquab et al., [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193), 2023.