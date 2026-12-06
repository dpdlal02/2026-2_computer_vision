# DINOv2 Baseline, Feature Fusion & Partial Fine-Tuning

CASIA v2 데이터셋을 이용한 이미지 조작 영역 탐지(Image Manipulation Localization)의 Transformer 기반 모델입니다.

사전학습된 DINOv2 ViT-S/14를 Backbone으로 사용하고, SegFormer 방식의 Decoder를 결합하여 이미지 내 조작 영역을 픽셀 단위로 탐지합니다.

Frozen Baseline을 시작으로 Multi-layer Feature Fusion 및 Partial Fine-Tuning을 단계적으로 적용하여 특징 추출 방식과 Backbone 학습 범위에 따른 성능 변화를 분석합니다.

## 1. Model Architecture

### 1.1. DINOv2 Backbone

| Component | Configuration |
| --- | --- |
| Backbone | DINOv2 ViT-S/14 |
| Pretrained Weights | DINOv2 Pretrained Weights |
| Input Size | 3 × 280 × 280 |
| Patch Size | 14 × 14 |
| Patch Grid | 20 × 20 |
| Number of Patch Tokens | 400 |
| Embedding Dimension | 384 |
| Transformer Blocks | 12 |
| Normalization | LayerNorm |

입력 이미지를 14×14 크기의 Patch로 분할하고, Transformer Block을 통해 특징을 추출합니다.

입력 크기가 280×280이므로 각 Transformer Block의 Patch Token은 20×20의 공간 해상도를 가집니다.

### 1.2. SegFormer-style Decoder

DINOv2에서 추출한 Patch Token을 픽셀 단위 조작 영역 예측에 활용하기 위해 SegFormer의 All-MLP Decoder 방식을 적용합니다.

| Component | Configuration |
| --- | --- |
| Input Channels | 384 |
| Projection Channels | 128 |
| Feature Fusion | Concatenation + 1×1 Convolution |
| Normalization | GroupNorm |
| Activation | GELU |
| Dropout | 0.1 |
| Output Channels | 1 |
| Upsampling | Bilinear Interpolation |
| Output Size | 1 × 280 × 280 |

각 Block에서 추출한 Patch Token을 Linear Projection을 통해 128차원으로 변환하고, 20×20 Feature Map으로 재구성합니다.

여러 Block의 특징을 사용하는 경우 채널 방향으로 결합한 후 1×1 Convolution을 통해 특징을 융합합니다.

최종적으로 20×20 Logits를 Bilinear Interpolation을 통해 280×280 크기로 확대합니다.

본 모델은 SegFormer의 계층적 MiT Encoder를 사용하는 전체 SegFormer 모델이 아니라, DINOv2 Backbone에 SegFormer 방식의 Decoder를 적용한 구조입니다.

## 2. Experiments

모든 실험은 동일한 모델 및 학습 코드를 사용하며, YAML Configuration을 통해 특징 추출 위치와 Backbone 학습 범위를 변경합니다.

| Experiment | Feature Blocks | Trainable Backbone Blocks | Config |
| --- | --- | --- | --- |
| DINOv2 Baseline | 12 | None | `dino_base.yaml` |
| Multi-layer Feature Fusion | 3, 6, 9, 12 | None | `dino_feature_fusion.yaml` |
| Partial FT Last 2 | 3, 6, 9, 12 | 11, 12 | `dino_ft_last2.yaml` |
| Partial FT Last 3 | 3, 6, 9, 12 | 10, 11, 12 | `dino_ft_last3.yaml` |
| Partial FT Last 4 | 3, 6, 9, 12 | 9, 10, 11, 12 | `dino_ft_last4.yaml` |

모든 실험에서 Decoder는 학습 대상에 포함됩니다.

### 2.1. DINOv2 Baseline

DINOv2 Backbone 전체를 Freeze하고 마지막 Transformer Block의 특징만 사용하여 Decoder를 학습합니다.

```yaml
feature_layers: [11]
unfreeze_last_n: 0
```

```text
Input Image (280 × 280)
        ↓
Frozen DINOv2 ViT-S/14
        ↓
Block 12 Feature (384 × 20 × 20)
        ↓
SegFormer-style Decoder
        ↓
Logits (1 × 20 × 20)
        ↓
Bilinear Upsampling
        ↓
Output (1 × 280 × 280)
```

사전학습된 DINOv2의 마지막 Block 특징만으로 이미지 조작 영역을 탐지할 수 있는지 확인하기 위한 기본 실험입니다.

### 2.2. Multi-layer Feature Fusion

마지막 Transformer Block의 특징만 사용하는 대신 Block 3, 6, 9, 12의 특징을 추출하여 Decoder에서 결합합니다.

```yaml
feature_layers: [2, 5, 8, 11]
unfreeze_last_n: 0
```

```text
Frozen DINOv2 ViT-S/14
        │
        ├── Block 3  → Linear Projection
        ├── Block 6  → Linear Projection
        ├── Block 9  → Linear Projection
        └── Block 12 → Linear Projection
                           ↓
                     Concatenation
                           ↓
                     Feature Fusion
                           ↓
                     Segmentation Head
                           ↓
                     Output (280 × 280)
```

서로 다른 깊이의 Transformer Block에서 추출한 특징을 결합하여 마지막 Block 특징만 사용하는 Baseline의 한계를 보완하고자 합니다.

각 Block의 특징은 동일한 20×20 공간 해상도를 가지므로, 본 실험은 서로 다른 공간 해상도의 특징을 결합하는 Multi-resolution Fusion이 아니라 서로 다른 깊이의 특징을 결합하는 Multi-layer Feature Fusion입니다.

Backbone 전체는 Freeze 상태로 유지하며 Decoder만 학습합니다.

### 2.3. Partial Fine-Tuning

Multi-layer Feature Fusion 구조를 유지하면서 DINOv2 Backbone의 마지막 일부 Transformer Block을 학습합니다.

| Experiment | `feature_layers` | `unfreeze_last_n` |
| --- | --- | ---: |
| Last 2 | [2, 5, 8, 11] | 2 |
| Last 3 | [2, 5, 8, 11] | 3 |
| Last 4 | [2, 5, 8, 11] | 4 |

사전학습된 특징 표현을 이미지 조작 영역 탐지 Task에 적응시키기 위해 마지막 2개, 3개, 4개 Block을 각각 Unfreeze합니다.

- 마지막 N개 Transformer Block과 Decoder를 함께 학습합니다.
- 나머지 Transformer Block, Patch Embedding, Position Embedding 및 최종 Normalization은 Freeze 상태로 유지합니다.
- Backbone과 Decoder에 서로 다른 Learning Rate를 적용합니다.
- 특징 추출 위치는 Block 3, 6, 9, 12로 동일하게 유지합니다.

`feature_layers`는 특징을 추출하는 Block의 위치이며, `unfreeze_last_n`은 학습할 마지막 Transformer Block의 개수를 의미합니다.

코드에서는 Zero-based Index를 사용하므로 Block 3, 6, 9, 12는 각각 `[2, 5, 8, 11]`로 지정합니다.

## 3. Dataset

CASIA v2의 전처리된 280×280 이미지, Ground Truth Mask 및 Valid Mask를 사용합니다.

데이터셋 구성 및 전처리 방법은 [Dataset & Preprocessing](../data/README.md)을 참고합니다.

### 3.1. Data Loading

전처리 과정에서 생성된 `train.csv`, `val.csv`, `test.csv`를 이용하여 데이터를 로딩합니다.

학습 전 다음 항목의 Split 간 중복 여부를 검사합니다.

- Source Group ID
- Image SHA-256 Hash
- Filename

모든 실험에서 동일한 Train/Validation/Test Split을 사용하며, 모델별로 데이터를 다시 분할하지 않습니다.

### 3.2. Normalization

RGB 이미지를 0~1 범위로 변환한 후 DINOv2 사전학습 가중치에 대응하는 ImageNet mean/std 정규화를 적용합니다.

```yaml
mean: [0.485, 0.456, 0.406]
std: [0.229, 0.224, 0.225]
```

Ground Truth Mask와 Valid Mask는 0/1 값을 그대로 사용합니다.

### 3.3. Data Augmentation

Train Split에만 다음 데이터 증강을 적용합니다.

| Augmentation | Configuration |
| --- | --- |
| Horizontal Flip | Probability = 0.5 |
| Random Rotation | 0°, 90°, 180°, 270° |
| JPEG Augmentation | Disabled |

이미지와 Ground Truth Mask, Valid Mask에 동일한 공간 변환을 적용합니다.

Validation 및 Test Split에는 데이터 증강을 적용하지 않습니다.

## 4. Training Configuration

### 4.1. Common Configuration

| Parameter | Configuration |
| --- | --- |
| Input Size | 280 × 280 |
| Batch Size | 8 |
| Maximum Epochs | 50 |
| Optimizer | AdamW |
| AdamW Betas | (0.9, 0.999) |
| Default Head Learning Rate | 3e-4 |
| Backbone Learning Rate | 1e-5 |
| Weight Decay | 1e-4 |
| Scheduler | CosineAnnealingLR |
| T_max | 50 |
| Minimum Learning Rate | 1e-6 |
| Gradient Clipping | Max Norm = 1.0 |
| Loss Function | Masked BCE + Dice Loss |
| Early Stopping Patience | 15 |
| Early Stopping Start | After Epoch 15 |
| Model Selection | Maximum Validation Macro F1 |
| Selection Threshold | 0.5 |
| Random Seed | 42 |
| Number of Workers | 0 |

Backbone Learning Rate는 Partial Fine-Tuning 실험에서만 적용됩니다.

### 4.2. Loss Function

픽셀 단위 클래스 불균형을 고려하여 BCEWithLogits Loss와 Soft Dice Loss를 동일한 가중치로 결합합니다.

```text
Total Loss = Masked BCE Loss + Masked Dice Loss
```

| Component | Weight |
| --- | ---: |
| BCE Loss | 1.0 |
| Dice Loss | 1.0 |
| BCE Positive Weight | 1.0 |

BCE Loss는 전체 유효 픽셀에 대한 평균으로 계산하고, Dice Loss는 이미지별 Soft Dice Loss의 평균으로 계산합니다.

Valid Mask를 적용하여 Resize + Padding 과정에서 추가된 패딩 영역을 손실 계산에서 제외합니다.

### 4.3. Learning Rate Search

Decoder의 Learning Rate는 다음 후보를 대상으로 탐색할 수 있습니다.

```yaml
learning_rate_candidates:
  - 0.0001
  - 0.0003
  - 0.001
```

Partial Fine-Tuning 실험에서는 Backbone Learning Rate를 `1e-5`로 고정하고 Decoder의 Learning Rate를 탐색합니다.

각 Learning Rate 후보에 대해 모델을 학습한 후 Validation Macro F1을 기준으로 최적의 Learning Rate와 Checkpoint를 선정합니다.

YAML 파일의 `learning_rate: 0.0003`은 단독 학습 시 사용하는 기본값이며, Learning Rate Search를 통해 선정된 최적값을 의미하지 않습니다.

Learning Rate Search 과정에서는 Test Split을 사용하지 않습니다.

### 4.4. Model Selection & Early Stopping

학습 중 Validation Split에서 Threshold 0.5를 적용하여 이미지별 Macro F1을 계산합니다.

Validation Macro F1이 가장 높은 모델을 `best.pt`로 저장합니다.

Early Stopping은 Epoch 15까지 비활성화하며, Epoch 16부터 Validation F1의 개선 여부를 기준으로 Patience를 계산합니다.

Validation F1이 15 Epoch 동안 개선되지 않으면 학습을 종료합니다. 동일한 F1은 성능 개선으로 간주하지 않습니다.

## 5. Threshold Sensitivity Analysis

DINOv2의 픽셀별 조작 확률을 이진 마스크로 변환하는 과정에서 Threshold에 따른 탐지 성능 변화를 분석합니다.

`threshold_sensitivity_analysis.ipynb`는 Frozen Multi-layer Feature Fusion 모델을 이용한 Threshold Sensitivity Analysis를 포함합니다.

### 5.1. Threshold Candidates

| Parameter | Configuration |
| --- | --- |
| Model | Frozen Multi-layer Feature Fusion |
| Threshold Range | 0.05–0.95 |
| Threshold Interval | 0.05 |
| Number of Candidates | 19 |
| Selection Split | Validation |
| Selection Metric | Macro F1 |
| Reference Threshold | 0.5 |

### 5.2. Threshold Selection

학습 완료 후 Best Checkpoint를 불러와 Validation Split에서 각 Threshold에 대한 F1 및 IoU를 계산합니다.

최종 Threshold 선정 기준은 다음과 같습니다.

1. Validation Macro F1이 가장 높은 Threshold를 선택합니다.
2. 동일한 F1을 보이는 경우 0.5에 가까운 Threshold를 선택합니다.
3. 0.5와의 거리도 동일한 경우 더 작은 Threshold를 선택합니다.

선정한 Threshold를 Test Split에 고정하여 적용합니다.

최종 평가에서는 Validation에서 선정한 Threshold의 결과와 고정 Threshold 0.5의 결과를 모두 저장합니다.

### 5.3. Analysis

Threshold별 Validation F1 및 IoU를 비교하고, 고정 Threshold 0.5와 최적 Threshold 적용 시의 Test 성능 차이를 분석합니다.

이를 통해 모델 구조의 변경 없이 Threshold 조정만으로 조작 영역 탐지 성능이 얼마나 개선될 수 있는지 확인합니다.

Threshold Sensitivity Analysis는 별도의 모델 구조를 사용하는 실험이 아니라 동일한 모델의 예측 확률에 대한 후처리 및 평가 실험입니다.

## 6. Evaluation

### 6.1. Evaluation Metrics

| Metric | Description |
| --- | --- |
| Pixel F1 | 예측 조작 영역과 실제 조작 영역의 일치 정도 |
| IoU | 예측 영역과 실제 영역의 합집합에 대한 교집합의 비율 |
| AUROC | 픽셀별 조작 확률의 정상/조작 영역 구분 능력 |

모든 평가지표는 Valid Mask를 적용하여 패딩 영역을 제외한 실제 이미지 영역에서 계산합니다.

각 이미지의 평가지표를 계산한 후 이미지별 평균(Macro Average)을 사용합니다.

- 예측 마스크와 Ground Truth Mask가 모두 비어 있는 경우 F1 및 IoU는 1로 처리합니다.
- Ground Truth의 유효 픽셀이 하나의 클래스만 포함하는 경우 AUROC는 정의되지 않으므로 평균에서 제외합니다.
- AUROC가 정의된 이미지 수를 별도로 기록합니다.

### 6.2. Evaluation Groups

| Category | Groups |
| --- | --- |
| Overall | All Images |
| Manipulation Type | Copy-Move, Splicing |

이미지별 평가 결과에는 조작 영역 비율(`area_ratio`)도 함께 저장합니다.

이를 활용하여 조작 영역 크기별 성능을 추가로 분석할 수 있습니다.

### 6.3. Evaluation Protocol

- 동일한 280×280 전처리 데이터를 사용합니다.
- 팀에서 확정한 동일한 Test 이미지 583장을 사용합니다.
- Best Checkpoint와 Learning Rate는 Validation Split을 기준으로 선정합니다.
- 최종 Threshold는 Validation Split에서 결정합니다.
- Test Split은 최종 성능 평가에만 사용합니다.
- 기본 Configuration에서는 JPEG 압축을 적용하지 않은 Clean 이미지를 평가합니다.

## 7. Project Structure

```text
dinov2/
├── configs/
│   ├── dino_base.yaml
│   ├── dino_feature_fusion.yaml
│   ├── dino_ft_last2.yaml
│   ├── dino_ft_last3.yaml
│   └── dino_ft_last4.yaml
├── connect.py
├── data.py
├── metrics.py
├── models.py
├── prepare_weights.py
├── reporting.py
├── requirements.txt
├── test_protocol.py
├── threshold_sensitivity_analysis.ipynb
├── train.py
├── verify_partial.py
├── weights_provenance.json
└── README.md
```

| File | Description |
| --- | --- |
| `configs/*.yaml` | 실험별 모델 및 학습 설정 |
| `connect.py` | Configuration 로딩 및 모델-데이터 연결 검증 |
| `data.py` | Dataset, DataLoader 및 데이터 증강 |
| `metrics.py` | Masked BCE, Dice Loss 및 평가지표 |
| `models.py` | DINOv2 Backbone, Decoder 및 Partial Fine-Tuning |
| `prepare_weights.py` | 사전학습 가중치 다운로드 및 변환 |
| `reporting.py` | 학습 곡선 및 평가 보고서 생성 |
| `requirements.txt` | 실행 환경에 필요한 라이브러리 |
| `test_protocol.py` | 데이터 및 평가 프로토콜 검증 |
| `threshold_sensitivity_analysis.ipynb` | Threshold별 성능 분석 |
| `train.py` | 모델 학습, LR Search 및 최종 평가 |
| `verify_partial.py` | Partial Fine-Tuning 적용 상태 검증 |
| `weights_provenance.json` | 사전학습 가중치 출처 및 무결성 검증 정보 |

사전학습 가중치, 데이터셋, Checkpoint 및 생성된 실험 결과는 저장소에 포함하지 않습니다.

## 8. Installation & Execution

### 8.1. Installation

프로젝트 루트에서 `dinov2/` 디렉터리로 이동한 후 필요한 라이브러리를 설치합니다.

```bash
cd dinov2
python -m pip install -r requirements.txt
```

GPU를 사용하는 경우 실행 환경에 맞는 CUDA 지원 PyTorch를 설치합니다.

### 8.2. Pretrained Weights

다음 명령어를 실행하여 DINOv2 사전학습 가중치를 준비합니다.

```bash
python prepare_weights.py
```

가중치는 `weights_provenance.json`에 명시된 출처에서 다운로드하며, SHA-256 Hash를 이용하여 무결성을 검증합니다.

다운로드 및 변환된 가중치는 다음 경로에 저장됩니다.

```text
.cache/dinov2_vits14_pretrain.pth
```

DINOv2 Backbone은 기본적으로 Torch Hub를 통해 로딩합니다.

로컬 DINOv2 Repository를 사용하는 경우 YAML의 `dino_repo`에 해당 경로를 지정할 수 있습니다.

### 8.3. Dataset Preparation

[data/README.md](../data/README.md)의 안내에 따라 CASIA v2 데이터셋을 준비하고 전처리를 수행합니다.

각 YAML Configuration의 `data_root`를 실제 전처리 데이터 경로로 변경합니다.

```yaml
data_root: ../data/processed/casia2_280_<RUN_ID>
```

`<RUN_ID>`는 실제 생성된 전처리 데이터 폴더명에 맞게 변경합니다.

모든 실험에서 동일한 전처리 데이터 경로를 사용합니다.

### 8.4. Model & Data Validation

학습 전 데이터 로딩 및 모델 Forward Pass를 검증할 수 있습니다.

```bash
python connect.py --config configs/dino_base.yaml --forward
```

Feature Fusion 모델의 경우 다음 명령어를 사용합니다.

```bash
python connect.py --config configs/dino_feature_fusion.yaml --forward
```

### 8.5. Baseline Training

```bash
python -u train.py train --config configs/dino_base.yaml
```

Frozen DINOv2의 마지막 Block 특징을 사용하는 Baseline 모델을 학습합니다.

### 8.6. Multi-layer Feature Fusion Training

```bash
python -u train.py train --config configs/dino_feature_fusion.yaml
```

Frozen DINOv2의 Block 3, 6, 9, 12 특징을 결합하는 모델을 학습합니다.

### 8.7. Partial Fine-Tuning

#### Last 2 Blocks

```bash
python -u train.py train --config configs/dino_ft_last2.yaml
```

#### Last 3 Blocks

```bash
python -u train.py train --config configs/dino_ft_last3.yaml
```

#### Last 4 Blocks

```bash
python -u train.py train --config configs/dino_ft_last4.yaml
```

위 명령어는 각 YAML에 지정된 기본 Learning Rate로 모델을 학습합니다.

### 8.8. Learning Rate Search

최적의 Decoder Learning Rate를 탐색하려면 `search` 명령어를 사용합니다.

```bash
python -u train.py search --config configs/dino_ft_last2.yaml
python -u train.py search --config configs/dino_ft_last3.yaml
python -u train.py search --config configs/dino_ft_last4.yaml
```

각 Learning Rate 후보에 대한 Validation F1과 최종 선정된 Checkpoint는 `lr_search.json`에 저장됩니다.

Learning Rate Search 완료 후 선정된 Checkpoint를 이용하여 최종 평가를 수행합니다.

### 8.9. Final Evaluation

```bash
python -u train.py evaluate --checkpoint "PATH_TO_BEST_PT"
```

저장된 Checkpoint를 불러온 후 Validation Threshold 선정 및 Test 평가를 수행합니다.

데이터 경로가 학습 당시와 다른 경우 `--data-root`를 사용하여 경로를 지정할 수 있습니다.

```bash
python -u train.py evaluate --checkpoint "PATH_TO_BEST_PT" --data-root "DATA_PATH" --device auto
```

### 8.10. Training & Evaluation

`all` 명령어를 사용하면 모델 학습과 최종 평가를 연속으로 수행할 수 있습니다.

```bash
python -u train.py all --config configs/dino_base.yaml
```

단, Learning Rate 및 모델 구조 탐색 단계에서는 Test Split을 사용하지 않도록 `train` 또는 `search` 명령어를 사용합니다.

### 8.11. Threshold Sensitivity Analysis

`threshold_sensitivity_analysis.ipynb`를 Google Colab에서 실행합니다.

실행 전 다음 경로를 사용자 환경에 맞게 설정합니다.

- Google Drive의 `dinov2/` 소스 코드 경로
- 전처리된 CASIA v2 데이터 경로
- 학습 결과 및 Checkpoint 저장 경로
- 평가 결과 디렉터리 경로

노트북에서는 `configs/dino_feature_fusion.yaml`을 사용하여 Frozen Multi-layer Feature Fusion 모델을 학습하고, 저장된 Checkpoint를 평가합니다.

평가 과정에서 생성된 `validation_thresholds.json`과 `summary.json`을 이용하여 Threshold별 Validation 성능 및 최종 Test 성능을 확인합니다.

## 9. Experiment Outputs

### 9.1. Training Outputs

실험별 학습 결과는 각 Configuration에 지정된 `output_dir` 아래에 저장됩니다.

```text
runs/
├── dino_base/
├── dino_feature_fusion/
├── dino_ft_last2/
├── dino_ft_last3/
└── dino_ft_last4/
```

각 실행은 Timestamp 기반의 하위 디렉터리를 생성하여 기존 실험 결과를 덮어쓰지 않습니다.

```text
runs/<experiment>/<RUN_ID>/
├── best.pt
├── last.pt
├── config.json
├── history.json
├── split_audit.json
├── environment.json
└── learning_curves.png
```

| File | Description |
| --- | --- |
| `best.pt` | Validation F1이 가장 높은 모델 |
| `last.pt` | 마지막 Epoch의 모델 및 학습 상태 |
| `config.json` | 실제 학습에 사용한 Configuration |
| `history.json` | Epoch별 Loss, Validation F1 및 Learning Rate |
| `split_audit.json` | 데이터 분할 및 중복 검사 결과 |
| `environment.json` | 실행 환경 및 라이브러리 버전 |
| `learning_curves.png` | 학습 및 검증 성능 변화 |

### 9.2. Learning Rate Search Outputs

```text
runs/<experiment>/<RUN_ID>/
├── lr_0.0001/
├── lr_0.0003/
├── lr_0.001/
└── lr_search.json
```

각 Learning Rate 후보의 학습 결과를 별도로 저장하며, `lr_search.json`에는 후보별 Validation F1과 최종 선정된 Learning Rate 및 Checkpoint가 기록됩니다.

### 9.3. Evaluation Outputs

최종 평가 결과는 Checkpoint가 위치한 디렉터리의 `evaluation_<RUN_ID>/`에 저장됩니다.

| File | Description |
| --- | --- |
| `summary.json` | 최종 평가 결과 및 사용한 설정 |
| `validation_thresholds.json` | Validation Threshold별 성능 및 최종 선정값 |
| `comparison.csv` | 선정 Threshold 기준 평가 결과 |
| `comparison_threshold_0_5.csv` | 고정 Threshold 0.5 기준 평가 결과 |
| `clean_per_image.csv` | 선정 Threshold 기준 이미지별 성능 |
| `clean_threshold_0_5_per_image.csv` | 고정 Threshold 0.5 기준 이미지별 성능 |
| `results.md` | 평가 결과 요약 보고서 |
| `clean/` | 이미지별 예측 결과 시각화 |

`summary.json`에서 다음 항목을 통해 최종 성능을 확인할 수 있습니다.

```text
results.clean.metrics
results.clean.metrics_at_0_5
```

각각 Validation에서 선정한 Threshold와 고정 Threshold 0.5를 적용한 평가 결과입니다.

## 10. Notes

- 모든 실험은 동일한 전처리 데이터 및 Train/Validation/Test Split을 사용합니다.
- Baseline과 Multi-layer Feature Fusion의 Backbone은 Freeze 상태로 유지합니다.
- Partial Fine-Tuning에서는 지정된 마지막 Transformer Block과 Decoder만 학습합니다.
- Multi-layer Feature Fusion에서 추출한 특징의 공간 해상도는 모두 20×20으로 동일합니다.
- Valid Mask를 사용하여 손실 및 평가지표 계산 시 패딩 영역을 제외합니다.
- Learning Rate, Best Checkpoint 및 Threshold 선정에는 Validation Split만 사용합니다.
- Test Split은 최종 성능 평가에만 사용합니다.
- 데이터셋, 사전학습 가중치, Checkpoint, 캐시 및 생성된 실험 결과는 Git 추적 대상에서 제외합니다.

CNN 기반 공간적 세부 특징을 추가로 결합하는 실험은 [DINOv2 CNN Spatial Skip Connection](../dino_cnn_spatial_skip/README.md)을 참고합니다.