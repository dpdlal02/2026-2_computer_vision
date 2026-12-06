# DINOv2 with CNN Spatial Skip Connection

DINOv2의 공간적 세부 정보 손실을 보완하기 위해 CNN 기반 Skip Connection을 적용한 이미지 조작 영역 탐지(Image Manipulation Localization) 모델입니다.

DINOv2 ViT-S/14를 Backbone으로 사용하며, CNN에서 추출한 공간적 특징을 Decoder에 결합하는 Single-stage와 Two-stage 구조를 비교합니다.

## 1. Model Architecture

- Backbone: DINOv2 ViT-S/14
- Input Size: 280 × 280
- Feature Layers: Block 3, 6, 9, 12
- Partial Fine-tuning: Last 4 Transformer Blocks
- Output: Pixel-level Manipulation Mask

### Single-stage vs. Two-stage

| Component | Single-stage | Two-stage |
| --- | --- | --- |
| DINOv2 Feature Fusion | 128×20×20 | 128×20×20 |
| CNN Block 1 | 32×140×140 | 32×140×140 |
| CNN Block 2 | 64×70×70 | 64×70×70 |
| First Fusion | DINO + CNN Block 2 | DINO + CNN Block 2 |
| Second Fusion | - | First Fusion + CNN Block 1 |
| Output Resolution | 280×280 | 280×280 |

- **Single-stage**: DINOv2 특징을 70×70으로 확대하여 CNN Block 2의 특징과 결합합니다.
- **Two-stage**: 첫 번째 결합 결과를 140×140으로 확대하여 CNN Block 1의 특징과 추가로 결합합니다.

두 구조 모두 마지막 4개 Transformer Block과 Decoder, CNN 모듈을 학습합니다.

## 2. Dataset

- Dataset: CASIA v2
- Manipulation Types: Copy-Move, Splicing
- Image Resolution: 280 × 280
- Data Split: Train / Validation / Test

전처리된 데이터 폴더에는 다음 파일이 포함되어야 합니다.

- `train.csv`
- `val.csv`
- `test.csv`
- 전처리된 이미지
- Ground Truth Mask
- Valid Mask

데이터셋은 저장소에 포함하지 않으며, 실행 시 별도로 준비해야 합니다.

## 3. Project Structure

```text
dino_cnn_spatial_skip/
├── configs/
│   ├── dino_skip_single.yaml
│   └── dino_skip_two.yaml
├── connect.py
├── data.py
├── evaluate.py
├── metrics.py
├── models.py
├── reporting.py
├── requirements.txt
├── test_skip.py
├── train.py
├── VALIDATION.txt
└── README.md
```

| File | Description |
| --- | --- |
| `configs/` | 모델 및 학습 설정 |
| `connect.py` | YAML 설정 파일 로딩 |
| `data.py` | 데이터 로딩 및 입력 처리 |
| `evaluate.py` | CASIA v2 모델 평가 |
| `metrics.py` | 평가지표 계산 |
| `models.py` | DINOv2 및 CNN Spatial Skip Connection 모델 정의 |
| `reporting.py` | 실험 결과 저장 및 시각화 |
| `requirements.txt` | 실행에 필요한 라이브러리 |
| `test_skip.py` | 모델 구조 및 동작 검증 |
| `train.py` | 모델 학습 및 Learning Rate Search |
| `VALIDATION.txt` | 코드 동작 검증 기록 |

## 4. Training Configuration

| Parameter | Value |
| --- | --- |
| Backbone | DINOv2 ViT-S/14 |
| Input Size | 280 × 280 |
| Feature Layers (0-indexed) | [2, 5, 8, 11] |
| Unfrozen Blocks | Last 4 |
| Head / CNN Initial Learning Rate | 1e-3 |
| Backbone Initial Learning Rate | 1e-5 |
| Batch Size | 8 |
| Loss Function | BCE + Dice Loss |
| LR Scheduler | Cosine Annealing |
| Random Seed | 42 |
| Model Selection | Validation Macro Pixel F1 |

Head/CNN의 초기 Learning Rate는 Partial Fine-Tuning Last 4 Blocks 실험에서 Validation F1을 기준으로 선정한 0.001을 사용합니다. CNN Spatial Skip Connection 실험에서는 별도의 Learning Rate Search를 수행하지 않으며, Single-stage와 Two-stage에 동일한 초기 Learning Rate를 적용합니다.

Single-stage와 Two-stage는 동일한 학습 조건에서 비교하며, DINOv2 사전학습 가중치로 Backbone을 초기화하고 Decoder와 CNN 모듈은 새로 초기화합니다.

## 5. Installation

모든 명령어는 `dino_cnn_spatial_skip/` 폴더를 기준으로 실행합니다.

### Dependencies

```bash
python -m pip install -r requirements.txt
```

### Pretrained Weights

DINOv2 ViT-S/14 사전학습 가중치를 다음 경로에 저장합니다.

```text
.cache/dinov2_vits14_pretrain.pth
```

가중치 경로는 각 YAML 설정 파일의 `dino_weights`에서 변경할 수 있습니다.

사전학습 가중치는 저장소에 포함하지 않으므로 별도로 준비해야 합니다.

## 6. Training

### Single-stage

```bash
python train.py train --config configs/dino_skip_single.yaml --data-root "DATA_PATH" --device auto
```

### Two-stage

```bash
python train.py train --config configs/dino_skip_two.yaml --data-root "DATA_PATH" --device auto
```

`DATA_PATH`에는 전처리된 CASIA v2 데이터 폴더의 경로를 입력합니다.

학습 설정은 `configs/` 내부의 YAML 파일에서 변경할 수 있으며, GPU 환경에서의 실행을 권장합니다.

최종 실험에서는 별도의 Learning Rate Search 없이 Partial Fine-tuning 실험에서 선정한 0.001을 Head/CNN의 초기 Learning Rate로 사용합니다.

## 7. Evaluation

학습 과정에서 저장된 `best.pt`를 사용하여 CASIA v2 테스트 데이터셋에 대한 평가를 수행합니다.

```bash
python evaluate.py --checkpoint "CHECKPOINT_PATH" --data-root "DATA_PATH" --device auto
```

### Evaluation Metrics

- Pixel-level F1 Score
- Intersection over Union (IoU)
- Area Under the ROC Curve (AUROC)

### Evaluation Protocol

- Validation Macro Pixel F1 (threshold = 0.5)을 기준으로 최적의 체크포인트를 선정합니다.
- Validation 데이터에서 0.05~0.95 범위의 후보 중 Macro F1이 가장 높은 threshold를 선정합니다.
- Test 데이터에서는 선정된 threshold와 고정 threshold 0.5에 대한 성능을 평가합니다.
- 모든 지표는 유효 픽셀 영역을 기준으로 계산하며, 이미지별 Macro Average를 사용합니다.
- AUROC를 정의할 수 없는 단일 클래스 Ground Truth 이미지는 AUROC 평균에서 제외합니다.
- 전체 성능 및 조작 유형별 성능을 평가하며, 이미지별 조작 영역 비율을 함께 저장합니다.

Test 데이터는 모델 학습 및 threshold 선정에 사용하지 않습니다.

## 8. Experiment Outputs

학습 및 평가 결과는 실행 시 자동으로 생성되는 `runs/` 디렉터리에 저장됩니다.

- Single-stage: `runs/dino_skip_single/`
- Two-stage: `runs/dino_skip_two/`

### Training Outputs

| File | Description |
| --- | --- |
| `best.pt` | 최적 모델 체크포인트 |
| `last.pt` | 마지막 모델 체크포인트 |
| `config.json` | 실험 설정 |
| `history.json` | Epoch별 학습 기록 |
| `split_audit.json` | 데이터 분할 검증 결과 |
| `parameter_counts.json` | 모델 파라미터 수 |
| `environment.json` | 실행 환경 정보 |
| `learning_curves.png/pdf` | 학습 곡선 |

### Evaluation Outputs

| File | Description |
| --- | --- |
| `summary.json` | 평가 결과 요약 |
| `validation_thresholds.json` | Threshold 선정 결과 |
| `comparison.csv` | 평가 지표 비교 |
| `clean_per_image.csv` | 이미지별 평가 결과 |
| `results.md` | 실험 결과 요약 |

학습 및 평가 결과(`runs/`), 모델 체크포인트 및 캐시 파일은 저장소에 포함하지 않습니다.

## 9. Unit Test

```bash
python -m unittest test_skip -v
```

모의 Backbone을 사용하여 다음 항목을 검증합니다.

- 모델 출력 및 특징맵 크기
- Partial Fine-tuning의 Gradient 전달 범위
- 체크포인트 저장 및 복원
- 학습 및 평가 파이프라인 동작

해당 테스트는 코드의 기능적 검증을 목적으로 하며, 실제 데이터셋에서의 모델 성능을 검증하지는 않습니다. 테스트 실행 환경에 따라 사전학습 가중치 파일이 필요할 수 있습니다.