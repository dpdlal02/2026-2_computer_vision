# DINOv2 + SegFormer 방식 디코더: 팀 공유 코드

U-Net과 비교할 공통 조건을 반영한 280×280 baseline 및 partial fine-tuning 코드이다. 마지막 Transformer 블록 0·2·3·4개를 학습할 수 있다. 기존 980 세부 특징 경로 실험과 구분해서 사용하면 된다. 현재 설정으로 새 성능 실험은 실행하지 않았으며, 기능 검증만 수행한 상태이다.

## 1. 설치부터 실행까지

압축을 풀고 `dino_team_matched` 폴더를 터미널 작업 위치로 잡으면 된다.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell에서는 .venv\Scripts\Activate.ps1 사용
python -m pip install -r requirements.txt
python prepare_weights.py
```

각 설정 파일의 `data_root`를 팀에서 공유한 280 전처리 결과 폴더로 변경하면 된다. 원본 CASIA 폴더가 아니라 train.csv, val.csv, test.csv와 출력 PNG가 들어 있는 폴더를 지정한다.

```bash
# 데이터 연결 확인. default.yaml은 없으므로 --config를 반드시 지정한다.
python connect.py --config configs/last_4.yaml
# 모델 한 배치 forward까지 확인
python connect.py --config configs/last_4.yaml --forward
# validation만 사용해 learning rate 3종 탐색
python -u train.py search --config configs/last_4.yaml
# 설정 파일의 단일 learning rate로 학습
python -u train.py train --config configs/last_4.yaml
# 모든 블록 수와 LR 선택을 마친 후에만 최종 test 평가
python -u train.py evaluate --checkpoint "실제_선택된_폴더/best.pt"
```

`search`는 설정 하나에서 head LR 1e-4·3e-4·1e-3을 각각 학습한다. 최대 3×50 epoch이므로 장시간 실행될 수 있다. last_2, last_3도 같은 방식으로 실행하면 된다. `train`은 LR 탐색 없이 YAML의 `learning_rate` 한 개만 사용한다. `all`은 학습 직후 test까지 평가하므로 탐색 단계에서는 사용하지 않으면 된다.

## 2. 파일 구성과 연결 흐름

| 파일 | 역할 | 주로 수정하는 경우 |
|---|---|---|
| `models.py` | 모델 정의, 블록 고정/해제, optimizer 파라미터 그룹 | 모델 구조나 학습 범위를 바꿀 때 |
| `train.py` | 학습, checkpoint 선택, 조기 종료, LR 탐색, 최종 평가 | 학습·평가 절차를 바꿀 때 |
| `data.py` | CSV/PNG 로딩, 정규화, 동기화된 증강 | 전처리 데이터 형식이나 증강을 바꿀 때 |
| `metrics.py` | valid-only BCE/Dice 및 이미지별 평가·집계 | 팀 공통 loss/평가 함수를 통합할 때 |
| `connect.py` | YAML 로딩과 데이터·모델 연결 확인 | 실행 전 shape를 확인할 때 |
| `reporting.py` | 학습 곡선, 평가 그래프, Markdown 결과표 | 결과 표시 형식을 바꿀 때 |
| `prepare_weights.py` | 사전학습 가중치 다운로드·검증·변환 | 처음 설치하거나 가중치 캐시가 없을 때 |
| `weights_provenance.json` | 가중치 URL, SHA-256, 변환 설명 | 가중치 출처를 확인할 때 |
| `requirements.txt` | 필요한 Python 패키지 목록 | 환경을 설치할 때 |
| `configs/last_0.yaml` | backbone 전체 고정 기준 실험 | baseline을 실행할 때 |
| `configs/last_2.yaml` | 마지막 2개 블록 해제 | 2-block 실험 |
| `configs/last_3.yaml` | 마지막 3개 블록 해제 | 3-block 실험 |
| `configs/last_4.yaml` | 마지막 4개 블록 해제 | 4-block 실험 |
| `verify_partial.py` | 실제 DINOv2 구조의 backward·고정 상태 검사 | partial 동작을 확인할 때 |
| `test_protocol.py` | 공통 실험 조건 회귀 검사 | 코드 수정 후 조건이 유지되는지 확인할 때 |
| `TEAM_GUIDE.txt` | 공통 조건과 실행 방법 요약 | 빠르게 실행 절차를 확인할 때 |
| `README.md` | 전체 파일·설정·출력 설명 | 전체 구조를 파악할 때 |

연결 흐름은 다음과 같다.

```text
configs/*.yaml
    → connect.load_config
    → train.py
        ├─ data.CasiaDataset → RGB / GT / valid
        ├─ models.build_model → 픽셀별 logits
        ├─ models.optimizer_groups → head / backbone LR 분리
        ├─ metrics.loss_parts → loss → backward → AdamW
        ├─ metrics.aggregate → val F1 → best.pt / early stopping
        └─ reporting → 그래프 / 결과표
```

## 3. models.py — 모델과 partial fine-tuning

`SegFormerHead`는 4개 특징에 각각 Linear projection을 적용하고, 공간 맵으로 재배열한 뒤 concatenate·1×1 convolution으로 융합한다. GroupNorm, GELU, Dropout을 거쳐 1채널 점수를 만들고 bilinear 보간으로 입력 크기까지 확대한다. 원본 SegFormer의 MiT encoder는 사용하지 않는다.

`DinoSegmenter`는 사전학습 DINOv2 ViT-S/14와 위 head를 연결한다. 280 입력에서 14×14 패치 400개를 만들고, 블록 3·6·9·12의 384차원 특징을 추출한다. 각 특징 격자는 20×20이다. 최종 출력은 `[B,1,280,280]` logits이다. BCEWithLogits에 넣기 전에는 sigmoid를 적용하지 않으면 된다.

`DetailDinoSegmenter`는 이전 실험에서 사용한 RGB 세부 CNN 경로를 추가한 구조이다. 클래스는 포함하지만, 이번 모든 YAML은 `architecture: baseline`이므로 사용하지 않는다. 공정한 블록 수 비교 중에는 이 설정을 바꾸지 않으면 된다.

`build_model`이 모델을 생성하고 `unfreeze_last_n`에 따라 학습 범위를 지정한다.

| unfreeze_last_n | 학습하는 백본 블록 (1부터 셈) |
|---|---|
| 0 | 없음, head만 학습 |
| 2 | 11·12번째 |
| 3 | 10·11·12번째 |
| 4 | 9·10·11·12번째 |

앞쪽 블록·patch embedding·위치 임베딩·최종 LayerNorm은 고정한다. 학습 모드에서도 고정된 백본은 eval, 해제된 블록만 train 모드로 유지한다. 0개일 때는 특징 추출에 no_grad를 사용하고, partial 모드에서는 이를 해제해 선택한 블록까지 gradient가 흐르게 한다.

`feature_layers: [2,5,8,11]`은 0부터 세는 **특징 추출 위치**이다. 학습할 블록 수를 의미하는 `unfreeze_last_n`과 구별하면 된다. `optimizer_groups`는 head LR과 backbone LR을 분리하며 같은 파라미터가 두 그룹에 들어가지 않도록 구성한다.

## 4. train.py — 학습과 평가 실행

`fit`은 seed 설정, split 감사, 모델·AdamW·cosine scheduler 생성 후 train/validation을 반복한다. 매 epoch의 validation macro F1을 threshold 0.5에서 계산해 best checkpoint를 선택한다. Scheduler는 epoch 종료 시 한 번 갱신한다.

조기 종료는 epoch 1~15에는 미개선 횟수를 누적하지 않고, epoch 16부터 누적한다. 이후 새 최고 점수가 나오면 카운트를 0으로 초기화한다. 동점은 개선으로 세지 않는다. patience 15이므로 점수가 계속 동일하면 가장 이른 종료 시점은 epoch 30이다. 초기 epoch도 best checkpoint 후보에는 포함한다.

`lr_search`는 설정한 LR 3종을 각각 새 모델로 학습하고, 각 실험의 best validation F1 @0.5를 비교한다. 선택 결과와 checkpoint 경로는 `lr_search.json`에 남는다. Test 지표는 탐색에 사용하지 않는다.

`final_evaluation`은 선택된 checkpoint를 불러와 validation에서 threshold 0.05~0.95를 0.05 간격으로 비교한다. 최대 F1 동점이면 0.5에 가까운 값, 이후 낮은 값을 선택한다. 선택 threshold를 test에 고정하고, 고정 0.5 결과도 같은 forward의 확률 맵에서 함께 계산한다. 기본 설정은 clean test만 평가한다. 팀 규칙에 맞게 입력 280과 test 583장을 검사한다.

`audit_splits`는 CSV의 group_id, 원본 RGB hash, 파일명 교집합을 확인하고 CSV checksum을 기록한다. 원본 이미지를 다시 해싱하는 함수는 아니다. Train/search 중 test.csv를 읽는 목적은 split 무결성 확인이며 test 이미지 추론은 하지 않는다.

CLI는 train/search/evaluate/all을 제공한다. Checkpoint에 optimizer·scheduler 상태는 저장하지만 **현재 CLI에 중단 재개 옵션은 없다**. 중단 재개를 구현하려면 epoch·optimizer·scheduler·RNG 처리를 별도로 연결해야 한다. 이전 980 파이프라인의 재개 기능과 혼동하지 않으면 된다.

## 5. data.py — 데이터 로딩과 증강

`read_rows`는 UTF-8 BOM에 대응해 split별 CSV를 읽는다. `CasiaDataset`은 CSV의 `processed_image`, `processed_mask`, `processed_valid`를 data_root 기준으로 불러온다. 과거 Windows 원본 경로 열은 사용하지 않는다.

반환값은 `images, gt, valid, manipulation_types, filenames`이다. RGB는 float32 `[3,280,280]`, GT/valid는 float32 `[1,280,280]`이다. GT/valid가 단일 채널 0/1인지, 해상도가 맞는지, padding에 양성 GT가 없는지 검사한다. GT/valid를 255로 나누지 않으면 된다.

RGB만 255로 나누고 ImageNet mean/std로 한 번 정규화한다. 추가 resize/crop은 하지 않는다. `train_geometry`는 4방향 회전 중 하나를 균등하게 선택하고 좌우 반전을 확률 0.5로 적용한다. RGB·GT·valid에 같은 변환을 적용한다. 회전은 rot90이라 보간 없이 수행된다.

`jpeg`와 JPEG 증강 기능도 들어 있지만 공통 설정에서는 확률 0으로 비활성화했다. Validation/test는 증강하지 않는다. 공통 batch size는 8이며 마지막 묶음은 남은 이미지 수만큼 처리한다. 메모리 부족 시 임의로 batch만 줄이면 공통 effective batch 조건이 달라지므로 팀과 합의하면 된다. 이 코드에는 gradient accumulation이 없다.

## 6. metrics.py — 공통 loss와 평가

`loss_parts`는 valid 픽셀 BCE 합을 valid 픽셀 수로 나누고, 이미지별 soft Dice loss를 평균한 뒤 1:1로 더한다. Soft Dice에서는 예측과 GT 모두 valid로 마스킹하며 안정화 상수는 1e-6이다. 반환되는 BCE 합·valid 수·Dice 합은 epoch 전체 loss를 올바르게 집계하기 위한 보조값이다.

`hard_scores`는 임계값을 적용한 마스크의 Pixel F1과 IoU를 이미지별로 계산한다. valid 밖은 제외하며, 예측과 GT가 모두 비면 1점으로 처리한다.

`pixel_auc`는 임계값 이전 연속 확률의 순위로 AUROC를 계산한다. 동점은 평균 순위를 사용하며 GT가 한 클래스뿐이면 None을 반환한다.

`aggregate`는 전체 이미지별 평균과 Copy-Move/Splicing별 평균을 만든다. 단일 이미지의 유효 픽셀 수가 달라도 이미지별 가중치는 동일하다. AUROC가 정의되지 않는 샘플은 평균에서 제외하고 정의된 개수도 기록한다.

**U-Net 원본 함수는 전달받지 못했으므로 두 모델이 정확히 같은 소스를 쓰는지는 확인하지 못했다.** 팀에서 이 파일을 공통 함수로 채택하거나 U-Net 함수와 수식·epsilon·집계·빈 마스크 규칙을 대조하면 된다.

## 7. connect.py — 실행 전 연결 확인

`load_config`는 YAML을 읽고 입력 크기·batch·정규화 값 등을 기본 검사한다. `make_loaders`는 train/val/test loader를 만들며 train만 shuffle한다. `--forward` 없이 실행하면 각 split 한 batch의 shape를 출력한다. `--forward`를 붙이면 validation 한 batch를 모델에 넣어 GT와 출력 shape가 맞는지 확인한다. 학습이나 성능 평가는 하지 않는다.

기본 경로가 configs/default.yaml로 남아 있으나 공유본에는 해당 파일이 없으므로 `--config configs/last_N.yaml`을 지정하면 된다. Forward 확인은 CUDA가 없으면 CPU를 사용한다. 실제 train.py의 auto 장치 선택은 CUDA→MPS→CPU 순서이다.

## 8. reporting.py — 그래프와 결과표

`plot_history`는 epoch별 train/validation loss와 validation F1 곡선을 PNG/PDF로 저장한다. `render_report`는 최종 summary.json을 읽어 조건·유형별 F1/IoU/AUROC 그래프와 results.md를 생성한다. 파일명이 jpeg_comparison이지만 기본 clean-only 설정에서도 생성된다.

보고서와 그래프의 기본 점수는 선택 threshold 결과이다. **고정 0.5 점수는 summary.json의 metrics_at_0_5 또는 별도 CSV에서 확인**하면 된다. 재생성은 `python reporting.py 실제평가폴더/summary.json`으로 실행하면 된다. 그래프만 재생성하며 학습·모델 추론은 수행하지 않는다.

## 9. prepare_weights.py와 weights_provenance.json

원래 가중치 서버의 인증서 만료 문제를 피하기 위해 timm의 DINOv2 ViT-S/14 배포 가중치를 사용한다. TLS 검증을 유지하고 certifi 인증서로 다운로드하며, provenance JSON에 기록된 SHA-256을 검사한다.

일반 입력에 쓰이지 않는 mask_token을 0으로 추가하고 `.cache/dinov2_vits14_pretrain.pth`로 저장한다. 모델은 strict loading으로 구조 일치를 확인한다. 다른 가중치를 사용하려면 URL과 hash만 무작정 바꾸지 말고 구조·키·정규화 설정도 검증하면 된다. SHA가 달라지면 임의로 검증을 끄지 않고 출처를 확인하면 된다.

가중치와 별개로 DINOv2 Python 모델 코드는 Torch Hub가 받는다. 인터넷 없는 환경에서는 공식 저장소를 준비해 `dino_repo`에 로컬 경로를 지정하고 가중치도 준비하면 된다.

## 10. requirements.txt

PyTorch, NumPy, Pillow, PyYAML, certifi, matplotlib 의존성을 기록한 파일이다. `python -m pip install -r requirements.txt`로 설치하면 된다. 패키지 버전은 최소 버전 조건이며 완전한 버전 잠금 파일은 아니다. CUDA 사용자는 자신의 환경에 맞는 PyTorch 빌드를 준비하면 된다.

## 11. 검증 파일

`verify_partial.py`는 실제 공식 DINOv2 구조를 무작위 가중치로 만들고 작은 입력에서 backward를 수행한다. 0/2/3/4 모드별 학습 파라미터, gradient 유무, train/eval 모드, optimizer 그룹 중복을 확인한다. 사전학습 성능이나 실제 데이터 정확도를 검증하는 실험은 아니다.

```bash
python verify_partial.py --repo /path/to/facebookresearch/dinov2
python -m unittest test_protocol -v
```

`test_protocol.py`는 설정값, 회전·반전 동기화, scheduler 상태와 지연된 조기 종료, 선택 threshold와 고정 0.5 결과의 동시 저장을 검사한다. 가짜 작은 모델과 정해진 평가값을 사용하므로 출력 점수는 모델 성능 결과로 사용하지 않으면 된다. 해당 검증 4개는 통과했다.

## 12. 설정값 설명

| 설정 | 의미 / 기본값 |
|---|---|
| data_root | 공유된 전처리 결과 루트. 각 컴퓨터에서 변경 |
| image_size / batch_size | 280 / 8, 공통 조건 |
| num_workers | 0. Windows/Jupyter에서는 0부터 사용 |
| architecture | baseline. detail로 바꾸면 다른 구조 실험이 됨 |
| unfreeze_last_n | 0/2/3/4, 마지막 학습 블록 수 |
| feature_layers | [2,5,8,11], 0-based 특징 추출 위치 |
| head_channels / dropout | 128 / 0.1 |
| dino_repo / dino_weights | 공식 Python 저장소 / 사전학습 가중치 위치 |
| learning_rate | head LR. 3e-4는 기본값이지 탐색으로 선택됐다는 뜻이 아님 |
| learning_rate_candidates | [1e-4,3e-4,1e-3], search가 비교하는 후보 |
| backbone_learning_rate | partial에서 해제한 블록 LR, 1e-5 |
| weight_decay / grad_clip | 1e-4 / 1.0 |
| bce_weight / dice_weight / pos_weight | 모두 1.0, 공통 loss 설정 |
| epochs / cosine_t_max / eta_min | 50 / 50 / 1e-6 |
| patience / early_stopping_start_epoch | 15 / 15 (누적은 epoch 16부터) |
| selection_threshold | checkpoint 선택 시 고정 0.5 |
| threshold_candidates | 최종 val 탐색 0.05~0.95, 간격 0.05 |
| augment | train의 회전·좌우 반전 사용, true |
| train_jpeg_probability | 0.0, 공통 실험에서 JPEG 증강 끔 |
| train_jpeg_min/max | 선택적 JPEG 증강 범위. 확률 0이면 사용되지 않음 |
| mean / std | ImageNet 정규화, 현재 pretrained에서는 유지 |
| types | Copy-Move, Splicing. 한 유형만 선택하면 비교 데이터가 달라짐 |
| seed / device | 42 / auto. 장치 간 비트 단위 동일 재현은 보장하지 않음 |
| output_dir | 실행 결과 루트. 하위에 새 시각 폴더 생성 |
| jpeg_qualities | [null]=clean만 평가. 변경하면 추가 압축 실험이 됨 |
| visualization_count / log_every | 평가 이미지 12장 저장 / train 50 step마다 로그 |

경로 규칙: data_root·output_dir·CLI 인자는 현재 터미널 작업 위치 기준이다. 상대 dino_weights는 models.py가 있는 프로젝트 폴더 기준이다. 프로젝트 폴더에서 명령을 실행하면 혼동을 줄일 수 있다.

## 13. 결과 파일 읽는 방법

| 파일 | 내용 |
|---|---|
| config.json | 해당 실행의 실제 설정 |
| split_audit.json | split별 이미지 수·CSV checksum·분할 검사 결과 |
| environment.json | Python·PyTorch·NumPy·플랫폼·장치 정보 |
| history.json | epoch별 loss, val F1, 유형별 지표, 사용 LR, 시간 |
| learning_curves.png/pdf | 학습 곡선 |
| best.pt | val F1 @0.5 최고 모델·optimizer·scheduler·epoch |
| last.pt | 마지막 epoch 상태. 최적 모델과 다를 수 있음 |
| lr_search.json | LR별 최고 val F1과 선택 checkpoint (search 출력) |
| evaluation_*/validation_thresholds.json | val threshold 후보 점수와 선택값 |
| evaluation_*/summary.json | 선택 threshold 결과 및 metrics_at_0_5 |
| evaluation_*/comparison.csv | 선택 threshold의 조건·유형별 test 점수 |
| evaluation_*/comparison_threshold_0_5.csv | 고정 .5의 조건·유형별 test 점수 |
| evaluation_*/clean_per_image.csv | 선택 threshold의 이미지별 점수 |
| evaluation_*/clean_threshold_0_5_per_image.csv | 고정 .5의 이미지별 점수 |
| evaluation_*/clean/*.png | RGB / GT / probability / prediction overlay |
| evaluation_*/results.md | 선택 threshold 기준 결과표와 주의사항 |

학습 중 저장하는 validation AUROC는 계산을 생략해 None으로 나타난다. 최종 평가에서 AUROC를 계산한다. 모델 선택 기준은 F1이므로 이 생략은 선택 절차에 영향을 주지 않는다.

## 14. 역할 분담과 비교 시 주의

한 명이 last_4와 코드 관리·결과 취합을 맡고, 다른 한 명이 last_2/last_3을 실행하면 된다. last_0도 동일 공통 조건으로 확보하면 frozen 기준과 비교할 수 있다. 블록 수와 LR를 고르는 동안 test를 보지 않고, 모든 설정을 확정한 뒤 최종 평가하면 된다.

U-Net의 LR 3e-4, 최대 epoch/T_max 150, 조기 종료 시작 60, BatchNorm과 RGB/255 정규화는 표에서 허용된 모델별 차이이다. 이를 DINO 설정에 그대로 복사하지 않으면 된다.

이전에 얻은 280/980 결과는 이번 증강·scheduler·학습 예산과 다르므로 새 프로토콜 결과처럼 보고하지 않으면 된다. 공통 함수 소스 일치 확인, 한 seed의 한계, test 583장의 유형 불균형(Copy-Move 481 / Splicing 102)을 결과 해석에 반영하면 된다.
