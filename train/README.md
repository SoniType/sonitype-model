# train — 전처리·학습·변환

| 파일 | 하는 일 |
|---|---|
| `features.py` | 공용 전처리. 16 kHz mono 1초 → uint8 `[3, 64, 64]`. numpy만 사용. 보드에도 이 파일을 그대로 복사 |
| `feature_ranges.py` | `features.py`의 0~255 변환 범위 상수를 학습 데이터에서 다시 잼 |
| `test_features.py` | librosa와 값 비교, 모양·자료형, 처리 시간 확인 |
| `make_windows.py` | 자체 녹음 + 공개 데이터에서 1.4초 조각을 잘라 `sound_data/windows/windows_v1.npz`(int16)와 `.csv`(클래스, 출처, group, 세션, 소리 위치)로 저장. 학습 때 이 안에서 1초를 꺼낸다(±0.2초 이동). 공개 데이터는 6 kHz 저역통과로 이어폰 대역에 맞춘다 |
| `make_splits.py` | 조각마다 train/val/test를 무작위 70/15/15로 정해 `sound_data/windows/splits_v1.csv`로 저장. 클래스·출처마다 따로 섞고, 섞는 단위는 파일(긴 자체 녹음은 10초 구간) |
| `train_colab.ipynb` | Colab T4 학습 노트북. 1.4초 조각에서 1초를 꺼내 증강(시간 이동, 음량, 소음 섞기, Mel 대역 가리기) → `features.py` → ResNet-18/MobileNetV2 전이학습 → 평가(혼동 행렬) → ONNX(opset 12, 입력 `images` [1,3,64,64], 출력 logits). 맨 위 마크다운에 Drive에 올릴 파일 4개가 적혀 있다 |
| `compile_colab.ipynb` | Colab에서 ONNX → `.dxnn` (dx-com 2.4.1). 보정 100장(학습 데이터 클래스별 14~15장, `calib_100.npy`), test 모드(10장, opt 0) → final 모드(100장, opt 1, use_q_pro). 보드 INT8 정확도 비교용 `board_test_v1.npz`(평가 입력 + FP32 logits)도 만든다 |
| `augment.py` | 박수·혀 차기 2회 증강: 1회만 남기기(`single`), 두 소리 간격 바꾸기(`change_gap`), 명령 밑에 말소리 깔기(`mix_under`). `python augment.py` / `python augment.py speech`로 들어 볼 예시를 만든다 |
| `check_data.py` | 학습 데이터 점검(파일 개수, 무음, 분할 누수, 같은 조각, 결정 반영, 저역통과). `python check_data.py v3` → 11/24 문제 0건 |
| `make_eval_ext.py` | 학습에 안 쓴 사람(kbj, 여성1=f1)의 휴대폰 녹음을 1회씩 잘라 평가 샘플 `sound_data/windows/eval_ext.npz/.csv`를 만든다(6 kHz 저역통과, 1회 샘플 포함). 학습 데이터 v4와 섞지 않는다 |
| `eval_onnx.py` | ONNX 모델을 맥 CPU에서 평가: 샘플별 정답 비율(사람별), 연속 녹음에 보드 판정 규칙을 적용한 실행 횟수. `python eval_onnx.py ../models/resnet18_v4.onnx ../models/mobilenet_v2_v4.onnx` (onnx·onnxruntime 필요, 12/1 .venv에 설치) |
| `make_eval_set.py` | 학습에 안 쓴 사람(기본 jsh)의 녹음으로 평가용 조각 `sound_data/windows/eval_jsh.npz/.csv`를 만든다. 조각 규칙은 `make_windows.py` 함수를 그대로 쓰고, 말소리 원본 전체도 같이 저장한다 |
| `eval_colab.ipynb` | v1 두 모델을 jsh 녹음으로 평가: 명령 recall, 말소리→명령 오분류, 연속 말소리에 보드 판정 규칙(0.5초 간격, 연속 2회·0.7, 1.5초 무시)을 적용한 오작동 횟수. 원본과 6 kHz 저역통과 두 가지 입력 |
| `eval_onnx_same_windows.py` | v1 ONNX(FP32)를 보드 DXNN(INT8) 평가와 같은 창(녹음 폴더 전체, 짧은 녹음은 가운데 1초, 긴 말소리는 겹치지 않는 1초)에 돌려 클래스별 recall·accuracy를 낸다. 모델은 `models/<이름>/<이름>.onnx`, 창별 결과는 `models/onnx_eval/`. `onnxruntime`이 필요하다(맥 venv에 설치, 11/24) |

```bash
cd 프로젝트/train
../.venv/bin/python test_features.py      # 테스트 (librosa 필요, 테스트 전용)
../.venv/bin/python feature_ranges.py     # 범위 다시 재기 (자체 녹음 후)
# 학습 데이터는 v4로 고정 (sound_data/windows/FROZEN_v4.md). 아래는 다시 만드는 방법 기록용
../.venv/bin/python make_windows.py v4    # v1: 박성진만, v2: + 전성환, v3: + 1회 샘플·공개 무음 제외, v4: 전성환·아이폰도 6 kHz 필터 (866 MB)
../.venv/bin/python make_splits.py v4     # v4는 v3 분할을 물려받음
../.venv/bin/python check_data.py v4      # 점검
```

보드(Pi 5)에서 필요한 것: `features.py` 한 파일과 numpy.

`features.py`의 상수를 바꾸면 모델을 다시 학습하고 보드 쪽 파일도 같이 바꿔야 한다.

## Colab 학습 (`train_colab.ipynb`)

1. Google Drive `MyDrive/ondevice/`에 `sound_data/windows/windows_v1.npz`, `windows_v1.csv`, `splits_v1.csv`, `train/features.py`를 올린다.
2. Colab에서 노트북을 열고 런타임을 T4 GPU로 바꾼 뒤 모두 실행한다. 모델은 1번 셀의 `MODEL`로 고른다.
3. 결과는 `MyDrive/ondevice/runs/<모델>_v1/`: `best.pt`, `last.pt`(끊기면 이어서 학습), `metrics.json`, `confusion_test.png`, `<모델>_v1.onnx`.

11/20 맥 CPU에서 작은 설정(1~2 epoch, 사전학습 가중치 없이)으로 모든 셀이 돌아가는 것, 이어서 학습, ONNX 입력 모양·opset, PyTorch↔onnxruntime 오차(3.8e-7)를 확인했다. Colab GPU에서 실제로 돌린 시간과 점수는 아직 없다.

## Colab 컴파일 (`compile_colab.ipynb`)

1. `train_colab.ipynb`를 먼저 끝까지 돌려 `runs/<모델>_v1/<모델>_v1.onnx`를 만든다.
2. `MODE = "test"`로 모두 실행해 컴파일이 되는지 확인하고, 되면 `MODE = "final"`로 다시 실행한다.
3. 결과: `runs/<모델>_v1/dxnn_<MODE>/`(`.dxnn`, 로그, 옵션이 있으면 HTML 리포트), `runs/<모델>_v1/board_test_v1.npz`(보드에서 INT8 예측과 비교할 평가 입력·정답·FP32 logits).
4. ONNX 앞에 `Div255`를 붙이지 않는다. 정규화가 모델 안에 이미 있다.

11/20 맥에서 보정 데이터 선택(클래스별 15·15·14·14·14·14·14, 앞 10장에 7클래스), 컴파일 스크립트의 dataloader 출력([1,3,64,64] float 0~255), 보드 평가 파일 생성(2,647개, 25 MB)을 확인했다. `dx_com.compile` 자체는 맥에서 못 돌려 확인하지 못했다.
