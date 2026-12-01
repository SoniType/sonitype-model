# SoniType — 모델 파트

휘파람·박수·혀 차기·"쉬" 같은 비언어 소리를 인식해 키보드 입력으로 바꾸는 온디바이스 프로젝트의 **데이터·학습·변환** 부분이다.
보드(Raspberry Pi 5 + DEEPX M1 NPU) 실행 코드는 별도 레포에서 관리한다.

## 파이프라인

```
녹음(16 kHz mono) ─ 1초 입력 창 ─ features.py ─ [3, 64, 64] uint8 ─ ResNet-18 / MobileNetV2 ─ ONNX ─ DX-COM ─ .dxnn
                                 (log-Mel 64 + 1차·2차 변화량)       (ImageNet 전이학습, 7클래스)        (INT8, 보드 NPU)
```

- 클래스 7종: `whistle_up`, `whistle_down`, `tongue_click2`, `shh`, `clap2`, `speech`(무시), `background`(무시)
- 모델 입력 `images` `[1,3,64,64]` 0~255 (정규화는 모델 안), 출력 `logits` `[1,7]`
- 입출력·보정 데이터·보드 비교 방법: [`docs/모델전달_v4.md`](docs/모델전달_v4.md)

## 폴더

| 폴더 | 내용 |
|---|---|
| `train/` | 전처리(`features.py`, 보드와 공용), 학습 데이터 만들기(`make_windows.py`, `make_splits.py`, `augment.py`), 점검(`check_data.py`), 학습(`train_colab.ipynb`, `train_vast.py`), 평가(`eval_onnx.py` 등), 컴파일(`compile_colab.ipynb`). 자세한 설명은 [`train/README.md`](train/README.md) |
| `sound_data/` | 녹음·공개 데이터 정리 스크립트, 공개 데이터 목록(`manifest_public.csv`), 고정한 학습 데이터 v4의 구성·체크섬(`windows/FROZEN_v4.md`)과 샘플·분할 목록(csv). 녹음 원본과 `windows_v4.npz`는 올리지 않는다 |
| `docs/` | 데이터·학습·변환 작업 계획과 측정 결과(`박성진_모델작업계획.md`), 모델 전달 문서 |
| `models/` | 학습 기록(`metrics.json`, 혼동 행렬). ONNX 파일은 [Releases](../../releases)에 있다 |

## 학습 데이터 (v4, 고정)

박성진·전성환 자체 녹음(USB-C 이어폰 마이크) + ESC-50 · CNVVE · Zeroth-Korean 공개 데이터. 1.4초 샘플 19,336개, 클래스·출처·사람별 무작위 70/15/15 분할.
공개 데이터와 이어폰이 아닌 마이크 녹음에는 6 kHz 저역통과를 걸어 시연 마이크 대역에 맞췄다. 구성과 체크섬: [`sound_data/windows/FROZEN_v4.md`](sound_data/windows/FROZEN_v4.md)

## 결과 요약 (측정값)

| 모델 | v4 평가 macro-F1 | 말소리·배경 → 명령 | 새 사람 녹음, 소리가 창 가장자리일 때 정답 |
|---|---|---|---|
| ResNet-18 v4 | 0.962 | 0.58% | 0.57~0.59 |
| ResNet-18 v4 wide | 0.932 | 0.95% | 0.87~0.90 |
| MobileNetV2 v4 | 0.934 | 0.95% | 0.61~0.62 |
| MobileNetV2 v4 wide | 0.957 | 0.58% | 0.72~0.78 |

`wide`는 학습 중 명령 소리를 1초 창 안 아무 위치에 놓는 증강을 더한 모델이다. 자세한 측정은 `docs/박성진_모델작업계획.md` 4-4.

## 실행

```bash
cd train
python test_features.py          # 전처리 확인 (librosa와 비교)
python make_windows.py v4        # 학습 샘플 만들기 (녹음·공개 데이터 필요)
python make_splits.py v4
python check_data.py v4          # 데이터 점검
python train_vast.py --model both   # GPU 서버 학습 (또는 train_colab.ipynb)
python eval_onnx.py ../models/resnet18_v4.onnx   # 새 사람 녹음으로 ONNX 평가
```
