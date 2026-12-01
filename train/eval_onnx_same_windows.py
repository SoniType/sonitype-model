"""v1 ONNX(FP32)를 보드 DXNN(INT8) 평가와 같은 창에 돌려 정확도를 잰다.

FP32와 INT8을 1:1로 비교하려면 모델·입력 창·전처리가 같아야 한다.
- 모델: models/resnet18_v1/resnet18_v1.onnx (보드 컴파일에 쓴 파일)
- 창: 팀원 bench_onnx_fps.ipynb·bench_fps.ipynb와 같은 규칙
      1.5초 이하 녹음은 가운데 1초(features.fit_length), 더 긴 말소리는 겹치지 않는 1초씩
- 전처리: features.py (DXNN 평가도 features.py)
- 데이터: sound_data/recordings/<사람>/<클래스>/*.wav, background 제외 (DXNN 평가에도 없음)

사용법 (프로젝트/train 에서):  ../.venv/bin/python eval_onnx_same_windows.py [모델 이름=resnet18_v1]
출력:  models/onnx_eval/<모델>_<사람>.csv   창마다 파일, 정답, 예측, 확률
"""
import sys
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

import features as F

ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "resnet18_v1"
CLASSES = ["whistle_up", "whistle_down", "tongue_click2", "shh", "clap2", "speech", "background"]
SR = 16000


def windows_of(x):
    # 팀원 노트북과 같은 규칙: 짧은 명령 녹음은 가운데 1초, 긴 말소리는 0초부터 1초씩 겹치지 않게
    if len(x) <= SR + SR // 2:
        return [F.fit_length(x)]
    return [x[i * SR:(i + 1) * SR] for i in range(len(x) // SR)]


def load(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def evaluate(sess, who):
    rows, imgs = [], []
    for k, cls in enumerate(CLASSES[:6]):                  # background 녹음은 DXNN 평가에 없으므로 뺀다
        for path in sorted((ROOT / "sound_data/recordings" / who / cls).glob("*.wav")):
            for j, x in enumerate(windows_of(load(path))):
                imgs.append(F.features(x))                 # uint8 [3, 64, 64]
                rows.append(dict(file=path.name, win=j, true=k))
    X = np.stack(imgs).astype(np.float32)                  # 0~255 그대로. 정규화는 ONNX 안에 있음
    logits = np.concatenate([sess.run(None, {"images": X[i:i + 1]})[0] for i in range(len(X))])
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    df = pd.DataFrame(rows)
    df["pred"] = p.argmax(1)
    df["prob"] = p.max(1).round(4)
    return df


def main():
    sess = ort.InferenceSession(str(ROOT / "models" / MODEL / f"{MODEL}.onnx"), providers=["CPUExecutionProvider"])
    out = ROOT / "models" / "onnx_eval"
    out.mkdir(exist_ok=True)
    for who in ["psj", "jsh"]:
        df = evaluate(sess, who)
        df.to_csv(out / f"{MODEL}_{who}.csv", index=False)
        print(f"\n{MODEL} FP32 / {who}: 창 {len(df)}개, accuracy {(df.true == df.pred).mean():.3f}")
        for k, cls in enumerate(CLASSES[:6]):
            d = df[df.true == k]
            wrong = d[d.pred != k].pred.map(lambda c: CLASSES[c]).value_counts().to_dict()
            print(f"  {cls:<14} recall {(d.pred == k).mean():.3f}  ({(d.pred == k).sum()}/{len(d)})  오분류 {wrong}")


if __name__ == "__main__":
    main()
