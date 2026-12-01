"""학습에 안 쓴 사람 녹음으로 ONNX 모델을 평가한다 (맥 CPU, onnxruntime). 보드에 올릴 ONNX 그대로 잰다.

사용법 (프로젝트/train 에서):
  ../.venv/bin/python eval_onnx.py ../models/resnet18_v4.onnx ../models/mobilenet_v2_v4.onnx
먼저 make_eval_ext.py로 sound_data/windows/eval_ext.npz를 만든다.

두 가지를 잰다.
1. 샘플 평가: 1회씩 자른 샘플의 가운데 1초 → 명령 recall, 1회 샘플을 무시한 비율 (사람별)
2. 연속 녹음 평가: 녹음 파일 전체에 보드처럼 0.5초마다 최근 1초를 넣고 판정 규칙을 적용
   (같은 명령 연속 2회·확률 0.7 이상 → 실행, 실행 후 1.5초 무시). 맞게 실행된 횟수와 다른 명령이 실행된 횟수.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.signal import sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "sound_data"))
import features as F       # noqa: E402
import make_eval_ext as E  # noqa: E402
import make_windows as mw  # noqa: E402
import split_memo as S     # noqa: E402

CLASSES = ["whistle_up", "whistle_down", "tongue_click2", "shh", "clap2", "speech", "background"]
SR = 16000
THRESH, NEED, COOLDOWN = 0.7, 2, 1.5


def softmax(z):
    z = z - z.max(1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(1, keepdims=True)


def run(sess, X):
    """X: uint8 [N,3,64,64] -> 확률 [N,7]. ONNX 입력은 1장씩 고정([1,3,64,64])이라 하나씩 넣는다."""
    return softmax(np.concatenate([sess.run(None, {"images": X[k:k + 1].astype(np.float32)})[0] for k in range(len(X))]))


def triggers(P):
    """보드 판정 규칙. P: [창 수, 7], 0.5초 간격. 실행된 (창 번호, 클래스) 목록."""
    hits, prev, run_, skip_until = [], None, 0, -1
    for t in range(len(P)):
        if t < skip_until:
            prev, run_ = None, 0
            continue
        c = int(P[t].argmax())
        ok = c < 5 and P[t, c] >= THRESH
        run_ = run_ + 1 if ok and c == prev else (1 if ok else 0)
        prev = c if ok else None
        if run_ >= NEED:
            hits.append((t, c))
            skip_until = t + 1 + int(COOLDOWN / 0.5)
            prev, run_ = None, 0
    return hits


def main(paths):
    W = mw.OUT
    win = pd.read_csv(W / "eval_ext.csv", index_col="idx")
    audio = np.load(W / "eval_ext.npz")["audio"]
    Y = win.cls.map(CLASSES.index).to_numpy()
    X = np.stack([F.features(a[3200:3200 + SR].astype(np.float32) / 32768) for a in audio])   # 가운데 1초
    # 연속 녹음: 저역통과만 걸고 0.5초마다 1초
    streams = {}
    for (who, stem), cls in E.FILES.items():
        x = sosfiltfilt(mw.LOWPASS, S.load_16k(E.D / who / "m4a" / f"{stem}.m4a")).astype(np.float32)
        streams[(who, cls)] = np.stack([F.features(x[s:s + SR]) for s in range(0, len(x) - SR + 1, SR // 2)])
    n_events = win[win.kind == "orig"].groupby(["group", "cls"]).size()

    for path in paths:
        sess = ort.InferenceSession(str(path))
        P = run(sess, X); pred = P.argmax(1)
        print(f"\n===== {Path(path).name} =====")
        print("1. 샘플 평가 (사람별 맞힌 비율, 괄호는 개수)")
        rows = []
        for (g, cls, kind), d in win.groupby(["group", "cls", "kind"]):
            ok = (pred[d.index] >= 5) if kind == "single" else (pred[d.index] == CLASSES.index(cls))
            wrong = pd.Series([CLASSES[c] for c in pred[d.index][~ok]]).value_counts().to_dict()
            rows.append(dict(사람=g.split(":")[1], 클래스="1회 샘플(무시해야 함)" if kind == "single" else cls,
                             맞힘=f"{ok.mean():.3f} ({ok.sum()}/{len(ok)})", 틀린_예측=wrong or ""))
        print(pd.DataFrame(rows).to_string(index=False))
        print("\n2. 연속 녹음에 판정 규칙 적용 (0.5초 간격, 연속 2회·확률 0.7, 실행 후 1.5초 무시)")
        rows = []
        for (who, cls), XS in streams.items():
            hits = triggers(run(sess, XS))
            got = pd.Series([CLASSES[c] for _, c in hits]).value_counts()
            right = int(got.get(cls, 0)); n = int(n_events.get((f"ext:{who}", cls), 0))
            rows.append(dict(사람=who, 녹음=cls, 실제_회차=n, 맞게_실행=right,
                             다른_명령_실행=int(got.sum() - right), 다른_명령=got.drop(cls, errors="ignore").to_dict() or ""))
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or [HERE.parent / "models" / "resnet18_v4.onnx", HERE.parent / "models" / "mobilenet_v2_v4.onnx"])
