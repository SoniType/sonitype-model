"""학습에 쓰지 않은 사람(jsh)의 녹음으로 v1 모델을 평가할 데이터를 만든다.

사용법 (프로젝트/train 에서):  ../.venv/bin/python make_eval_set.py [사람=jsh]
출력:  sound_data/windows/eval_<사람>.npz
         audio   int16 [N, 22400]   1.4초 조각 (make_windows.py와 같은 규칙: 명령은 소리를 가운데에,
                                    말소리는 0.5초 간격 중 말이 있는 조각)
         speech  int16 [F, 길이]     말소리 파일 원본 전체. 0.5초마다 1초씩 넣어
                                    '연속 2회·확률 0.7' 판정 규칙의 오작동을 세는 데 쓴다.
       sound_data/windows/eval_<사람>.csv  (조각마다 cls, path, on, off)

조각 규칙은 make_windows.py의 함수를 그대로 불러 써서 학습 데이터와 똑같이 만든다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_windows as mw   # noqa: E402  (같은 폴더의 조각 규칙을 그대로 쓴다)

WHO = sys.argv[1] if len(sys.argv) > 1 else "jsh"


def main():
    full = []
    for path in sorted(mw.SOUND.glob(f"recordings/{WHO}/*/*.wav")):
        cls = path.parent.name
        if cls not in mw.CLASSES:
            continue
        x = mw.load(path)
        session = f"{WHO}_" + "_".join(path.stem[len(cls) + 1:].split("_")[1:3])
        if cls in mw.COMMANDS:
            mw.add_short(x, cls, path, "own_" + session.split("_")[1], f"own:{WHO}", session)
        else:
            mw.add_long(x, cls, path, "own_" + session.split("_")[1], f"own:{WHO}", session)
            if cls == "speech":
                full.append(np.round(np.clip(x, -1, 1) * 32767).astype(np.int16))

    df = pd.DataFrame(mw.rows)
    df.index.name = "idx"
    out = mw.OUT / f"eval_{WHO}"
    df.to_csv(f"{out}.csv")
    lens = {len(f) for f in full}
    assert len(lens) <= 1, "말소리 파일 길이가 달라 한 배열로 못 묶음"
    np.savez(f"{out}.npz", audio=np.stack(mw.audio),
             speech=np.stack(full) if full else np.zeros((0, 0), np.int16))
    print(f"{out}.npz: 조각 {len(df)}개, 말소리 원본 {len(full)}개 ({sum(map(len, full)) / mw.SR / 60:.0f}분)")
    print(df.cls.value_counts().reindex(mw.CLASSES).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
