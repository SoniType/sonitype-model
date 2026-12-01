"""학습용 조각마다 학습(train)·검증(val)·평가(test) 중 어디에 쓸지 무작위로 정한다.

사용법 (프로젝트/train 에서, make_windows.py 다음에):  ../.venv/bin/python make_splits.py
입력:  sound_data/windows/windows_v1.csv
출력:  sound_data/windows/splits_v1.csv  (idx, cls, source, unit, split)
       idx는 windows_v1.csv·npz의 조각 번호와 같다. split이 drop인 조각은 쓰지 않는다.

규칙 (11/20 결정): 전부 무작위로 70 / 15 / 15.
- 클래스와 출처(자체 녹음, ESC-50, CNVVE, Zeroth)마다 따로 섞어서 나눈다.
  그래야 예를 들어 쉬의 CNVVE와 자체 녹음이 세 묶음에 같은 비율로 들어간다.
- 섞는 단위(unit)는 '파일'이다. 긴 파일에서 나온 조각들은 0.5초씩 겹쳐 있어서,
  조각 단위로 나누면 같은 소리가 학습과 평가에 동시에 들어간다.
  명령 녹음은 파일 1개가 1회라 회차 단위로 섞는 것과 같다.
- 자체 말소리(1분)·보드 배경(2분)은 파일이 5개씩뿐이라 파일 단위로는 70/15/15가 안 된다.
  그래서 10초 구간을 단위로 쓰고, 구간 경계에 걸친 조각은 버린다(겹친 소리가 양쪽에 들어가지 않게).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "v4"                # 인자를 안 주면 나누는 버전. 예: make_splits.py v1
# v4는 v3와 샘플 구성이 같고 필터만 다르다. 비교가 공정하도록 v3의 분할을 그대로 물려받는다(같은 단위는 같은 쪽).
INHERIT = {"v4": "v3"}
RATIOS = (0.70, 0.15, 0.15)
BLOCK_S = 10.0                # 긴 자체 녹음을 나누는 구간 길이
SNIP_S = 1.4                  # make_windows.py의 조각 길이
W = Path(__file__).resolve().parents[1] / "sound_data" / "windows"
rng = np.random.default_rng(0)


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else VERSION
    win = pd.read_csv(W / f"windows_{version}.csv", index_col="idx")
    long_own = win.source.isin(["own_home", "own_board"]) & win.cls.isin(["speech", "background"])
    # 1회 조각(v3)은 이름은 background지만 원래 박수·혀 차기 녹음에서 나왔다. 긴 녹음처럼 10초 구간으로 묶지 않고
    # 원래 녹음과 같은 단위(path)로 묶어야 원래 녹음과 같은 쪽으로 간다
    if "kind" in win:
        long_own &= win.kind != "single"
    block = (win.start // BLOCK_S).astype(int)
    win["unit"] = np.where(long_own, win.path + "#" + block.astype(str), win.path)
    # 구간 끝을 넘어가는 조각(시작이 구간 끝 1.4초 안)은 다음 구간과 소리가 겹치므로 버린다
    straddle = long_own & ((win.start % BLOCK_S) > BLOCK_S - SNIP_S)

    # 자체 녹음은 사람마다 따로 섞는다(박성진·전성환이 세 묶음에 같은 비율로). 공개 데이터는 출처만.
    win["who"] = win.group.where(win.source.str.startswith("own"), "")
    units = win[~straddle].drop_duplicates("unit")[["unit", "cls", "source", "who"]]
    split_of = {}
    if version in INHERIT:
        prev = pd.read_csv(W / f"splits_{INHERIT[version]}.csv")
        prev = prev[prev.split != "drop"].drop_duplicates("unit").set_index("unit").split
        split_of = {u: prev[u] for u in units.unit if u in prev.index}
        print(f"{INHERIT[version]} 분할 물려받음: 단위 {len(split_of)}/{len(units)}개")
    for _, g in units[~units.unit.isin(split_of)].groupby(["cls", "source", "who"]):   # 물려받지 못한 단위만 새로 섞는다
        u = rng.permutation(g.unit.to_numpy())
        n_tr, n_va = round(RATIOS[0] * len(u)), round(RATIOS[1] * len(u))
        split_of.update({x: "train" for x in u[:n_tr]})
        split_of.update({x: "val" for x in u[n_tr:n_tr + n_va]})
        split_of.update({x: "test" for x in u[n_tr + n_va:]})
    win["split"] = win.unit.map(split_of)
    win.loc[straddle, "split"] = "drop"
    win[["cls", "source", "unit", "split"]].to_csv(W / f"splits_{version}.csv")

    cols = ["train", "val", "test"]
    used = win[win.split != "drop"]
    print(f"splits_{version}.csv: 조각 {len(win)}개 (경계라 버린 조각 {int(straddle.sum())}개)\n")
    print("조각 수 (클래스 x 분할)")
    print(pd.crosstab(used.cls, used.split)[cols].to_string())
    print("\n섞은 단위 수 (클래스 x 분할)")
    print(pd.crosstab(used.drop_duplicates('unit').cls, used.drop_duplicates('unit').split)[cols].to_string())


if __name__ == "__main__":
    main()
