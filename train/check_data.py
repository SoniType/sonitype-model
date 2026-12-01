"""학습 데이터(windows_<버전> + splits_<버전>) 점검. 문제가 있으면 '!!'로 표시한다.

사용법 (프로젝트/train 에서):  ../.venv/bin/python check_data.py [버전=v3]
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import augment as A

V = sys.argv[1] if len(sys.argv) > 1 else "v4"
SOUND = Path(__file__).resolve().parents[1] / "sound_data"
W = SOUND / "windows"
CLASSES = ["whistle_up", "whistle_down", "tongue_click2", "shh", "clap2", "speech", "background"]
SR, SNIP = 16000, 22400
bad = 0


def check(ok, msg):
    global bad
    print(("   ok  " if ok else "!! 문제 ") + msg)
    bad += 0 if ok else 1


win = pd.read_csv(W / f"windows_{V}.csv", index_col="idx")
spl = pd.read_csv(W / f"splits_{V}.csv", index_col="idx")
audio = np.load(W / f"windows_{V}.npz")["audio"]
win["split"] = spl.split
kind = win.kind if "kind" in win else pd.Series("orig", index=win.index)
own = win.source.str.startswith("own")
print(f"[{V}] 조각 {len(win)}개, 오디오 {audio.shape} {audio.dtype}\n")

print("1. 파일끼리 맞는지")
check(len(win) == len(spl) == len(audio), f"csv·splits·npz 개수가 같다 ({len(win)}, {len(spl)}, {len(audio)})")
check((win.index == np.arange(len(win))).all() and (spl.index == win.index).all(), "idx가 0부터 순서대로이고 두 csv가 같다")
check((spl.cls == win.cls).all(), "splits의 클래스가 windows와 같다")
check(audio.shape[1] == SNIP and audio.dtype == np.int16, "조각 길이 1.4초(22,400), int16")

print("\n2. 값")
check(win.cls.isin(CLASSES).all(), "클래스 이름이 7종 안에 있다")
check(((win.on >= 0) & (win.off <= 1.4) & (win.on < win.off)).all(), "소리 위치 0 ≤ on < off ≤ 1.4")
peak = np.abs(audio).max(1) / 32768
check((peak > 0).all(), f"완전한 무음 조각이 없다 (최소 최대값 {peak.min():.5f})")
cmd = win.cls.isin(CLASSES[:5])
check((peak[cmd] >= 0.003).all(), f"명령 조각은 소리가 있다 (명령 최소 최대값 {peak[cmd].min():.4f})")
clipped = (np.abs(audio) >= 32767).sum(1)
print(f"   참고  소리 깨진 샘플이 있는 조각 {int((clipped > 0).sum())}개 (클래스별 {win.cls[clipped > 0].value_counts().to_dict()})")

print("\n3. 분할")
check(spl.split.isin(["train", "val", "test", "drop"]).all(), "split 값이 train/val/test/drop 중 하나")
drop = spl.split == "drop"
check((own & win.cls.isin(["speech", "background"]) & (kind == "orig"))[drop].all(),
      f"drop은 긴 자체 녹음의 구간 경계 조각뿐 ({int(drop.sum())}개)")
u = win[~drop]
multi = u[kind[~drop] == "orig"].groupby("path").split.nunique()
long_paths = set(win.path[own & win.cls.isin(["speech", "background"])])
check(all(p in long_paths for p in multi.index[multi > 1]),
      "여러 split에 걸친 파일은 긴 자체 녹음(10초 구간으로 나눔)뿐")
# 긴 자체 녹음: 다른 split 조각끼리 소리가 겹치지 않는지 (시작 시각 차이 1.4초 이상)
overlap = 0
for p, g in u[u.path.isin(long_paths)].groupby("path"):
    st, sp = g.start.to_numpy(), g.split.to_numpy()
    order = np.argsort(st); st, sp = st[order], sp[order]
    overlap += int(((np.diff(st) < 1.4) & (sp[1:] != sp[:-1])).sum())
check(overlap == 0, f"긴 녹음에서 다른 split 조각끼리 소리가 겹치지 않는다 (겹침 {overlap}건)")
if (kind == "single").any():
    src = win[(kind == "orig") & win.cls.isin(["clap2", "tongue_click2"])].set_index("path").split
    s1 = win[kind == "single"]
    check((s1.split.to_numpy() == src.reindex(s1.path).to_numpy()).all(), f"1회 조각 {len(s1)}개가 원래 녹음과 같은 split")
# 같은 소리(완전히 같은 조각)가 두 split에 있는지
h = pd.Series([hashlib.md5(a.tobytes()).hexdigest() for a in audio], index=win.index)
dup = pd.DataFrame({"h": h, "split": win.split})[~drop].groupby("h").split.nunique()
check((dup <= 1).all(), f"완전히 같은 조각이 서로 다른 split에 없다 (같은 조각 묶음 {int((h.duplicated()).sum())}개)")
esc = win[win.source == "esc50"][~drop]
g = esc.groupby("group").split.nunique()
print(f"   참고  ESC-50 같은 원본 녹음(다른 5초 구간)이 두 split에 걸친 경우 {int((g > 1).sum())}/{len(g)}개 "
      "(무작위 70/15/15 결정에 따른 것, 같은 소리 조각은 아님)")
ratio = pd.crosstab(win.cls[~drop], win.split[~drop])[["train", "val", "test"]]
print("   비율 (train/val/test):")
for c in CLASSES:
    r = ratio.loc[c] / ratio.loc[c].sum()
    print(f"      {c:14s} {ratio.loc[c].tolist()}  {r.round(3).tolist()}")

print("\n4. 들어간 데이터가 결정과 맞는지")
check(not ((win.group == "own:jsh") & win.cls.isin(["whistle_up", "whistle_down"])).any(), "전성환 휘파람이 없다")
expect = {("own:psj", c): 100 for c in CLASSES[:5]}
expect.update({("own:jsh", "tongue_click2"): 41, ("own:jsh", "shh"): 53, ("own:jsh", "clap2"): 60})
got = win[own & (kind == "orig") & cmd].groupby(["group", "cls"]).size()
for k, n in expect.items():
    check(got.get(k, 0) == n, f"{k[0]} {k[1]} 명령 조각 {got.get(k, 0)}개 (녹음 {n}개)")
n_rec = {c: len(list(SOUND.glob(f"recordings/*/{c}/*.wav"))) for c in CLASSES}
print(f"   참고  recordings 파일 수 {n_rec}")
check(not win.cls.str.startswith("_").any() and not win.source.eq("fsd50k").any(), "지운 데이터(공개 박수, FSD50K)가 없다")

print("\n5. 소리 모양 표본 확인")
rng = np.random.default_rng(0)
def n_sounds(i):
    t = A.find_two(audio[i].astype(np.float32) / 32768)
    return 1 if t is None else 2
for c in ["clap2", "tongue_click2"]:
    ids = win.index[(win.cls == c) & own]
    two = np.mean([n_sounds(i) == 2 for i in ids])
    check(two >= 0.9, f"{c} 조각 중 소리 2개로 잡히는 비율 {two:.3f}")
if (kind == "single").any():
    ids = win.index[kind == "single"]
    one = np.mean([n_sounds(i) == 1 for i in ids])
    check(one >= 0.9, f"1회 조각 중 소리 1개로 잡히는 비율 {one:.3f}")
# 공개 데이터에 6 kHz 저역통과가 걸렸는지
def hi_ratio(ids):
    r = []
    for i in rng.choice(ids, min(100, len(ids)), replace=False):
        x = audio[i].astype(np.float32); P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        r.append(10 * np.log10((P[(f >= 6500) & (f < 8000)].mean() + 1e-12) / (P[(f >= 4000) & (f < 5000)].mean() + 1e-12)))
    return np.median(r)
for s in ["esc50", "cnvve", "zeroth"]:
    v = hi_ratio(win.index[win.source == s])
    check(v < -20, f"{s}: 6.5~8 kHz가 4~5 kHz보다 {v:.1f} dB (저역통과 확인)")
# v4부터: 이어폰이 아닌 마이크로 녹음한 자체 녹음(전성환, 아이폰)에도 저역통과
if V not in ("v1", "v2", "v3"):
    for name, ids in [("전성환 녹음", win.index[win.group == "own:jsh"]), ("아이폰 녹음", win.index[win.source == "own_iphone"])]:
        v = hi_ratio(ids)
        check(v < -20, f"{name}: 6.5~8 kHz가 4~5 kHz보다 {v:.1f} dB (저역통과 확인)")
    v = hi_ratio(win.index[(win.group == "own:psj") & (win.source == "own_home")])
    print(f"   참고  박성진 이어폰 녹음(필터 없음, 마이크 자체 한계): {v:.1f} dB")

print(f"\n문제 {bad}건")
sys.exit(1 if bad else 0)
