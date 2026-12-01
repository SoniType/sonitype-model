"""녹음·공개 데이터에서 학습용 소리 조각을 잘라 한 파일로 모은다.

사용법 (프로젝트/train 에서):  ../.venv/bin/python make_windows.py
출력:  sound_data/windows/windows_v1.npz  (audio: int16 [N, 22400])
       sound_data/windows/windows_v1.csv  (조각마다 클래스, 출처, group, 세션, 소리 위치)

조각 길이는 1.4초다. 모델 입력은 1초인데, 학습할 때 이 안에서 1초를 무작위 위치로 꺼내
시간 이동 증강(±0.2초)을 한다. 소리 위치(on, off)를 같이 저장해 두면, 꺼낸 1초에 소리가
잘리지 않게 이동 범위를 줄일 수 있다.

조각 만드는 규칙 (docs/박성진_모델작업계획.md 2-4)
- 명령 녹음(1.5초): 소리 구간을 찾아 그 가운데를 조각 가운데에 둔다.
- 1.4초보다 짧은 공개 클립(CNVVE): 가운데에 두고 나머지는 보드 배경 소음으로 채운다.
  0으로 채우면 −100 dB 무음이 생기는데 실제 마이크 입력에는 그런 무음이 없다.
- 긴 소리(배경, 말소리): 0.5초 간격으로 자른다. 공개 데이터는 파일당 최대 4개만 무작위로
  쓰고(파일 하나가 독차지하지 않게), 자체 녹음은 같은 마이크라 귀하므로 전부 쓴다.
  말소리는 말이 없는 쉼 구간을 뺀다.
- 공개 데이터에는 6 kHz 저역통과를 건다. 우리 이어폰 마이크는 6 kHz 위를 거의 못 담는데
  공개 데이터에는 그 대역이 살아 있어, 모델이 소리 대신 마이크 차이를 배울 수 있기 때문이다
  (11/20 측정: CNVVE 쉬 6~8 kHz가 5~6 kHz 대비 −3.3 dB, 이어폰 쉬는 −14.9 dB).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import augment as A   # noqa: E402  (1회 소리 만들기)

SR = 16000
SNIP = int(1.4 * SR)          # 조각 길이 (1초 + 앞뒤 0.2초 여유)
HOP = int(0.5 * SR)           # 긴 소리 자르는 간격 (보드의 0.5초 이동과 같음)
MAX_PUBLIC = 4                # 공개 긴 파일 하나에서 쓰는 최대 조각 수
LOWPASS_HZ = 6000             # 공개 데이터를 이어폰 마이크 대역에 맞추는 저역통과 기준
# 8차 Butterworth를 앞뒤로 두 번 거는 셈(sosfiltfilt)이라 위상 지연이 없고, 6 kHz에서 −6 dB, 7 kHz에서 약 −22 dB
LOWPASS = butter(8, LOWPASS_HZ, btype="low", fs=16000, output="sos")
CLASSES = ["whistle_up", "whistle_down", "tongue_click2", "shh", "clap2", "speech", "background"]
COMMANDS = CLASSES[:5]
VERSION = "v4"                # 인자를 안 주면 만드는 버전. 예: make_windows.py v1
# 버전마다 학습 데이터에서 빼는 사람.
# v1: psj 녹음만. jsh 녹음(11/22)은 v1을 처음 듣는 사람으로 평가하는 데 썼다 (make_eval_set.py).
# v2: jsh 녹음도 넣는다 (11/24 결정, 휘파람은 아래 SKIP으로 계속 뺀다).
EVAL_ONLY_WHO = {"v1": {"jsh"}, "v2": set(), "v3": set(), "v4": set()}
# v3: 박수 2회·혀 차기 2회 녹음에서 한 소리만 남긴 조각을 background로 넣는다 (사양: 1회는 무시).
#     원래 녹음과 같은 path로 저장해서 make_splits.py가 원래 녹음과 같은 쪽(train/val/test)으로 보낸다.
SINGLES = {"v3", "v4"}
# v3: 공개 데이터에서 디지털 무음(0으로 채운 구간)이 10% 넘게 들어간 조각을 뺀다. ESC-50은 5초를 못 채운 녹음 뒤를 0으로 채워 두어
#     v2까지 완전 무음 조각이 379개 있었다 (check_data.py, 11/24). 실제 마이크 입력에는 완전한 무음이 없다.
DROP_SILENT = {"v3", "v4"}
# v4: 이어폰이 아닌 마이크로 녹음한 자체 녹음(전성환 전부, 아이폰 휘파람)에도 공개 데이터와 같은 6 kHz 저역통과를 건다.
#     v3까지는 공개 데이터에만 걸어서 전성환 녹음은 6.5~8 kHz가 4~5 kHz보다 −8.5 dB로 고음이 살아 있었다 (11/24 측정).
LOWPASS_OWN = {"v4"}
skip_silent = False          # main()에서 버전에 맞게 정한다
n_silent = 0
# 휘파람을 제대로 못 부는 사람의 휘파람 녹음은 어느 버전에서도 쓰지 않는다 (11/24 결정: 들어 보니 휘파람이 아님)
SKIP = {("jsh", "whistle_up"), ("jsh", "whistle_down")}

SOUND = Path(__file__).resolve().parents[1] / "sound_data"
OUT = SOUND / "windows"
rng = np.random.default_rng(0)
aug_rng = np.random.default_rng(1)   # 1회 조각용. 따로 두어야 공개 데이터 조각 선택(rng)이 v2와 같게 유지된다


def frame_db(x, frame=160):
    """10 ms 단위 에너지(dB)."""
    n = len(x) // frame
    return 10 * np.log10((x[:n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)


def sound_span(x, gap_s):
    """조용한 바닥(하위 15%)보다 15 dB 큰 구간의 처음과 끝(샘플).
    음성 메모에서 잘라 낸 1.5초에는 앞뒤 회차의 끝자락이 들어 있을 수 있다.
    그래서 gap_s 안으로 붙은 구간끼리 묶고, 에너지가 가장 큰 묶음 하나만 고른다.
    CNVVE처럼 소리만 남기고 잘라 둔 클립은 바닥이 곧 소리라서 아무것도 안 잡힌다.
    그때는 파일 전체를 소리로 본다. 아주 작은 파일(최대 0.01 미만)만 소리 없음으로 본다."""
    e = frame_db(x)
    loud = e > np.percentile(e, 15) + 15
    d = np.diff(np.r_[0, loud.astype(int), 0])
    runs = list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
    if not runs:
        return (0, len(x)) if np.abs(x).max() >= 0.01 else None
    groups = [list(runs[0])]
    for a, b in runs[1:]:
        if a - groups[-1][1] <= gap_s * 100:       # 10 ms 칸 단위
            groups[-1][1] = b
        else:
            groups.append([a, b])
    power = 10 ** (e / 10)
    a, b = max(groups, key=lambda g: power[g[0]:g[1]].sum())
    return a * 160, b * 160


def crop_around(x, center):
    """center를 가운데로 SNIP 길이를 자른다. 파일 끝을 넘지 않게 밀어 넣는다."""
    s = int(np.clip(center - SNIP // 2, 0, max(len(x) - SNIP, 0)))
    return x[s:s + SNIP], s


def load(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR and x.ndim == 1, path
    return x


# ---------- 보드 배경 소음 (짧은 클립 채우기용) ----------
board_bg = [load(p) for p in sorted(SOUND.glob("recordings/*/background/*_board_*.wav"))]


def board_noise():
    if not board_bg:
        return np.zeros(SNIP, np.float32)
    x = board_bg[rng.integers(len(board_bg))]
    s = rng.integers(len(x) - SNIP)
    return x[s:s + SNIP]


rows, audio = [], []


def add(snip, cls, path, source, group, session, on, off, start=0, kind="orig"):
    audio.append(np.round(np.clip(snip, -1, 1) * 32767).astype(np.int16))
    rows.append(dict(cls=cls, path=str(path.relative_to(SOUND)), source=source, group=group,
                     session=session, on=round(on / SR, 3), off=round(off / SR, 3),
                     start=round(start / SR, 3),     # 원본 파일에서 조각이 시작하는 위치(초)
                     kind=kind))                     # orig: 녹음 그대로, single: 2회 중 한 번만 남김


def add_short(x, cls, path, source, group, session, kind="orig"):
    """명령 녹음·짧은 클립: 소리 하나를 조각 가운데에 둔다."""
    # 박수·혀 차기 2회는 두 소리 사이가 0.1~0.35초라 0.5초까지 한 소리로 묶는다 (split_memo.py와 같은 기준)
    span = sound_span(x, 0.5 if cls in ("clap2", "tongue_click2") else 0.15)
    if span is None:
        print(f"  소리 없음, 건너뜀: {path.name}")
        return
    a, b = span
    if len(x) < SNIP:                      # 짧으면 보드 배경 소음 위에 얹는다
        pad = (SNIP - len(x)) // 2
        snip = board_noise().copy()
        snip[pad:pad + len(x)] += x
        add(snip, cls, path, source, group, session, pad + a, pad + b, kind=kind)
    else:
        snip, s = crop_around(x, (a + b) // 2)
        add(snip, cls, path, source, group, session, max(a - s, 0), min(b - s, SNIP), s, kind=kind)


def add_long(x, cls, path, source, group, session, max_n=None):
    """긴 소리: 0.5초 간격 조각. 말소리는 가운데 1초에 말이 있는 조각만."""
    starts = list(range(0, len(x) - SNIP + 1, HOP))
    if cls == "speech":
        e = frame_db(x)
        voiced = e > np.percentile(e, 10) + 15          # 파일의 조용한 바닥보다 15 dB 큰 10 ms 칸
        starts = [s for s in starts if voiced[(s + 3200) // 160:(s + 3200 + SR) // 160].mean() >= 0.3]
    if max_n and len(starts) > max_n:
        starts = sorted(rng.choice(starts, max_n, replace=False))
    global n_silent
    for s in starts:
        # 공개 데이터만: 자체 녹음은 이어폰이 조용할 때 거의 0을 내보내는 실제 녹음이라 뺄 이유가 없다
        if skip_silent and not source.startswith("own") and np.mean(np.abs(x[s:s + SNIP]) < 1e-5) > 0.1:
            n_silent += 1
            continue
        add(x[s:s + SNIP], cls, path, source, group, session, 0, SNIP, s)


def main():
    global skip_silent
    version = sys.argv[1] if len(sys.argv) > 1 else VERSION
    skip_silent = version in DROP_SILENT
    eval_only = EVAL_ONLY_WHO[version]
    # ---------- 자체 녹음 ----------
    # 파일 이름: <클래스>_<사람>_<장소>_<날짜시간>_<번호>.wav  → 세션 = 사람_장소_날짜시간
    for path in sorted(SOUND.glob("recordings/*/*/*.wav")):
        cls, who = path.parent.name, path.parent.parent.name
        if cls not in CLASSES or who in eval_only or (who, cls) in SKIP:
            continue
        place, stamp = path.stem[len(cls) + 1:].split("_")[1:3]
        session = f"{who}_{place}_{stamp}"
        source = "own_" + place                          # own_home, own_iphone, own_board
        x = load(path)
        if version in LOWPASS_OWN and (who != "psj" or place == "iphone"):   # 이어폰이 아닌 마이크
            x = sosfiltfilt(LOWPASS, x).astype(np.float32)
        if cls in COMMANDS:
            add_short(x, cls, path, source, f"own:{who}", session)
            if version in SINGLES and cls in ("clap2", "tongue_click2"):
                for keep in (0, 1):                              # 첫째만, 둘째만
                    y = A.single(x, keep, aug_rng)
                    if y is not None:
                        add_short(y, "background", path, source, f"own:{who}", session, kind="single")
        else:
            add_long(x, cls, path, source, f"own:{who}", session)

    # ---------- 공개 데이터 ----------
    m = pd.read_csv(SOUND / "manifest_public.csv")
    m = m[m.cls.isin(CLASSES)]                           # _clap_public 은 원천 자료라 뺀다
    for r in m.itertuples():
        path = SOUND / r.path
        x = sosfiltfilt(LOWPASS, load(path)).astype(np.float32)   # 이어폰 대역에 맞춤
        if len(x) <= int(1.5 * SR):                      # CNVVE 같은 짧은 클립
            add_short(x, r.cls, path, r.source, r.group, r.group)
        else:                                            # ESC-50 5초, Zeroth 4~20초
            add_long(x, r.cls, path, r.source, r.group, r.group, max_n=MAX_PUBLIC)

    OUT.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.index.name = "idx"
    df.to_csv(OUT / f"windows_{version}.csv")
    np.savez(OUT / f"windows_{version}.npz", audio=np.stack(audio))

    if skip_silent:
        print(f"디지털 무음이 10% 넘는 조각 {n_silent}개 뺌")
    print(f"\n조각 {len(df)}개, {len(df) * SNIP * 2 / 1e6:.0f} MB -> {OUT}")
    print(pd.crosstab(df.cls, [df.source, df.group.where(df.source.str.startswith("own"), "")])
          .reindex(CLASSES).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    sys.exit(main())
