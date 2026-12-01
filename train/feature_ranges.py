"""features.py의 0~255 변환 범위(DB_LO, DB_HI, D1_MAX, D2_MAX)를 학습 데이터에서 잰다.

클래스마다 같은 수의 1초 구간을 뽑아 log-Mel과 변화량 값의 분포를 본다.
자체 녹음(sound_data/recordings)이 생기면 다시 돌려서 상수가 맞는지 확인한다.

사용법 (프로젝트/train 에서):  ../.venv/bin/python feature_ranges.py
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from features import N_SAMPLES, SR, delta, log_mel

SOUND = Path(__file__).resolve().parents[1] / "sound_data"


def list_clips():
    """(wav 경로, 클래스) 목록: 공개 데이터 manifest + 자체 녹음 폴더."""
    m = pd.read_csv(SOUND / "manifest_public.csv")
    m = m[~m.cls.str.startswith("_")]  # _clap_public 같은 원천 자료는 제외
    items = [(SOUND / p, c) for p, c in zip(m.path, m.cls)]
    items += [(p, p.parent.name) for p in (SOUND / "recordings").glob("*/*/*.wav")]
    return items


def has_digital_silence(x, ms=10):
    """값이 정확히 0에 가까운 구간이 10 ms 이상 이어지는지 (파일을 0으로 채운 부분)."""
    n = SR * ms // 1000
    run = np.convolve(np.abs(x) < 1e-6, np.ones(n), mode="valid")
    return bool(run.max() >= n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300, help="클래스당 뽑을 1초 구간 수")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    by_cls = defaultdict(list)
    for p, c in list_clips():
        by_cls[c].append(p)

    vals = defaultdict(lambda: defaultdict(list))  # 클래스 -> {db, d1, d2} -> 배열 목록
    for c, paths in sorted(by_cls.items()):
        pick = rng.choice(len(paths), min(a.per_class, len(paths)), replace=False)
        for i in pick:
            x, sr = sf.read(paths[i], dtype="float32")
            assert sr == SR and x.ndim == 1, paths[i]
            if len(x) < N_SAMPLES:  # 1초보다 짧으면 0을 채워야 해서 범위가 왜곡됨 -> 제외
                continue
            s = rng.integers(0, len(x) - N_SAMPLES + 1)  # 무작위 위치에서 1초
            x = x[s:s + N_SAMPLES]
            if has_digital_silence(x):  # 완전한 0 구간은 실제 마이크 입력에 없으므로 제외
                continue
            db = log_mel(x)
            d1 = delta(db)
            vals[c]["db"].append(db.ravel())
            vals[c]["d1"].append(np.abs(d1).ravel())
            vals[c]["d2"].append(np.abs(delta(d1)).ravel())

    print(f"{'클래스':<14}{'구간':>6}{'dB p1':>9}{'p50':>8}{'p99':>8}{'|d1| p99':>10}{'|d2| p99':>10}")
    allv = defaultdict(list)
    for c, v in vals.items():
        db, d1, d2 = (np.concatenate(v[k]) for k in ("db", "d1", "d2"))
        for k, arr in (("db", db), ("d1", d1), ("d2", d2)):
            allv[k].append(arr)
        print(f"{c:<14}{len(v['db']):>6}{np.percentile(db, 1):>9.1f}{np.percentile(db, 50):>8.1f}"
              f"{np.percentile(db, 99):>8.1f}{np.percentile(d1, 99):>10.2f}{np.percentile(d2, 99):>10.2f}")

    db, d1, d2 = (np.concatenate(allv[k]) for k in ("db", "d1", "d2"))
    print("\n전체 (클래스별 같은 수로 뽑은 값)")
    print(f"  dB   p1 {np.percentile(db, 1):.1f}  p99 {np.percentile(db, 99):.1f}")
    print(f"  |d1| p99 {np.percentile(d1, 99):.2f}")
    print(f"  |d2| p99 {np.percentile(d2, 99):.2f}")


if __name__ == "__main__":
    main()
