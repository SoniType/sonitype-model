"""음성 메모처럼 한 파일에 여러 번 녹음한 소리를 1회씩 잘라 recordings/에 저장.

예)  ../.venv/bin/python split_memo.py "~/Desktop/행신동 8.m4a" --cls shh --who psj
     ../.venv/bin/python split_memo.py 파일.m4a --cls clap2 --who psj --dry   # 저장 없이 검출만

저장 이름은 record.py와 같은 형식: recordings/<who>/<cls>/<cls>_<who>_<place>_<날짜시간>_<번호>.wav
(16 kHz mono, 1회 1.5초). 날짜시간은 원본 파일의 수정 시각이라 같은 메모는 같은 세션으로 묶인다.
"""
import argparse
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
CLIP = int(1.5 * SR)          # record.py의 1회 녹음 길이와 맞춤
FRAME = int(0.01 * SR)        # 10 ms 단위로 에너지 계산
ROOT = Path(__file__).resolve().parent


def load_16k(path):
    """m4a 등을 Mac 내장 afconvert로 16 kHz mono wav로 바꿔 읽는다."""
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(path), str(wav)], check=True)
        x, sr = sf.read(wav, dtype="float32")
    assert sr == SR
    return x


def runs(mask):
    """True가 이어진 구간들의 (시작, 끝) 프레임 목록."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def find_events(x, above_db=15, gap_s=0.5, min_s=0.1):
    """조용한 바닥보다 above_db 이상 큰 구간을 찾는다.
    gap_s보다 짧게 끊긴 구간은 하나로 합친다 (박수·혀 차기 2회가 한 번으로 묶이도록 0.5초)."""
    n = len(x) // FRAME
    e = 10 * np.log10((x[:n * FRAME].reshape(n, FRAME) ** 2).mean(1) + 1e-12)
    floor = np.percentile(e, 15)                       # 하위 15%를 조용한 바닥으로 봄
    # 숨소리 같은 짧고 작은 잡음(50 ms 미만이면서 바닥 +30 dB 미만)은 버린다.
    # 박수·혀 차기는 짧아도 크기 때문에 남는다. 이걸 안 버리면 다음 회차와 이어져 버린다.
    parts = [(a, b) for a, b in runs(e > floor + above_db)
             if b - a >= 5 or e[a:b].max() > floor + 30]
    groups = []                                            # 한 회차 = 이어 붙인 parts 묶음
    for p in parts:
        if groups and p[0] - groups[-1][-1][1] <= gap_s * 100:   # 프레임 단위(10 ms)로 비교
            groups[-1].append(p)
        else:
            groups.append([p])
    events = [ev for g in groups for ev in _split_long(g)]
    return [(a * FRAME, b * FRAME) for a, b in events if (b - a) >= min_s * 100]


def _split_long(g, max_s=1.2):
    """사이 잡음 때문에 두 회차가 붙어 max_s보다 길어지면, 가장 긴 쉼에서 나눈다."""
    if g[-1][1] - g[0][0] <= max_s * 100 or len(g) == 1:
        return [(g[0][0], g[-1][1])]
    k = int(np.argmax([g[i + 1][0] - g[i][1] for i in range(len(g) - 1)])) + 1
    return _split_long(g[:k], max_s) + _split_long(g[k:], max_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--cls", required=True)
    ap.add_argument("--who", required=True)
    ap.add_argument("--place", default="home")
    ap.add_argument("--dry", action="store_true", help="검출 결과만 출력")
    ap.add_argument("--skip", type=int, nargs="*", default=[],
                    help="저장하지 않을 회차 번호 (--dry로 보고 녹음 시작 잡음 등을 뺀다)")
    a = ap.parse_args()

    src = Path(a.src).expanduser()
    x = load_16k(src)
    # 박수·혀 차기 2회는 두 소리 사이를 이어 붙여야 하고 (평소처럼 하면 0.5초 안쪽일 것으로 추정, 첫 녹음에서 확인),
    # 나머지는 이어 붙이면 앞뒤 회차가 합쳐지므로 짧게 둔다.
    gap = 0.5 if a.cls in ("clap2", "tongue_click2") else 0.15
    events = find_events(x, gap_s=gap)
    stamp = datetime.fromtimestamp(src.stat().st_mtime).strftime("%m%d%H%M")
    out = ROOT / "recordings" / a.who / a.cls
    print(f"{src.name}: {len(x) / SR:.1f}초, {len(events)}회 검출")

    if not a.dry:
        out.mkdir(parents=True, exist_ok=True)
    for k, (s, e) in enumerate(events, 1):
        if k in a.skip:
            print(f"  {k:3d}  {s / SR:6.2f}-{e / SR:6.2f}s  건너뜀")
            continue
        c = (s + e) // 2                                  # 소리 가운데를 1.5초 창의 가운데에 둠
        lo = min(max(c - CLIP // 2, 0), len(x) - CLIP)     # 파일 끝을 넘지 않게
        clip = x[lo:lo + CLIP]
        warn = "  ⚠ 1.5초보다 김" if e - s > CLIP else ""
        print(f"  {k:3d}  {s / SR:6.2f}-{e / SR:6.2f}s  길이 {(e - s) / SR:.2f}s  peak {np.abs(clip).max():.3f}{warn}")
        if not a.dry:
            sf.write(out / f"{a.cls}_{a.who}_{a.place}_{stamp}_{k:03d}.wav", clip, SR, subtype="PCM_16")
    if not a.dry:
        print(f"저장 -> {out}")


if __name__ == "__main__":
    main()
