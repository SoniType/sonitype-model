"""명령 녹음 증강.

1. single(): 두 소리 중 하나만 남긴 '1회' 소리를 만든다. 사양상 1회는 무시해야 하므로 background로 쓴다.
2. change_gap(): 두 소리 사이 간격을 바꾼다. 사람마다 박자가 달라서(11/23 측정: 박수 간격
   박성진 0.15초, 전성환 0.22초) 한 사람 박자에만 맞춰지지 않게 한다.

3. mix_under(): 명령 밑에 말소리를 작게 깐다. 발표하면서 명령을 내는 시연 상황을 배우게 한다.
   명령이 말소리보다 확실히 커야 한다(SNR 5~20 dB). 말소리가 크면 '말소리 = 명령'으로 배워 오탐이 는다.

들어 보기용 예시 만들기 (프로젝트/train 에서):
  ../.venv/bin/python augment.py          → sound_data/augment_preview/<클래스>/   원본·1회·간격 바꾼 wav
  ../.venv/bin/python augment.py speech   → sound_data/augment_preview/speech_mix/ 말소리 깐 wav
"""
import numpy as np
from scipy.signal import find_peaks

SR = 16000
ENV = 32                       # 포락선 칸 크기 (2 ms)


def envelope(x):
    n = len(x) // ENV
    return np.abs(x[:n * ENV]).reshape(n, ENV).max(1)


def find_two(x):
    """두 소리의 봉우리 위치와, 둘 사이에서 가장 조용한 지점(자르는 곳)을 샘플 단위로 돌려준다.
    봉우리는 가장 큰 소리의 10% 이상, 서로 80 ms 이상 떨어진 것 중 가장 큰 두 개. 못 찾으면 None.
    (처음엔 20%였는데 둘째 혀 차기가 약한 녹음 16개를 놓쳐서 10%로 낮췄다, check_data.py 11/24)"""
    env = envelope(x)
    p, prop = find_peaks(env, height=env.max() * 0.1, distance=40)
    if len(p) < 2:
        return None
    p1, p2 = sorted(p[np.argsort(prop["peak_heights"])[-2:]])
    cut = p1 + int(np.argmin(env[p1:p2]))                 # 두 소리 사이 가장 조용한 칸
    return p1 * ENV, p2 * ENV, cut * ENV


def quiet_part(x, length, rng):
    """파일에서 가장 조용한 0.1초를 이어 붙여 length 샘플의 '바닥 소음'을 만든다.
    0으로 채우면 실제 마이크에 없는 완전한 무음이 생기기 때문이다."""
    w = int(0.1 * SR)
    starts = np.arange(0, len(x) - w, w // 2)
    s = starts[np.argmin([np.mean(x[a:a + w] ** 2) for a in starts])]
    q = x[s:s + w]
    reps = int(np.ceil(length / w)) + 1
    tile = np.concatenate([q[::(-1) ** k] for k in range(reps)])   # 앞뒤를 번갈아 이어 끊김 소리를 줄임
    k = rng.integers(w)
    return tile[k:k + length]


def crossfade(a, b, n=80):
    """a 끝과 b 앞을 5 ms 동안 겹쳐 이어 붙인다 (그냥 붙이면 '틱' 소리가 난다)."""
    n = min(n, len(a), len(b))
    w = np.linspace(0, 1, n, dtype=np.float32)
    return np.concatenate([a[:-n], a[-n:] * (1 - w) + b[:n] * w, b[n:]])


def single(x, keep, rng):
    """keep=0이면 첫 소리만, 1이면 둘째 소리만 남기고 나머지 자리는 바닥 소음으로 채운다."""
    t = find_two(x)
    if t is None:
        return None
    _, _, cut = t
    if keep == 0:
        return crossfade(x[:cut], quiet_part(x, len(x) - cut, rng))
    return crossfade(quiet_part(x, cut, rng), x[cut:])


def change_gap(x, gap_s, rng):
    """두 봉우리 사이 간격을 gap_s초로 바꾼다. 길이는 원래와 같게 맞춘다(뒤를 자르거나 바닥 소음을 붙임).
    줄일 때는 자르는 지점 앞뒤의 조용한 부분에서만 빼서 소리 자체는 건드리지 않는다."""
    t = find_two(x)
    if t is None:
        return None
    p1, p2, cut = t
    d = int(gap_s * SR) - (p2 - p1)                       # 늘릴(+) / 줄일(-) 샘플 수
    if d >= 0:
        y = crossfade(crossfade(x[:cut], quiet_part(x, d + 160, rng)), x[cut:])
    else:
        # 뺄 수 있는 곳: 첫 소리가 봉우리의 10% 아래로 줄어든 뒤 ~ 둘째 소리가 봉우리의 10%를 넘기 5 ms 전.
        # 이 구간 밖을 자르면 소리의 꼬리나 시작(가장 중요한 순간)이 잘린다 (처음 만든 예시에서 둘째 소리가 작아졌음)
        env = envelope(x)
        i1, i2, ic = p1 // ENV, p2 // ENV, cut // ENV
        end1 = i1 + int(np.argmax(env[i1:ic + 1] < env[i1] * 0.1))
        start2 = i2 - int(np.argmax(env[ic:i2 + 1][::-1] < env[i2] * 0.1))
        room_a = (ic - end1) * ENV
        room_b = (start2 - ic) * ENV - int(0.005 * SR)
        if -d > max(room_a, 0) + max(room_b, 0):            # 소리를 깎지 않고는 그만큼 못 줄임
            return None
        a = min(-d // 2, max(room_a, 0)); b = -d - a
        if b > max(room_b, 0):
            a, b = -d - max(room_b, 0), max(room_b, 0)
        y = crossfade(x[:cut - a], x[cut + b:])
    if len(y) >= len(x):
        return y[:len(x)]
    return np.concatenate([y, quiet_part(x, len(x) - len(y), rng)])


def mix_under(x, n, snr_db, a=0, b=None, peak_ratio=1.0):
    """x(명령) 밑에 n(말소리 등)을 snr_db만큼 작게 섞는다.
    명령 세기는 소리가 있는 구간 x[a:b]에서 잰다. 짧은 혀 차기를 전체 평균으로 재면 너무 작게 잡히기 때문이다.
    말이 띄엄띄엄 있는 조각은 평균 세기가 작아 크게 키워지는데, 그 안의 충격음이 명령보다 커지면
    '큰 충격음 + 작은 명령'이 명령 이름을 달게 된다. 그래서 섞은 소리의 최대값이 명령 최대값을 넘지 않게 한다 (peak_ratio=1. 0.5로 했더니 쉬·휘파람은
    충격음이 없는데도 걸려서 SNR 5 dB가 실제 11~16 dB가 됐다, 11/24)."""
    sig = x[a:b] if b is not None and b - a >= 160 else x
    ps, pn = np.mean(sig ** 2), np.mean(n ** 2)
    if ps < 1e-10 or pn < 1e-10:
        return x
    g = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    g = min(g, peak_ratio * np.abs(sig).max() / (np.abs(n).max() + 1e-9))
    return x + n * g


def preview():
    import glob
    from pathlib import Path
    import soundfile as sf

    sound = Path(__file__).resolve().parents[1] / "sound_data"
    out = sound / "augment_preview"
    rng = np.random.default_rng(0)
    # 녹음 3개(박수 박성진·전성환, 혀 차기 박성진) x 5가지 = 15개
    picks = [("clap2", "psj"), ("clap2", "jsh"), ("tongue_click2", "psj")]
    for cls, who in picks:
        (out / cls).mkdir(parents=True, exist_ok=True)
        fs = sorted(glob.glob(str(sound / f"recordings/{who}/{cls}/*.wav")))
        for f in rng.permutation(fs):
            x, _ = sf.read(f, dtype="float32")
            t = find_two(x)
            ys = {"1회_첫째만": single(x, 0, rng), "1회_둘째만": single(x, 1, rng),
                  "간격0.10s": change_gap(x, 0.10, rng), "간격0.40s": change_gap(x, 0.40, rng)}
            if t is not None and all(y is not None for y in ys.values()):
                break                                      # 다섯 가지가 다 만들어지는 녹음을 고른다
        stem = Path(f).stem
        sf.write(out / cls / f"{stem}_0원본_간격{(t[1] - t[0]) / SR:.2f}s.wav", x, SR, subtype="PCM_16")
        for name, y in ys.items():
            sf.write(out / cls / f"{stem}_{name}.wav", y, SR, subtype="PCM_16")
    print("저장:", out)


SNRS = (15, 25)


def preview_speech():
    """명령 4종 x SNR 2가지 = 8개. 학습(train) 쪽 조각만 쓴다.
    시연 때 마이크는 바로 앞(30 cm)이고 강의실 말소리는 몇 m 밖이라, 거리만으로 15~20 dB 차이가 난다고 보고(추정)
    5 dB 대신 15·25 dB로 들어 본다 (11/24)."""
    from pathlib import Path
    import pandas as pd
    import soundfile as sf

    sound = Path(__file__).resolve().parents[1] / "sound_data"
    W = sound / "windows"
    win = pd.read_csv(W / "windows_v2.csv", index_col="idx")
    win["split"] = pd.read_csv(W / "splits_v2.csv", index_col="idx").split
    audio = np.load(W / "windows_v2.npz")["audio"]
    out = sound / "augment_preview" / "speech_mix"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    tr = win[win.split == "train"]
    # 말소리: 박성진 목소리(대본 낭독)와 전성환 수업 녹음. 말이 띄엄띄엄 있거나 충격음이 섞인 조각도
    # 실제 강의실 소리라서 그대로 쓴다 (11/24 결정). 너무 큰 충격음은 mix_under의 최대값 상한이 막는다.
    def speech_of(who):
        return rng.choice(tr.index[(tr.cls == "speech") & (tr.group == f"own:{who}")].to_numpy())
    pairs = [("whistle_up", "psj"), ("tongue_click2", "jsh"), ("shh", "psj"), ("clap2", "jsh")]
    names = {"psj": "박성진목소리", "jsh": "전성환수업"}
    for cls, who in pairs:
        i = rng.choice(tr.index[(tr.cls == cls) & (tr.group == "own:psj")].to_numpy())
        j = speech_of(who)
        x = audio[i].astype(np.float32) / 32768
        n = audio[j].astype(np.float32) / 32768
        a, b = int(win.on[i] * SR), int(win.off[i] * SR)
        for snr in SNRS:
            y = np.clip(mix_under(x, n, snr, a, b), -1, 1)
            sf.write(out / f"{cls}_{names[who]}_SNR{snr}dB.wav", y, SR, subtype="PCM_16")
    print("저장:", out)


if __name__ == "__main__":
    import sys
    preview_speech() if sys.argv[1:] == ["speech"] else preview()
