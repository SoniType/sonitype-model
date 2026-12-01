"""features.py 확인: librosa와 같은 값이 나오는지, 모양·자료형, 처리 시간.

사용법 (프로젝트/train 에서):  ../.venv/bin/python test_features.py
librosa는 이 테스트에서만 쓴다 (보드에는 필요 없음).
"""
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import features as F

rng = np.random.default_rng(0)
SOUND = Path(__file__).resolve().parents[1] / "sound_data"


def chirp(f0, f1):
    """1초 동안 f0 -> f1 Hz로 음 높이가 바뀌는 사인파. librosa 비교·시간 측정용 입력."""
    t = np.arange(F.N_SAMPLES) / F.SR
    return (0.3 * np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / 2))).astype(np.float32)


def test_shape_and_types():
    x = rng.normal(0, 0.05, F.N_SAMPLES).astype(np.float32)
    img = F.features(x)
    assert img.shape == (3, 64, 64) and img.dtype == np.uint8
    # int16 마이크 입력도 같은 결과
    x16 = np.round(x * 32768).clip(-32768, 32767).astype(np.int16)
    assert np.abs(F.features(x16).astype(int) - img.astype(int)).max() <= 1
    # 길이 맞추기
    assert F.fit_length(np.ones(8000)).shape == (F.N_SAMPLES,)
    assert F.fit_length(np.ones(24000)).shape == (F.N_SAMPLES,)
    print("모양·자료형: OK  (3, 64, 64) uint8, int16 입력 동일")


def test_against_librosa():
    clips = [chirp(500, 3000), rng.normal(0, 0.05, F.N_SAMPLES).astype(np.float32)]
    real = sorted((SOUND / "clips/speech").glob("zeroth_*.wav"))[:3]
    clips += [F.fit_length(sf.read(p, dtype="float32")[0]) for p in real]

    worst = {"mel": 0.0, "dB": 0.0, "d1": 0.0, "d2": 0.0}
    for x in clips:
        ref = librosa.feature.melspectrogram(
            y=x, sr=F.SR, n_fft=F.N_FFT, hop_length=F.HOP, win_length=F.WIN, window="hann",
            center=True, pad_mode="constant", power=2.0, n_mels=F.N_MELS, fmin=F.FMIN, fmax=F.FMAX,
        )[:, :F.N_FRAMES]
        ours = F.mel_power(x)
        worst["mel"] = max(worst["mel"], np.abs(ours - ref).max() / ref.max())

        db_ref = 10 * np.log10(ref + 1e-10)
        db = F.log_mel(x)
        loud = db_ref > -80  # 아주 작은 값은 float 오차가 dB로 크게 보이므로 제외
        worst["dB"] = max(worst["dB"], np.abs(db - db_ref)[loud].max())

        d1_ref = librosa.feature.delta(db, width=9, mode="nearest", axis=-1)
        d2_ref = librosa.feature.delta(d1_ref, width=9, mode="nearest", axis=-1)
        worst["d1"] = max(worst["d1"], np.abs(F.delta(db) - d1_ref).max())
        worst["d2"] = max(worst["d2"], np.abs(F.delta(F.delta(db)) - d2_ref).max())

    print(f"librosa 비교 ({len(clips)}개): Mel 상대오차 {worst['mel']:.1e}, dB 최대차 {worst['dB']:.1e}, "
          f"1차 {worst['d1']:.1e}, 2차 {worst['d2']:.1e}")
    assert worst["mel"] < 1e-4 and worst["dB"] < 1e-2 and worst["d1"] < 1e-3 and worst["d2"] < 1e-3


def test_speed():
    x = chirp(500, 3000)
    F.features(x)
    n = 500
    t0 = time.perf_counter()
    for _ in range(n):
        F.features(x)
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"처리 시간 (이 맥): 1회 {ms:.2f} ms")


if __name__ == "__main__":
    test_shape_and_types()
    test_against_librosa()
    test_speed()
    print("모두 통과")
