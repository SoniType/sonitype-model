"""공개 데이터셋(raw/)에서 필요한 소리만 골라 16 kHz mono wav로 clips/<클래스>/ 에 저장.

사용법:  ../.venv/bin/python prepare_public.py
결과:    clips/<class>/<source>_<원본이름>.wav,  manifest_public.csv

manifest의 group 열은 녹음자(또는 원본 녹음) 단위 ID. 학습/평가를 나눌 때
같은 group이 양쪽에 들어가지 않게 이 열로 나누면 됨.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
RAW, CLIPS = ROOT / "raw", ROOT / "clips"
SR = 16000
rng = np.random.default_rng(0)
rows = []

# 상한: 클래스 간 개수 차이가 너무 크지 않게
MAX_SPEECH_ZEROTH_TRAIN = 1500
MAX_SPEECH_FSD = 400
MAX_BG_FSD = 1500


def to_16k_mono(x, sr):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x


def save(x, sr, cls, name, source, license_, group, orig):
    x = to_16k_mono(x, sr)
    if len(x) < SR // 4 or np.max(np.abs(x)) < 1e-4:  # 0.25초 미만 또는 무음은 버림
        return
    out = CLIPS / cls / f"{source}_{name}.wav"
    sf.write(out, x, SR, subtype="PCM_16")
    rows.append(dict(path=str(out.relative_to(ROOT)), cls=cls, source=source,
                     license=license_, group=f"{source}:{group}", orig=orig,
                     sec=round(len(x) / SR, 2)))


def read_bytes(b):
    x, sr = sf.read(io.BytesIO(b), always_2d=False)
    return x, sr


# ---------------------------------------------------------------- ESC-50
def esc50():
    zf = zipfile.ZipFile(RAW / "esc50/ESC-50-master.zip")
    meta = pd.read_csv(zf.open("ESC-50-master/meta/esc50.csv"))
    # 박수는 연속 박수라 '박수 2회'와 달라 쓰지 않는다 (11/20 결정, 자체 녹음만 사용)
    # 사람 목소리류는 배경에서 제외(말소리 클래스와 섞이지 않게)
    voice = {"crying_baby", "laughing", "coughing", "sneezing", "snoring", "drinking_sipping"}
    for r in meta.itertuples():
        if r.category == "clapping" or r.category in voice:
            continue
        else:
            cls = "background"
        x, sr = read_bytes(zf.read(f"ESC-50-master/audio/{r.filename}"))
        save(x, sr, cls, Path(r.filename).stem, "esc50", "CC BY-NC 3.0",
             r.src_file, r.category)


# ---------------------------------------------------------------- CNVVE
def cnvve():
    zf = zipfile.ZipFile(RAW / "cnvve/cnvve_clean.zip")
    for n in zf.namelist():
        if not n.endswith(".wav"):
            continue
        stem = Path(n).stem
        kind, spk = stem.split("_")[:2]
        if kind == "hush":
            cls = "shh"
        elif kind == "psst":
            continue  # 's' 소리가 들어 있어 '쉬'와 헷갈림 -> 사용 안 함
        else:
            cls = "speech"  # ahem/confirm/decline/continuous: 사람 목소리, 무시 대상
        x, sr = read_bytes(zf.read(n))
        save(x, sr, cls, stem, "cnvve", "CC BY 4.0", spk, kind)


# ---------------------------------------------------------------- Zeroth-Korean
def zeroth():
    for fname, cap, split in [("test.parquet", None, "test"),
                              ("train-00000.parquet", MAX_SPEECH_ZEROTH_TRAIN, "train")]:
        df = pd.read_parquet(RAW / "zeroth_ko" / fname)
        if cap and len(df) > cap:
            df = df.sample(cap, random_state=0)
        for i, r in enumerate(df.itertuples()):
            a = r.audio
            x, sr = read_bytes(a["bytes"])
            spk = getattr(r, "speaker_id", None) or Path(a.get("path") or f"u{i}").stem.split("_")[0]
            save(x, sr, "speech", f"{split}_{i:05d}", "zeroth", "CC BY 4.0", spk, split)


# ---------------------------------------------------------------- FSD50K (eval)
def fsd50k():
    gt = zipfile.ZipFile(RAW / "fsd50k/FSD50K.ground_truth.zip")
    ev = pd.read_csv(gt.open("FSD50K.ground_truth/eval.csv"))
    za = zipfile.ZipFile(RAW / "fsd50k/FSD50K.eval_audio.zip")
    names = {Path(n).stem: n for n in za.namelist() if n.endswith(".wav")}

    speech = {"Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
              "Child_speech_and_kid_speaking", "Conversation"}
    # 배경에서 뺄 것: 사람 목소리, 박수, 그리고 명령 소리와 비슷한 휘파람/쉭 소리
    exclude_bg = speech | {"Human_voice", "Singing", "Shout", "Yell", "Screaming", "Laughter",
                           "Chatter", "Whispering", "Speech_synthesizer", "Crowd", "Cheering",
                           "Clapping", "Applause", "Hands", "Finger_snapping",
                           "Whistle", "Whistling", "Hiss", "Breathing", "Sigh"}

    ev["labs"] = ev["labels"].str.split(",").apply(set)
    clap = ev[ev.labs.apply(lambda s: "Clapping" in s)]
    sp = ev[ev.labs.apply(lambda s: bool(s & speech) and not (s & {"Music", "Clapping"}))]
    bg = ev[ev.labs.apply(lambda s: not (s & exclude_bg))]
    sp = sp.sample(min(MAX_SPEECH_FSD, len(sp)), random_state=0)
    bg = bg.sample(min(MAX_BG_FSD, len(bg)), random_state=0)

    for df, cls in [(clap, "_clap_public"), (sp, "speech"), (bg, "background")]:
        for r in df.itertuples():
            key = str(r.fname)
            if key not in names:
                continue
            x, sr = read_bytes(za.read(names[key]))
            save(x, sr, cls, key, "fsd50k", "CC (파일별, eval.csv/라이선스 참고)",
                 key, r.labels)


if __name__ == "__main__":
    for name, fn in [("ESC-50", esc50), ("CNVVE", cnvve), ("Zeroth", zeroth), ("FSD50K", fsd50k)]:
        n0 = len(rows)
        try:
            fn()
            print(f"{name}: {len(rows) - n0} clips")
        except FileNotFoundError as e:
            print(f"{name}: 건너뜀 (파일 없음: {e.filename})")
        except zipfile.BadZipFile as e:
            # 다운로드가 중간에 끊긴 zip. 이 데이터셋만 빼고 나머지는 계속 정리
            print(f"{name}: 건너뜀 (zip 손상, 다시 받아야 함: {e})")
    m = pd.DataFrame(rows)
    m.to_csv(ROOT / "manifest_public.csv", index=False)
    print(m.groupby("cls").agg(clips=("path", "size"), hours=("sec", lambda s: round(s.sum() / 3600, 2)),
                               groups=("group", "nunique")))
