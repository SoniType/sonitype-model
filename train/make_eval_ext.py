"""학습에 안 쓴 사람(kbj, 여성1=f1)의 휴대폰 녹음으로 평가 샘플을 만든다. 학습 데이터(v4)와 섞지 않는다.

사용법 (프로젝트/train 에서):  ../.venv/bin/python make_eval_ext.py
입력:  sound_data/eval_recordings/<사람>/m4a/*.m4a  (한 파일에 같은 소리를 여러 번)
출력:  sound_data/eval_recordings/<사람>/<클래스>/*.wav   1회씩 자른 1.5초 (들어 보기·추적용)
       sound_data/windows/eval_ext.npz, eval_ext.csv     평가 샘플 (학습 샘플과 같은 1.4초 규칙)

학습 데이터와 똑같이 처리한다:
- 휴대폰은 이어폰보다 6 kHz 위가 살아 있으므로 같은 6 kHz 저역통과를 건다 (CLAUDE.md 데이터 작업 규칙).
- 샘플은 make_windows.py의 add_short로 만든다 (소리를 1.4초 가운데에).
- 박수·혀 차기 2회 녹음에서 1회 샘플도 만든다 (augment.single, background). '1회는 무시'를 새 사람으로 잰다.
검출: 박수·혀 차기는 1 kHz 위만 보고 찾는다. 여성1 혀차기는 소리가 작고 저주파 웅웅 소리가 바닥을 높여서,
      그대로 찾으면 25회 중 13회만 잡혔다 (12/1 확인).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "sound_data"))
import augment as A        # noqa: E402
import make_windows as mw  # noqa: E402
import split_memo as S     # noqa: E402

SR = 16000
CLIP = int(1.5 * SR)
HP = butter(4, 1000, btype="high", fs=SR, output="sos")
FILES = {  # (사람, 파일 이름) -> 클래스
    ("kbj", "박수 2회"): "clap2", ("kbj", "혀차기 2번"): "tongue_click2", ("kbj", "혀 쉬 음성 녹음"): "shh",
    ("f1", "박수"): "clap2", ("f1", "쉬"): "shh", ("f1", "혀차기"): "tongue_click2",
    ("f1", "휘파람 up"): "whistle_up", ("f1", "휘파람 down"): "whistle_down",
}
D = mw.SOUND / "eval_recordings"
rng = np.random.default_rng(0)


def main():
    for (who, stem), cls in FILES.items():
        x = sosfiltfilt(mw.LOWPASS, S.load_16k(D / who / "m4a" / f"{stem}.m4a")).astype(np.float32)
        two = cls in ("clap2", "tongue_click2")
        find_in = sosfiltfilt(HP, x).astype(np.float32) if two else x
        events = S.find_events(find_in, above_db=15, gap_s=0.5 if two else 0.15)
        out = D / who / cls
        out.mkdir(parents=True, exist_ok=True)
        n1 = 0
        for k, (s, e) in enumerate(events, 1):
            lo = min(max((s + e) // 2 - CLIP // 2, 0), len(x) - CLIP)
            clip = x[lo:lo + CLIP]
            path = out / f"{cls}_{who}_phone_{k:03d}.wav"
            sf.write(path, clip, SR, subtype="PCM_16")
            mw.add_short(clip, cls, path, "ext_phone", f"ext:{who}", f"{who}_{stem}")
            if two:
                for keep in (0, 1):
                    y = A.single(clip, keep, rng)
                    if y is not None:
                        mw.add_short(y, "background", path, "ext_phone", f"ext:{who}", f"{who}_{stem}", kind="single")
                        n1 += 1
        print(f"{who:3s} {stem:10s} -> {cls:13s} {len(events):3d}회" + (f", 1회 샘플 {n1}개" if two else ""))

    df = pd.DataFrame(mw.rows)
    df.index.name = "idx"
    df.to_csv(mw.OUT / "eval_ext.csv")
    np.savez(mw.OUT / "eval_ext.npz", audio=np.stack(mw.audio))
    print(f"\neval_ext: 샘플 {len(df)}개")
    print(pd.crosstab(df.cls, [df.group, df.kind]).to_string())


if __name__ == "__main__":
    main()
