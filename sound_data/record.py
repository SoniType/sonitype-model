"""자체 녹음 스크립트: 화면 신호에 맞춰 소리를 내면 1회씩 wav로 저장.

예)  ../.venv/bin/python record.py --list                        # 입력 장치 목록
     ../.venv/bin/python record.py --cls whistle_up --who psj --n 50 --device 3
     ../.venv/bin/python record.py --cls background --who psj --n 1 --dur 120   # 2분 연속

저장: recordings/<who>/<cls>/<cls>_<who>_<날짜시간>_<번호>.wav  (16 kHz mono, PCM16)
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SR = 16000
ROOT = Path(__file__).resolve().parent

GUIDE = {
    "whistle_up":    ("휘파람 ↗", "낮은 음에서 높은 음으로 올리는 휘파람 한 번 (약 0.5초)", 1.5),
    "whistle_down":  ("휘파람 ↘", "높은 음에서 낮은 음으로 내리는 휘파람 한 번 (약 0.5초)", 1.5),
    "tongue_click2": ("혀 차기 2회", "혀로 '똑똑' 두 번 (평소처럼 이어서)", 1.5),
    "shh":           ("쉬", "'쉬~' 한 번 (약 0.5~0.8초)", 1.5),
    "clap2":         ("박수 2회", "박수 '짝짝' 두 번", 1.5),
    "speech":        ("말소리", "아무 문장이나 평소처럼 말하기 (발표하듯이)", 3.0),
    "background":    ("배경 소음", "아무 소리도 내지 말고 가만히 (키보드·발자국 등 생활 소음은 그대로)", 10.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="입력 장치 목록 보기")
    ap.add_argument("--cls", choices=GUIDE.keys())
    ap.add_argument("--who", help="녹음자 이름 (영문, 예: psj, jsh)")
    ap.add_argument("--n", type=int, default=30, help="녹음 횟수")
    ap.add_argument("--dur", type=float, help="1회 녹음 길이(초). 기본값은 클래스별")
    ap.add_argument("--device", type=int, default=None, help="입력 장치 번호 (--list 참고)")
    ap.add_argument("--place", default="home", help="녹음 장소 태그 (home, lab, classroom 등)")
    a = ap.parse_args()

    if a.list:
        print(sd.query_devices())
        return
    if not (a.cls and a.who):
        ap.error("--cls 와 --who 가 필요함")

    name, how, dur0 = GUIDE[a.cls]
    dur = a.dur or dur0
    out = ROOT / "recordings" / a.who / a.cls
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%m%d%H%M")
    dev = sd.query_devices(a.device, "input")
    print(f"\n[{name}] {how}\n장치: {dev['name']} / {a.n}회 x {dur}초 / 저장: {out}\n")
    input("Enter를 누르면 시작 (중간에 멈추려면 Ctrl+C)")

    saved = 0
    try:
        for i in range(1, a.n + 1):
            for c in ("3", "2", "1"):
                print(f"\r  {i:3d}/{a.n}  준비 {c} ", end="", flush=True)
                time.sleep(0.35)
            print(f"\r  {i:3d}/{a.n}  ● 지금!      ", end="", flush=True)
            x = sd.rec(int(dur * SR), samplerate=SR, channels=1, dtype="float32", device=a.device)
            sd.wait()
            x = x[:, 0]
            peak = float(np.max(np.abs(x)))
            warn = "  ⚠ 너무 작음" if peak < 0.02 and a.cls != "background" else ""
            warn = "  ⚠ 소리 깨짐(너무 큼)" if peak > 0.99 else warn
            f = out / f"{a.cls}_{a.who}_{a.place}_{stamp}_{i:03d}.wav"
            sf.write(f, x, SR, subtype="PCM_16")
            saved += 1
            print(f"\r  {i:3d}/{a.n}  저장 (peak {peak:.2f}){warn}      ")
            time.sleep(0.4)
    except KeyboardInterrupt:
        print("\n중단")
    print(f"\n{saved}개 저장 -> {out}")


if __name__ == "__main__":
    main()
