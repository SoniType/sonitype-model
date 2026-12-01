"""GPU 서버(학교 a5000 서버, vast.ai 등 리눅스)용 학습 스크립트. train_colab.ipynb와 같은 데이터·증강·모델·설정을 한 파일로 묶었다.

Colab에서는 CPU가 2개뿐이라 epoch 시간의 대부분(16~34초)이 전처리 대기였다. CPU가 많은 서버에서
DataLoader 작업 프로세스를 늘리면 그 대기가 줄어든다 (a5000 서버: CPU 40개).

서버에 필요한 파일 (같은 폴더):  train_vast.py, features.py, augment.py, data/windows_v4.npz, data/windows_v4.csv, data/splits_v4.csv
실행:   python train_vast.py --model both               (ResNet-18, MobileNetV2 차례로)
        nohup python train_vast.py --model both > train_log.txt 2>&1 &     (접속이 끊겨도 계속)
결과:   runs/<모델>_<버전><태그>/ best.pt, last.pt(끊기면 이어서), metrics.json, confusion_test.png, <모델>_<버전><태그>.onnx
        넓은 시간 이동(기본)이면 태그는 _wide, --narrow-shift면 태그 없음
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import augment as A    # noqa: E402  간격 바꾸기·말소리 섞기
import features as F   # noqa: E402  보드와 같은 전처리

CLASSES = ["whistle_up", "whistle_down", "tongue_click2", "shh", "clap2", "speech", "background"]
SR = 16000
SHIFT = int(0.4 * SR)                      # 1.4초 샘플에서 1초를 꺼낼 수 있는 여유 (±0.2초)
GAP_P, GAP_RANGE = 0.5, (0.10, 0.40)       # 박수·혀 차기 두 소리 사이 간격 (사람마다 박자가 다름)
SPEECH_P, SPEECH_SNR = 0.25, (20, 30)      # 명령 밑에 말소리를 20~30 dB 작게 (시연 때 말소리는 마이크에서 멀다)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="resnet18", choices=["resnet18", "mobilenet_v2", "both"])
ap.add_argument("--version", default="v4")
ap.add_argument("--data", default=str(HERE / "data"))
ap.add_argument("--out", default=str(HERE / "runs"))
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=40)     # 조기 종료 끔 (train_colab.ipynb와 같게, 11/24)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--per-class", type=int, default=1000)  # 1 epoch에 클래스마다 뽑는 개수 (총 7,000개)
ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
ap.add_argument("--no-pretrained", action="store_true", help="맥에서 흐름만 시험할 때")
ap.add_argument("--narrow-shift", action="store_true", help="예전처럼 시간 이동 ±0.2초만 (12/1 이전 방식)")
args = ap.parse_args()

# ---------------------------------------------------------------- 데이터
D, V = Path(args.data), args.version
audio = np.load(D / f"windows_{V}.npz")["audio"]               # int16 [N, 22400] = 1.4초 샘플
win = pd.read_csv(D / f"windows_{V}.csv", index_col="idx")
win["split"] = pd.read_csv(D / f"splits_{V}.csv", index_col="idx").split
Y = win.cls.map(CLASSES.index).to_numpy()
ON, OFF = win.on.to_numpy(), win.off.to_numpy()                 # 샘플 안에서 소리가 있는 구간(초)
KIND = win.kind.to_numpy() if "kind" in win else np.full(len(win), "orig")   # single = 2회 중 한 번만 남긴 배경
idx = {s: win.index[win.split == s].to_numpy() for s in ["train", "val", "test"]}
# 섞는 소리는 학습용 샘플에서만 가져온다 (검증·평가 소리가 학습에 새지 않게)
noise_pool = win.index[(win.split == "train") & (win.cls == "background")].to_numpy()
speech_pool = win.index[(win.split == "train") & (win.cls == "speech") & win.source.str.startswith("own")].to_numpy()
print(pd.crosstab(win.cls, win.split).reindex(CLASSES)[["train", "val", "test"]], flush=True)

# ---------------------------------------------------------------- 1초 꺼내기 + 증강 (train만)
rng = np.random.default_rng(0)
# 12/1: 명령·1회 샘플을 1초 창 안 아무 위치에나 놓는다. 처음 듣는 사람 녹음에서 소리가 창 가장자리(0~0.2초, 0.8~1초)에
# 있으면 정답이 0.57~0.62로 떨어졌다 (가운데는 0.93~0.97). 전에는 이동이 ±0.2초뿐이라 가장자리를 못 배웠다.
WIDE_SHIFT = not args.narrow_shift
TAG = "_wide" if WIDE_SHIFT else ""


def mix_in(x, pool, a, b, snr_range):
    # pool에서 고른 1초를 x 밑에 섞는다. 신호 세기는 입력 창 안 소리 구간 x[a:b]에서 잰다
    # (짧은 혀 차기는 1초 전체 평균으로 재면 너무 작게 잡혀 소음에 묻힌다). 섞은 소리가 명령보다 커지지 않게 막는다
    j = rng.choice(pool)
    k = rng.integers(SHIFT + 1)
    n = audio[j, k:k + SR].astype(np.float32) / 32768
    return A.mix_under(x, n, rng.uniform(*snr_range), a, b)


def mask_bands(img):
    # Mel 대역 가리기: 연속 1~8대역을 '소리 없음'으로 (dB 채널 0, 변화량 채널 128 = 변화 0)
    w = int(rng.integers(1, 9)); f0 = int(rng.integers(0, 64 - w + 1))
    img = img.copy()
    img[0, f0:f0 + w] = 0
    img[1:, f0:f0 + w] = 128
    return img


def cut_window(snip, on, off, place_anywhere):
    """1.4초 샘플에서 1초 입력 창을 만든다. 돌려주는 것: (1초 소리, 창 안 소리 구간 a, b 샘플)
    place_anywhere: 소리 [on, off]가 창 안 아무 위치에 오도록 고른다. 샘플 밖으로 나가는 부분은
    그 샘플의 가장 조용한 부분(바닥 소음)으로 채운다. 0으로 채우면 실제 마이크에 없는 무음이 생긴다."""
    L = off - on
    if place_anywhere and L < 1.0:
        u = rng.uniform(0, 1.0 - L)                      # 창 안에서 소리가 시작하는 위치(초)
        s = int(round((on - u) * SR))                    # 샘플 기준 창 시작. 음수거나 0.4초보다 크면 샘플 밖
        pre, post = max(-s, 0), max(s + SR - len(snip), 0)
        x = snip[max(s, 0):min(s + SR, len(snip))]
        if pre:
            x = A.crossfade(A.quiet_part(snip, pre + 80, rng), x)
        if post:
            x = A.crossfade(x, A.quiet_part(snip, post + 80, rng))
        x = x[:SR]
        a = int(u * SR)
        return x, a, min(a + int(L * SR), SR)
    # 예전 방식: 소리가 1초 안에 다 들어가는 범위에서 ±0.2초 (소리가 1초보다 긴 배경·말소리는 아무 위치)
    lo, hi = max(0.0, off - 1.0), min(0.4, on)
    if lo > hi:
        lo, hi = 0.0, 0.4
    s = int(rng.uniform(lo, hi) * SR)
    return snip[s:s + SR], max(int(on * SR) - s, 0), min(int(off * SR) - s, SR)


def make_input(i, train):
    snip = audio[i].astype(np.float32) / 32768             # 1.4초
    on, off = ON[i], OFF[i]
    if not train:                                          # 평가: 가운데 1초 (명령은 샘플 가운데에 있다)
        return F.features(snip[SHIFT // 2:SHIFT // 2 + SR])
    if Y[i] in (2, 4) and KIND[i] == "orig" and rng.random() < GAP_P:   # 박수·혀 차기 간격 바꾸기
        t = A.find_two(snip)
        g = rng.uniform(*GAP_RANGE)
        y = A.change_gap(snip, g, rng) if t is not None else None
        if y is not None:
            snip, off = y, min(off + g - (t[1] - t[0]) / SR, 1.4)   # 둘째 소리가 밀린 만큼 off도 옮긴다
    # 명령과 1회 샘플은 소리 하나가 있는 샘플이라 창 안 아무 위치에 놓는다 (긴 배경·말소리는 원래대로)
    x, a, b = cut_window(snip, on, off, WIDE_SHIFT and (Y[i] < 5 or KIND[i] == "single"))
    x = x * 10 ** (rng.uniform(-12, 6) / 20)              # 음량 −12 ~ +6 dB
    if rng.random() < 0.5:                                 # 배경 소음 SNR 0~20 dB
        x = mix_in(x, noise_pool, a, b, (0, 20))
    if Y[i] < 5 and rng.random() < SPEECH_P:              # 명령에만 말소리를 깐다
        x = mix_in(x, speech_pool, a, b, SPEECH_SNR)
    img = F.features(np.clip(x, -1, 1))                    # uint8 [3, 64, 64]
    if rng.random() < 0.5:
        img = mask_bands(img)
    return img


class TrainSet(Dataset):
    def __len__(self):
        return len(idx["train"])

    def __getitem__(self, k):
        i = idx["train"][k]
        return torch.from_numpy(make_input(i, True)), int(Y[i])


def seed_worker(_):
    # 작업 프로세스마다 다른 난수 (안 하면 모든 프로세스가 같은 증강을 반복)
    global rng
    rng = np.random.default_rng(torch.initial_seed() % 2**32)


def fixed_set(ids):                                             # 검증·평가는 증강 없이 한 번만 변환
    return torch.from_numpy(np.stack([make_input(i, False) for i in ids])), Y[ids]


# ---------------------------------------------------------------- 모델
class Net(nn.Module):
    # 입력 [N,3,64,64], 값 0~255 (features.py 출력 그대로). 정규화를 모델 안에 넣어 보드는 uint8을 그대로 넣는다.
    def __init__(self, name, pretrained=True):
        super().__init__()
        w = "IMAGENET1K_V1" if pretrained else None
        if name == "resnet18":
            m = torchvision.models.resnet18(weights=w); m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
        else:
            m = torchvision.models.mobilenet_v2(weights=w); m.classifier[1] = nn.Linear(m.last_channel, len(CLASSES))
        self.m = m

    def forward(self, x):
        return self.m(x / 127.5 - 1.0)


def run(name):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    out = Path(args.out) / f"{name}_{V}{TAG}"
    out.mkdir(parents=True, exist_ok=True)
    lr = 3e-4 if name == "resnet18" else 5e-4
    print(f"\n=== {name} {V} | {dev} | 작업 프로세스 {args.workers} | lr {lr} | 저장 {out}", flush=True)

    ytr = Y[idx["train"]]
    weights = 1.0 / np.bincount(ytr, minlength=len(CLASSES))[ytr]   # 클래스마다 같은 확률로 뽑기
    sampler = WeightedRandomSampler(weights, num_samples=args.per_class * len(CLASSES), replacement=True)
    loader = DataLoader(TrainSet(), batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                        worker_init_fn=seed_worker, pin_memory=amp, drop_last=True, persistent_workers=args.workers > 0,
                        # fork: 작업 프로세스가 이미 읽어 둔 데이터(audio)를 그대로 물려받는다.
                        # spawn(맥 기본)은 스크립트를 처음부터 다시 실행해 데이터를 또 읽고 학습까지 다시 시작한다
                        multiprocessing_context="fork" if args.workers > 0 else None)
    Xva, Yva = fixed_set(idx["val"])
    Xte, Yte = fixed_set(idx["test"])

    torch.manual_seed(0)
    model = Net(name, not args.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)            # 과신을 줄여 확률 0.7 기준이 의미 있게
    scaler = torch.amp.GradScaler(enabled=amp)
    start, best, bad, hist = 0, -1.0, 0, []
    if (out / "last.pt").exists():                              # 끊겼다가 다시 돌리면 이어서
        ck = torch.load(out / "last.pt", weights_only=False, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, bad, hist = ck["epoch"] + 1, ck["best"], ck["bad"], ck["hist"]
        print(f"{start} epoch부터 이어서 (지금까지 최고 {best:.3f})", flush=True)

    def predict(X):
        model.eval()
        outs = []
        with torch.no_grad(), torch.autocast(dev, enabled=amp):
            for k in range(0, len(X), 512):
                outs.append(model(X[k:k + 512].to(dev).float()).float().softmax(1).cpu())
        return torch.cat(outs).numpy()

    for ep in range(start, args.epochs):
        if bad >= args.patience:
            break
        model.train()
        t0 = tl = time.time(); wait = 0.0; losses = []
        for x, y in loader:
            wait += time.time() - tl                            # 전처리(CPU)를 기다린 시간
            x, y = x.to(dev, non_blocking=True).float(), y.to(dev, non_blocking=True)
            with torch.autocast(dev, enabled=amp):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            losses.append(loss.item()); tl = time.time()
        sched.step()
        f1 = f1_score(Yva, predict(Xva).argmax(1), average="macro")
        sec = time.time() - t0
        hist.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), val_f1=float(f1), sec=sec, wait=wait))
        if f1 > best:
            best, bad = f1, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep, best=best, bad=bad, hist=hist), out / "last.pt")
        print(f"epoch {ep + 1:2d}  loss {np.mean(losses):.3f}  val macro-F1 {f1:.3f}  {sec:.0f}초 "
              f"(전처리 대기 {wait:.0f}초){'  *' if bad == 0 else ''}", flush=True)
    print(f"끝. 최고 검증 macro-F1 {best:.3f}", flush=True)

    # ---------------- 평가 (best.pt)
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    pred = predict(Xte).argmax(1)
    print(classification_report(Yte, pred, labels=list(range(len(CLASSES))), target_names=CLASSES,
                                digits=3, zero_division=0), flush=True)
    cm = confusion_matrix(Yte, pred, labels=range(len(CLASSES)))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(xticks_rotation=45, cmap="Blues")
        plt.title(f"{name} {V} test"); plt.tight_layout(); plt.savefig(out / "confusion_test.png", dpi=120); plt.close()
    except ImportError:
        pass
    print("혼동 행렬 (행: 정답, 열: 예측)\n", pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string(), flush=True)
    ignore = np.isin(Yte, [5, 6])
    false_cmd = float(((pred < 5) & ignore).sum() / ignore.sum())
    print(f"말소리·배경이 명령으로 분류된 비율: {false_cmd:.2%}")
    te = idx["test"]
    single = KIND[te] == "single"
    if single.any():
        ok1 = pred[single] >= 5
        print(f"1회 소리를 무시한 비율: {ok1.mean():.3f} ({ok1.sum()}/{single.sum()}), "
              f"잘못 본 명령: {pd.Series([CLASSES[c] for c in pred[single][~ok1]]).value_counts().to_dict()}")
    own = win.loc[te, "source"].str.startswith("own").to_numpy()
    by_who = pd.DataFrame({"cls": win.loc[te, "cls"].to_numpy()[own], "who": win.loc[te, "group"].to_numpy()[own],
                           "ok": (pred == Yte)[own]})
    print("자체 녹음 사람별 정답 비율 (평가 데이터)")
    print(by_who.groupby(["cls", "who"]).ok.agg(["mean", "size"]).round(3).unstack().reindex(CLASSES).dropna(how="all"), flush=True)
    metrics = dict(model=name, version=V, best_val_f1=best, test_f1=float(f1_score(Yte, pred, average="macro")),
                   test_recall={c: float(cm[k, k] / max(cm[k].sum(), 1)) for k, c in enumerate(CLASSES)},
                   false_command_rate=false_cmd,
                   single_ignore=float((pred[single] >= 5).mean()) if single.any() else None, hist=hist)
    json.dump(metrics, open(out / "metrics.json", "w"), ensure_ascii=False, indent=1)

    # ---------------- ONNX: 입력 images [1,3,64,64] 고정, opset 12, 출력 logits (확률은 보드에서 softmax)
    import onnxruntime as ort
    cpu = Net(name, pretrained=False).eval()
    cpu.load_state_dict(torch.load(out / "best.pt", map_location="cpu"))
    path = out / f"{name}_{V}{TAG}.onnx"
    torch.onnx.export(cpu, torch.zeros(1, 3, 64, 64), str(path), input_names=["images"],
                      output_names=["logits"], opset_version=12, dynamo=False)
    sess = ort.InferenceSession(str(path))
    diff, same = 0.0, 0
    with torch.no_grad():
        for k in range(len(Xte)):
            x = Xte[k:k + 1].float()
            a = cpu(x).numpy(); b = sess.run(None, {"images": x.numpy()})[0]
            diff = max(diff, float(np.abs(a - b).max())); same += int(a.argmax() == b.argmax())
    print(f"ONNX 최대 오차 {diff:.2e} (목표 1e-4 이하), 예측 일치 {same}/{len(Xte)} -> {path}", flush=True)


for name in (["resnet18", "mobilenet_v2"] if args.model == "both" else [args.model]):
    run(name)
print("ALL_DONE", flush=True)
