# %% [markdown]
# # 03. 기판 불량 검출: 학습 사진을 줄이면 얼마나 나빠지나 (DeepPCB, YOLOv8s)
#
# - 학습 사진 900장(100%), 270장(30%), 90장(10%)으로 시드 3개씩, 모두 9번 학습해요.
# - **돌리는 법:** 오른쪽 패널에서 Accelerator는 **GPU T4 x2**, Internet은 **On**으로 바꾸고, 오른쪽 위 **Save Version** → **Save & Run All (Commit)** → **Save**.
# - 끝나면 그 버전의 **Output** 탭에 `logs/`(표와 사진별 예측)와 `weights/`(학습된 모델)가 남아요.
# - 도중에 멈췄으면 그 Output을 **Add Input**으로 붙이고 다시 돌리면 돼요. 끝난 실행은 건너뛰어요.
# - 판정 기준은 결과를 보기 전에 README 4번에 적어 뒀어요.

# %%
# ── 1. 설정 ─────────────────────────────────────────────────────────────
import os, sys, subprocess
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # GPU 2개 중 1개만 쓴다 (02와 같은 조건). torch보다 먼저 와야 한다
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.253", "pandas"], check=True)
import csv, glob, gzip, hashlib, shutil, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, ultralytics
from ultralytics import YOLO, settings
settings.update({"sync": False, "wandb": False})   # 사용 기록 전송과 wandb 로그인 창을 끈다

TEST_RUN = False         # True 로 바꾸면 사진 몇 장, 2에폭으로 몇 분 만에 끝까지 가 본다 (결과는 logs_test 에 따로)
FRACS  = [100, 10, 30]   # 학습 사진 비율(%). 30을 맨 뒤에 둬서, 시간이 모자라면 30% 조건부터 빠진다
SEEDS  = [42, 43, 44]
MODEL  = "yolov8s.pt"    # COCO로 미리 학습된 가중치에서 시작. 같은 데이터에 쓴 공개 결과가 있어 견줘 볼 수 있다
EPOCHS, BATCH, IMG = 50, 16, 640   # 그 공개 결과와 같은 값
LIMIT_H = 11             # Kaggle은 12시간에 끊긴다. 다음 실행이 이 시간을 넘길 것 같으면 시작하지 않고 끝낸다

if TEST_RUN: EPOCHS = 2
dev = 0 if torch.cuda.is_available() else "cpu"
if dev == "cpu" and not TEST_RUN:
    raise SystemExit("GPU가 꺼져 있어요. 오른쪽 패널 Accelerator를 GPU T4 x2 로 바꿔 주세요")
WORK = Path("/kaggle/working"); LOG = WORK / ("logs_test" if TEST_RUN else "logs"); WTS = WORK / ("weights_test" if TEST_RUN else "weights")
TMP  = Path("/tmp/pcb03")    # 데이터와 중간 파일. Output에 남지 않는다 (DeepPCB 사진을 다시 배포하지 않으려고)
for d in (LOG, WTS, TMP): d.mkdir(parents=True, exist_ok=True)
SUMMARY = LOG / "summary.csv"
T0 = time.time()
gpu = torch.cuda.get_device_name(0) if dev == 0 else "cpu"
print("GPU:", gpu, "| torch", torch.__version__, "| ultralytics", ultralytics.__version__)

# 이전에 끝난 실행 가져오기: /kaggle/input 아래에 붙인 예전 Output에서 찾는다
for old in glob.glob(f"/kaggle/input/**/{LOG.name}/summary.csv", recursive=True):
    src = Path(old).parent
    for f in src.glob("*.gz"): shutil.copy(f, LOG)
    for f in src.glob("curve_*.csv"): shutil.copy(f, LOG)
    for f in (src.parent / WTS.name).glob("*.pt"): shutil.copy(f, WTS)
    rows = [pd.read_csv(old)] + ([pd.read_csv(SUMMARY)] if SUMMARY.exists() else [])
    pd.concat(rows).drop_duplicates(["frac", "seed"], keep="last").to_csv(SUMMARY, index=False)

# %% [markdown]
# ## 데이터 받고 나누기
#
# - 제작자가 정한 학습 1,000장과 시험 500장을 그대로 써요. 시험 사진은 학습에도, 모델을 고르는 데도 쓰지 않아요.
# - 시험 500장 중 332장은 학습에 한 번도 안 나온 기판 묶음이에요(`new`). 나머지 168장은 학습과 같은 묶음이고(`seen`), 거의 똑같은 조각도 섞여 있어요. 그래서 점수를 따로 내요.
# - 학습 1,000장에서 100장은 `val`로 떼어 둬요. 확신도가 몇 이상이면 불량이라고 부를지(기준선)를 시험 사진을 안 보고 정하려고요.
# - 90장은 270장 안에, 270장은 900장 안에 들어 있어요. 어떤 사진이 뽑히는지는 시드마다 달라요.

# %%
# ── 2. 데이터 ────────────────────────────────────────────────────────────
RAW = TMP / "raw"
if not (RAW / "PCBData").exists():
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/tangsanli5201/DeepPCB.git", str(RAW)], check=True)
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]   # DeepPCB 번호 1~6 → YOLO 번호 0~5
IMGS, LABS, TEMPS = TMP / "images", TMP / "labels", TMP / "temps"
for d in (IMGS, LABS, TEMPS): d.mkdir(exist_ok=True)

def read_list(name):
    """목록 파일을 읽어 사진을 옮기고 정답을 YOLO 형식(번호, 가운데 x·y, 너비, 높이를 0~1로)으로 바꾼다"""
    items = []
    for line in open(RAW / "PCBData" / name):
        if not line.strip(): continue
        img, lab = line.split(); stem = img[:-4]; iid = Path(stem).name
        boxes = [list(map(int, l.replace(",", " ").split())) for l in open(RAW / "PCBData" / lab) if l.strip()]
        shutil.copy(RAW / "PCBData" / f"{stem}_test.jpg", IMGS / f"{iid}.jpg")    # 불량이 있는 사진
        shutil.copy(RAW / "PCBData" / f"{stem}_temp.jpg", TEMPS / f"{iid}.jpg")   # 짝이 되는 정상 사진
        (LABS / f"{iid}.txt").write_text("".join(
            f"{c-1} {(x1+x2)/2/640:.6f} {(y1+y2)/2/640:.6f} {(x2-x1)/640:.6f} {(y2-y1)/640:.6f}\n" for x1, y1, x2, y2, c in boxes))
        items.append(dict(image=iid, group=stem.split("/")[0], boxes=[(b[4]-1, *b[:4]) for b in boxes]))
    return items

trainval, test = read_list("trainval.txt"), read_list("test.txt")
GT = {x["image"]: x["boxes"] for x in trainval + test}   # 사진 이름 → 정답 상자들
GROUP = {x["image"]: x["group"] for x in trainval + test}

def spread_order(ids, salt):
    """묶음마다 고르게 섞은 순서. 어디서 잘라도 묶음 비율이 비슷하다. 해시로 섞어서 언제 어디서 돌려도 같다"""
    by = {}
    for i in ids: by.setdefault(GROUP[i], []).append(i)
    key = lambda i: hashlib.md5(f"{salt}-{i}".encode()).hexdigest()
    pos = {i: (k + 0.5) / len(g) for g in by.values() for k, i in enumerate(sorted(g, key=key))}
    return sorted(ids, key=lambda i: (pos[i], key(i)))

order = spread_order([x["image"] for x in trainval], "val")
val_ids, pool = order[:100], order[100:]                       # 떼어 둔 100장 / 학습에 쓸 수 있는 900장
train_order = {s: spread_order(pool, s) for s in SEEDS}        # 앞에서부터 90장 ⊂ 270장 ⊂ 900장
seen_groups = {x["group"] for x in trainval}
test_new  = [x["image"] for x in test if x["group"] not in seen_groups]
test_seen = [x["image"] for x in test if x["group"] in seen_groups]
assert len(GT) == 1500 and len(set(pool) | set(val_ids)) == 1000

pd.DataFrame([dict(image=i, group=GROUP[i],
                   part="val" if i in set(val_ids) else "train" if i in set(pool) else "test_new" if i in set(test_new) else "test_seen",
                   **{f"rank_s{s}": train_order[s].index(i) + 1 if i in train_order[s] else "" for s in SEEDS}) for i in GT]
             ).to_csv(LOG / "splits.csv", index=False)          # rank 가 90 이하면 10%, 270 이하면 30%에 들어간 사진
print("나눈 목록 확인 번호:", hashlib.md5((LOG / "splits.csv").read_bytes()).hexdigest()[:8])
if TEST_RUN: val_ids, test_new, test_seen = val_ids[:8], test_new[:8], test_seen[:8]
print(f"학습 {len(pool)} | val {len(val_ids)} | 시험 new {len(test_new)}, seen {len(test_seen)}")

# %% [markdown]
# ## 학습, 점수, 사진별 예측
#
# 사진이 적으면 1에폭이 짧아져서 학습량까지 같이 줄어요. 그러면 "사진이 적어서"인지 "덜 배워서"인지 구분이 안 돼요. 그래서 적은 사진은 여러 번 반복해 넣어 **1에폭을 항상 900장 분량**으로 맞췄어요. 9번 모두 학습 횟수가 같아요.

# %%
# ── 3. 함수 ─────────────────────────────────────────────────────────────
def write_yaml(name, train_ids, test_ids):
    """YOLO에게 어떤 사진을 쓸지 알려 주는 파일을 만든다"""
    for part, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        (TMP / f"{name}_{part}.txt").write_text("\n".join(str(IMGS / f"{i}.jpg") for i in ids))
    y = TMP / f"{name}.yaml"
    y.write_text(f"train: {TMP}/{name}_train.txt\nval: {TMP}/{name}_val.txt\ntest: {TMP}/{name}_test.txt\nnames: {NAMES}\n")
    return str(y)

def train(frac, seed, left):
    n = round(len(pool) * frac / 100)
    ids = train_order[seed][:n]
    size = 32 if TEST_RUN else len(pool)
    epoch_ids = [ids[k % n] for k in range(size)]              # 1에폭을 항상 900장 분량으로 채운다
    ends = []
    def eta(tr):                                               # 2번째 에폭 시간으로 전체 시간을 어림한다 (1번째는 준비 때문에 느리다)
        ends.append(time.time())
        if len(ends) == 2:
            m = (ends[1] - ends[0]) * EPOCHS / 60
            print(f"\n[시간] 1에폭 {ends[1]-ends[0]:.0f}초 → 실행 1번 약 {m:.0f}분, 남은 {left}번 모두 약 {m*left/60:.1f}시간 (채점 시간 별도)\n")
    model = YOLO(MODEL); model.add_callback("on_train_epoch_end", eta)
    model.train(data=write_yaml(f"f{frac}_s{seed}", epoch_ids, test_new), epochs=EPOCHS, batch=BATCH, imgsz=IMG, seed=seed,
                optimizer="AdamW", lr0=0.001, momentum=0.9, warmup_bias_lr=0.0,   # 자동 선택이 고르는 값을 고정해 적은 것
                val=False, save=False, plots=False,             # 중간 점수로 모델을 고르지 않는다. 항상 마지막 에폭을 쓴다
                device=dev, workers=min(4, os.cpu_count()), project=str(TMP / "runs"), name=f"f{frac}_s{seed}", exist_ok=True)
    return Path(model.trainer.last), Path(model.trainer.csv), n

def score(model, name, ids):
    """mAP(정답 상자를 얼마나 잘 찾았는지 0~1). Ultralytics 채점기를 그대로 쓴다"""
    b = model.val(data=write_yaml(f"eval_{name}", ids, ids), split="test", imgsz=IMG, batch=BATCH, rect=False, plots=False,
                  verbose=False, device=dev, workers=2, project=str(TMP / "runs"), name="val", exist_ok=True).box
    per = {f"ap50_{NAMES[c]}": round(float(a), 4) for c, a in zip(b.ap_class_index, b.ap50)}
    return round(float(b.map50), 4), round(float(b.map), 4), per

def predict(model, folder, ids):
    """사진마다 예측 상자를 (사진, 종류, 확신도, 상자)로 모은다. 나중에 기준선을 바꿔 볼 수 있게 확신도 0.001부터 다 남긴다"""
    rows = []
    for k in range(0, len(ids), BATCH):
        part = ids[k:k+BATCH]
        out = model.predict([str(folder / f"{i}.jpg") for i in part], imgsz=IMG, conf=0.001, max_det=300, device=dev, verbose=False)
        for i, r in zip(part, out):
            for x, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                rows.append((i, int(c), round(p, 5), *[round(v, 1) for v in x]))
    return rows

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    return w * h / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w * h)

def count_errors(gt, preds, thr=0.33):
    """사진 한 장에서 정답 상자와 예측 상자를 짝지어 센다. gt: (종류, x1,y1,x2,y2), preds: (종류, 확신도, x1,y1,x2,y2)"""
    preds = sorted(preds, key=lambda p: -p[1]); left = list(range(len(gt))); rest = []
    n = dict(hit=0, wrong_type=0, missed=0, false_alarm=0, duplicate=0)
    def match(p, same):                                         # 아직 짝이 없는 정답 중 가장 많이 겹치는 것
        c = [(iou(gt[g][1:], p[2:]), g) for g in left if (gt[g][0] == p[0]) or not same]
        return max(c)[1] if c and max(c)[0] >= thr else None
    for p in preds:                                             # 1) 자리와 종류가 다 맞으면 '찾음'
        g = match(p, True)
        if g is None: rest.append(p)
        else: left.remove(g); n["hit"] += 1
    for p in rest:                                              # 2) 남은 예측: 자리만 맞음 / 이미 찾은 불량에 또 / 아무것도 없는 곳
        g = match(p, False)
        if g is not None: left.remove(g); n["wrong_type"] += 1
        elif any(iou(t[1:], p[2:]) >= thr for t in gt): n["duplicate"] += 1
        else: n["false_alarm"] += 1
    n["missed"] = len(left)                                     # 3) 끝까지 짝이 없는 정답은 '놓침'
    return n

def errors_at(rows, ids, gt, conf):
    """확신도가 conf 이상인 예측만 불량으로 치고 사진마다 센다"""
    by = {i: [] for i in ids}
    for i, c, p, *x in rows:
        if i in by and p >= conf: by[i].append((c, p, *x))
    return pd.DataFrame([count_errors(gt.get(i, []), by[i]) for i in ids])

def rates(e):
    """recall: 진짜 불량 중 찾은 비율(놓치면 내려간다). precision: 불량이라고 한 것 중 맞은 비율(헛경보가 많으면 내려간다)"""
    s = e.sum(); real = s.hit + s.wrong_type + s.missed; said = s.hit + s.wrong_type + s.false_alarm + s.duplicate
    return s.hit / max(real, 1), s.hit / max(said, 1)

def pick_threshold(rows):
    """기준선: 떼어 둔 val 100장에서 F1(recall과 precision을 함께 보는 값)이 가장 높은 확신도. 시험 사진은 보지 않는다"""
    best = (-1, 0)
    for conf in np.arange(0.05, 0.96, 0.01):
        rec, pre = rates(errors_at(rows, val_ids, GT, conf)); f1 = 2 * rec * pre / max(rec + pre, 1e-9)
        if f1 > best[0]: best = (f1, round(float(conf), 2))    # 같으면 낮은 쪽 (덜 놓치는 쪽)
    return best[1]

# 세는 방법이 맞는지 작은 예로 확인: 찾음 1, 종류 틀림 1, 놓침 1, 헛경보 1, 중복 1
_g = [(0, 0, 0, 10, 10), (1, 50, 50, 60, 60), (2, 90, 90, 99, 99)]
_p = [(0, .9, 0, 0, 10, 10), (0, .8, 1, 0, 10, 10), (3, .7, 50, 50, 60, 60), (4, .6, 200, 200, 210, 210)]
assert count_errors(_g, _p) == dict(hit=1, wrong_type=1, missed=1, false_alarm=1, duplicate=1)

# %%
# ── 4. 실행 ─────────────────────────────────────────────────────────────
done = {(int(r.frac), int(r.seed)) for r in pd.read_csv(SUMMARY).itertuples()} if SUMMARY.exists() else set()
print("이미 끝난 실행:", sorted(done) or "없음")
# 100%와 10%를 시드마다 먼저 끝내고 30%는 마지막에. 중간에 멈춰도 가장 큰 차이는 비교할 수 있다
plan = [(f, s) for s in SEEDS for f in FRACS if f != 30] + [(30, s) for s in SEEDS if 30 in FRACS]
plan = [x for x in plan if x not in done]
if TEST_RUN: plan = plan[:2]
longest = 0
for k, (frac, seed) in enumerate(plan):
    if (time.time() - T0 + longest * 1.1) / 3600 > LIMIT_H:
        print(f"시간이 모자라 여기서 멈춰요. 남은 실행: {plan[k:]}"); break
    t = time.time(); tag = f"f{frac}_s{seed}"
    print(f"\n===== {k+1}/{len(plan)} | 학습 사진 {frac}% | 시드 {seed} =====")
    last, curve, n = train(frac, seed, len(plan) - k)
    train_min = (time.time() - t) / 60
    model = YOLO(last)
    m_new, m_all, m_seen = score(model, "new", test_new), score(model, "all", test_new + test_seen), score(model, "seen", test_seen)
    test_ids = test_new + test_seen
    sets = dict(test=(IMGS, test_ids), test_temp=(TEMPS, test_ids), val=(IMGS, val_ids), val_temp=(TEMPS, val_ids))
    preds = {name: predict(model, folder, ids) for name, (folder, ids) in sets.items()}   # _temp 은 불량 없는 사진
    with gzip.open(LOG / f"preds_{tag}.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["set", "image", "cls", "conf", "x1", "y1", "x2", "y2"])
        for name, rows in preds.items(): w.writerows([name, *r] for r in rows)
    shutil.copy(last, WTS / f"yolov8s_{tag}.pt"); shutil.copy(curve, LOG / f"curve_{tag}.csv")
    thr = pick_threshold(preds["val"])
    e = errors_at(preds["test"], test_new, GT, thr); clean = errors_at(preds["test_temp"], test_new, {}, thr)
    rec, pre = {}, {}
    for name, ids in (("new", test_new), ("all", test_ids), ("seen", test_seen)):
        rec[f"recall_{name}"], pre[f"precision_{name}"] = [round(float(v), 4) for v in rates(errors_at(preds["test"], ids, GT, thr))]
    row = dict(frac=frac, seed=seed, n_train=n, epochs=EPOCHS, threshold=thr, **rec, **pre, map50_new=m_new[0], map50_95_new=m_new[1],
               map50_all=m_all[0], map50_95_all=m_all[1], map50_seen=m_seen[0], map50_95_seen=m_seen[1],
               defects_new=sum(len(GT[i]) for i in test_new), **{f"{c}_new": int(v) for c, v in e.sum().items()},
               clean_images=len(test_new), clean_with_alarm=int((clean.false_alarm > 0).sum()), clean_alarms=int(clean.false_alarm.sum()),
               **m_new[2], train_min=round(train_min, 1), total_min=round((time.time() - t) / 60, 1),
               gpu=gpu, torch=torch.__version__, ultralytics=ultralytics.__version__)
    old = [pd.read_csv(SUMMARY)] if SUMMARY.exists() else []    # 이 줄까지 써져야 '끝난 실행'이 된다
    pd.concat(old + [pd.DataFrame([row])]).to_csv(SUMMARY, index=False)
    longest = max(longest, time.time() - t)
    print(f"결과 | {frac}% 시드 {seed} | 기준선 {thr} | 처음 보는 기판 recall {rec['recall_new']:.4f} precision {pre['precision_new']:.4f} mAP50 {m_new[0]:.4f} | {row['total_min']}분")

# %%
# ── 5. 요약 ─────────────────────────────────────────────────────────────
d = pd.read_csv(SUMMARY)
cols = ["threshold", "recall_new", "precision_new", "map50_new", "recall_all", "precision_all", "map50_all",
        "missed_new", "wrong_type_new", "false_alarm_new", "duplicate_new", "clean_with_alarm", "total_min"]
pd.set_option("display.width", 250)
print(d.sort_values(["frac", "seed"], ascending=[False, True])[["frac", "seed", "n_train"] + cols].to_string(index=False))
print("\n평균 (시드 수:", d.groupby("frac").size().to_dict(), ")"); print(d.groupby("frac")[cols].mean().round(4).to_string())
# README 4번 기준: 처음 보는 기판에서 평균이 1.0%p 이상 떨어지고, 시드 3개 모두 떨어져야 '나빠졌다'. 주 판정은 recall
for metric in ("recall_new", "precision_new", "map50_new"):
    p = d.pivot(index="seed", columns="frac", values=metric) * 100
    for f in (30, 10):
        if 100 in p and f in p and len(p[[100, f]].dropna()) == 3:
            drop = (p[100] - p[f]).dropna()
            verdict = "나빠졌다" if drop.mean() >= 1.0 and (drop > 0).all() else "이 실험으로는 구분이 안 된다"
            print(f"{metric:>13} 100% → {f}%: 평균 {drop.mean():.2f}%p 하락, 시드별 {drop.round(2).to_dict()} → {verdict}")
print(f"\n전체 {(time.time() - T0) / 3600:.2f}시간. Output 탭에서 logs 와 weights 를 확인하세요")
