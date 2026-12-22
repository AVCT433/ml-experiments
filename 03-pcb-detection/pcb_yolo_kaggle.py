"""03. 기판 불량 검출: 학습 사진을 줄이면 얼마나 나빠지나 (DeepPCB, YOLOv8s)
노트북(pcb_yolo_kaggle.ipynb)이 이 파일을 써 놓고 실행한다. 하는 일은 세 가지다.
  python pcb_yolo_kaggle.py launch      데이터를 받고, GPU마다 worker 를 하나씩 띄우고 지켜본다
  python pcb_yolo_kaggle.py worker 0    GPU 0번에서 남은 실행을 하나씩 가져와 학습하고 채점한다
  python pcb_yolo_kaggle.py summary     끝난 실행을 모아 표와 판정을 찍는다
학습 하나는 항상 GPU 하나만 쓴다. GPU 2개로 나눠 학습하면(DDP) 배치가 쪼개져 조건이 달라지기 때문이다.
"""
# ── 1. 설정 ─────────────────────────────────────────────────────────────
import csv, glob, gzip, hashlib, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
import pandas as pd

TEST_RUN = os.environ.get("PCB_TEST") == "1"   # 노트북 첫 칸에서 정한다. 사진 몇 장, 2에폭으로 끝까지 가 본다
FRACS  = [100, 10, 30]   # 학습 사진 비율(%). 30을 맨 뒤에 둬서, 시간이 모자라면 30% 조건부터 빠진다
SEEDS  = [42, 43, 44]
MODEL  = "yolov8s.pt"    # COCO로 미리 학습된 가중치에서 시작. 같은 데이터에 쓴 공개 결과가 있어 견줘 볼 수 있다
EPOCHS, BATCH, IMG = (2 if TEST_RUN else 50), 16, 640   # 그 공개 결과와 같은 값
LIMIT_H = 11             # Kaggle은 12시간에 끊긴다. 다음 실행이 이 시간을 넘길 것 같으면 시작하지 않고 끝낸다

WORK = Path("/kaggle/working"); LOG = WORK / ("logs_test" if TEST_RUN else "logs"); WTS = WORK / ("weights_test" if TEST_RUN else "weights")
BASE = Path("/tmp/pcb03"); RAW = BASE / "raw"; CLAIM = BASE / "claims"   # Output에 남지 않는 곳 (DeepPCB 사진을 다시 배포하지 않으려고)
SUMMARY = LOG / "summary.csv"
for d in (LOG, WTS, BASE): d.mkdir(parents=True, exist_ok=True)

def merge_rows():
    """실행마다 따로 남긴 row_*.csv 를 모아 summary.csv 를 만든다. worker 둘이 한 파일에 같이 쓰지 않으려는 것"""
    files = sorted(LOG.glob("row_*.csv"))
    if not files: return
    tmp = LOG / f".summary{os.getpid()}"; pd.concat([pd.read_csv(f) for f in files]).to_csv(tmp, index=False); os.replace(tmp, SUMMARY)

def all_runs():
    """100%와 10%를 시드마다 먼저 끝내고 30%는 마지막에. 이미 끝난 실행은 뺀다"""
    plan = [(f, s) for s in SEEDS for f in FRACS if f != 30] + [(30, s) for s in SEEDS if 30 in FRACS]
    return [(f, s) for f, s in plan if not (LOG / f"row_f{f}_s{s}.csv").exists()]

# ── 2. launch: worker 를 띄우고 지켜보기 ─────────────────────────────────
def launch():
    import torch
    n = torch.cuda.device_count()
    if n == 0 and not TEST_RUN: raise SystemExit("GPU가 꺼져 있어요. 오른쪽 패널 Accelerator를 GPU T4 x2 로 바꿔 주세요")
    n = n or 2                                                  # GPU가 없는 곳에서 시험할 때는 CPU로 두 개를 띄운다
    if not (RAW / "PCBData").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/tangsanli5201/DeepPCB.git", str(RAW)], check=True)
    for old in glob.glob(f"/kaggle/input/**/{LOG.name}/summary.csv", recursive=True):   # Add Input 으로 붙인 예전 Output
        src = Path(old).parent
        for f in [*src.glob("*.gz"), *src.glob("curve_*.csv")]: shutil.copy(f, LOG)
        for f in (src.parent / WTS.name).glob("*.pt"): shutil.copy(f, WTS)
        for _, row in pd.read_csv(old).iterrows(): row.to_frame().T.to_csv(LOG / f"row_f{row.frac}_s{row.seed}.csv", index=False)
    todo = all_runs()[:2] if TEST_RUN else all_runs()
    shutil.rmtree(CLAIM, ignore_errors=True); CLAIM.mkdir()
    print(f"GPU {n}개 | 남은 실행 {len(todo)}번: {todo}", flush=True)
    t0 = time.time(); ws = []
    for g in range(n):
        own = BASE / f"gpu{g}"; own.mkdir(exist_ok=True)        # 작업 폴더를 따로 줘서 데이터 목록, 캐시, 내려받는 파일이 안 겹친다
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "YOLO_CONFIG_DIR": str(own), "PYTHONUNBUFFERED": "1",
               "PCB_T0": str(t0), "PCB_NGPU": str(n), "PCB_TODO": str(todo)}
        log = LOG / f"gpu{g}.log"; log.write_text("")
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "worker", str(g)], cwd=own, env=env, stdout=open(log, "a"), stderr=subprocess.STDOUT)
        ws.append([g, p, log, 0, False])
    try:
        while not all(w[4] for w in ws):                        # 자세한 기록은 gpu0.log, gpu1.log 에 남기고 여기엔 중요한 줄만 옮긴다
            time.sleep(2)
            for w in ws:
                g, p, log, pos, over = w
                if over: continue
                code = p.poll()                                 # 끝났는지 먼저 보고 읽어야 마지막 줄을 안 놓친다
                text = log.read_text(errors="replace"); new = text[pos:] if code is not None else text[pos:text.rfind("\n") + 1]
                w[3] = pos + len(new)
                for l in new.replace("\r", "\n").split("\n"):
                    if l.startswith(("[시간]", "[진행]", "=====", "결과", "오류", "멈춤", "GPU:", "나눈", "학습 ")): print(f"[GPU {g}] {l}", flush=True)
                if code is not None:
                    w[4] = True
                    if code:
                        i = text.find("\n오류:"); why = text[i:i+3000] if i >= 0 else "\n".join(text.split("\n")[-25:])
                        print(f"\n[GPU {g}] 오류가 있었어요 (코드 {code}). 나머지 GPU는 계속 돌아요.\n{why}", flush=True)
    finally:
        for w in ws:
            if w[1].poll() is None: w[1].terminate()
    merge_rows(); left = [x for x in todo if x in all_runs()]
    print(f"\n걸린 시간 {(time.time()-t0)/3600:.2f}시간 | " + (f"못 끝낸 실행 {left}. 이 Output을 Add Input으로 붙이고 다시 돌리면 이어서 해요" if left else "모두 끝났어요"))

# ── 3. summary: 표와 판정 ───────────────────────────────────────────────
def summary():
    merge_rows()
    if not SUMMARY.exists(): print("끝난 실행이 없어요. 위 칸의 오류를 봐 주세요"); return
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

if __name__ == "__main__" and sys.argv[1] in ("launch", "summary"):
    {"launch": launch, "summary": summary}[sys.argv[1]](); sys.exit()

# ── 여기부터는 worker 만 실행한다 (GPU 하나에 하나씩) ───────────────────────
import numpy as np, torch, ultralytics
from ultralytics import YOLO, settings
settings.update({"sync": False, "wandb": False})                # 사용 기록 전송과 wandb 로그인 창을 끈다
GPU, N_GPU, T0, TODO = int(sys.argv[2]), int(os.environ["PCB_NGPU"]), float(os.environ["PCB_T0"]), eval(os.environ["PCB_TODO"])
TMP = BASE / f"gpu{GPU}"
dev = 0 if torch.cuda.is_available() else "cpu"                 # launch 가 GPU 하나만 보이게 해서 번호는 늘 0이다
N_LOAD = max(1, min(4, os.cpu_count() // N_GPU))                # 사진을 준비하는 일꾼 수. CPU를 GPU 수만큼 나눠 쓴다
gpu = torch.cuda.get_device_name(0) if dev == 0 else "cpu"
print("GPU:", gpu, "| torch", torch.__version__, "| ultralytics", ultralytics.__version__, "| 사진 준비 일꾼", N_LOAD)

# ── 4. 데이터 ────────────────────────────────────────────────────────────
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
             ).to_csv(TMP / "splits.csv", index=False)          # rank 가 90 이하면 10%, 270 이하면 30%에 들어간 사진
print("나눈 목록 확인 번호:", hashlib.md5((TMP / "splits.csv").read_bytes()).hexdigest()[:8])
os.replace(shutil.copy(TMP / "splits.csv", LOG / f".splits{GPU}"), LOG / "splits.csv")
if TEST_RUN: val_ids, test_new, test_seen = val_ids[:8], test_new[:8], test_seen[:8]
print(f"학습 {len(pool)} | val {len(val_ids)} | 시험 new {len(test_new)}, seen {len(test_seen)}")

# ── 5. 함수 ─────────────────────────────────────────────────────────────
def write_yaml(name, train_ids, test_ids):
    """YOLO에게 어떤 사진을 쓸지 알려 주는 파일을 만든다"""
    for part, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        (TMP / f"{name}_{part}.txt").write_text("\n".join(str(IMGS / f"{i}.jpg") for i in ids))
    y = TMP / f"{name}.yaml"
    y.write_text(f"train: {TMP}/{name}_train.txt\nval: {TMP}/{name}_val.txt\ntest: {TMP}/{name}_test.txt\nnames: {NAMES}\n")
    return str(y)

def train(frac, seed, rounds):
    n = round(len(pool) * frac / 100)
    ids = train_order[seed][:n]
    size = 32 if TEST_RUN else len(pool)
    epoch_ids = [ids[k % n] for k in range(size)]              # 1에폭을 항상 900장 분량으로 채운다
    ends = []
    def eta(tr):                                               # 2번째 에폭 시간으로 전체 시간을 어림한다 (1번째는 준비 때문에 느리다)
        ends.append(time.time()); e = len(ends)
        if e == 2:
            m = (ends[1] - ends[0]) * EPOCHS / 60
            print(f"\n[시간] 1에폭 {ends[1]-ends[0]:.0f}초 → 실행 1번 약 {m:.0f}분, GPU {N_GPU}개로 남은 {rounds}차례 모두 약 {m*rounds/60:.1f}시간 (채점 시간 별도)")
        if e % 10 == 0: print(f"\n[진행] {frac}% 시드 {seed}: {e}/{EPOCHS}에폭")
    model = YOLO(MODEL); model.add_callback("on_train_epoch_end", eta)
    model.train(data=write_yaml(f"f{frac}_s{seed}", epoch_ids, test_new), epochs=EPOCHS, batch=BATCH, imgsz=IMG, seed=seed,
                optimizer="AdamW", lr0=0.001, momentum=0.9, warmup_bias_lr=0.0,   # 자동 선택이 고르는 값을 고정해 적은 것
                val=False, save=False, plots=False,             # 중간 점수로 모델을 고르지 않는다. 항상 마지막 에폭을 쓴다
                device=dev, workers=N_LOAD, project=str(TMP / "runs"), name=f"f{frac}_s{seed}", exist_ok=True)
    return Path(model.trainer.last), Path(model.trainer.csv), n

def score(model, name, ids):
    """mAP(정답 상자를 얼마나 잘 찾았는지 0~1). Ultralytics 채점기를 그대로 쓴다"""
    b = model.val(data=write_yaml(f"eval_{name}", ids, ids), split="test", imgsz=IMG, batch=BATCH, rect=False, plots=False,
                  verbose=False, device=dev, workers=N_LOAD, project=str(TMP / "runs"), name="val", exist_ok=True).box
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

# ── 6. 실행 ─────────────────────────────────────────────────────────────
def run(frac, seed, rounds):
    t = time.time(); tag = f"f{frac}_s{seed}"
    last, curve, n = train(frac, seed, rounds)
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
    row_file = LOG / f"row_{tag}.csv"; pd.DataFrame([row]).to_csv(TMP / "row.csv", index=False)
    os.replace(shutil.copy(TMP / "row.csv", LOG / f".row_{tag}"), row_file); merge_rows()   # 이 파일까지 써져야 '끝난 실행'이 된다
    print(f"\n결과 | {frac}% 시드 {seed} | 기준선 {thr} | 처음 보는 기판 recall {rec['recall_new']:.4f} precision {pre['precision_new']:.4f} mAP50 {m_new[0]:.4f} | {row['total_min']}분")
    return time.time() - t

longest = failed = 0
for k, (frac, seed) in enumerate(TODO):
    if (time.time() - T0 + longest * 1.1) / 3600 > LIMIT_H: print("멈춤: 시간이 모자라 새 실행을 시작하지 않아요"); break
    try: (CLAIM / f"f{frac}_s{seed}").mkdir()                   # 폴더 만들기는 한쪽만 성공한다. 먼저 만든 쪽이 이 실행을 맡는다
    except FileExistsError: continue
    print(f"\n===== {k+1}/{len(TODO)} | 학습 사진 {frac}% | 시드 {seed} =====")
    try: longest = max(longest, run(frac, seed, -(-(len(TODO) - k) // N_GPU)))
    except Exception:                                           # 한 실행이 실패해도 기록을 남기고 다음 실행으로 간다
        failed += 1; print(f"\n오류: {frac}% 시드 {seed} 실패"); traceback.print_exc()
        torch.cuda.empty_cache()
sys.exit(1 if failed else 0)
