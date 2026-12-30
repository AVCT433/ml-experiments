"""08. 빠진 정답 표시를 채워 다시 학습하기: 모델 혼자 채운 라벨과 Claude가 사진을 보고 채운 라벨 (DsPCBSD+, RF-DETR Large)
노트북 두 개가 같은 파일을 쓴다. 환경 변수 DSP_PART 가 몇 번째 노트북인지 정한다.
  1) 반쪽 모델 둘을 학습해 서로 배우지 않은 사진을 예측하고, 표시가 빠진 것 같은 후보와 후보 사진 시트를 만든다
  2) 후보로 라벨을 두 가지로 채우고, 각각 시드 42, 43으로 학습해 07과 견준다
  python label_fill_kaggle.py launch     남은 학습을 모두 한다
  python label_fill_kaggle.py worker 0   GPU 0번에서 이번 단계의 남은 학습을 하나씩 맡는다
  python label_fill_kaggle.py report     1) 후보와 시트를 만든다  2) 표와 판정을 만든다. 끝으로 기록을 zip 하나로 묶는다
학습 하나는 항상 GPU 하나만 쓴다. 학습 설정과 채점은 07과 같다.
"""
# ── 1. 설정 ─────────────────────────────────────────────────────────────
import csv, gzip, hashlib, json, os, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np, pandas as pd

TEST_RUN = os.environ.get("DSP_TEST") == "1"     # 점검: 사진 몇 장으로 학습부터 결과 묶기까지 가 본다
PART     = int(os.environ.get("DSP_PART", 1))    # 1번 노트북인지 2번 노트북인지
STAGES   = {1: [["half_a_s42", "half_b_s42"]],   # 학습 사진을 반으로 나눠 따로 학습한다
            2: [["model_s42", "claude_s42"], ["model_s43", "claude_s43"]]}[PART]   # 시드 42를 먼저 끝낸다. 시드 42만으로도 표가 나온다
EPOCHS, IMG, N_HOLD, IOU = 10, 704, 400, 0.5     # 모두 07과 같다. N_HOLD: 학습에 쓰지 않고 기준선을 정하는 데만 쓰는 사진

# 후보: 배우지 않은 사진에서 모델이 불량이라고 했는데 정답 표시가 없는 곳. 두 라벨이 모두 이 목록에서 나온다 (규칙은 돌리기 전에 정함)
POOL_CONF = 0.25                                 # 이 확신도 이상인 예측만 후보로 삼는다
POOL_SKIP = {"hole_breakout"}                    # 얼마나 치우쳐야 불량인지 라벨 기준이 흐려서 뺀다
POOL_IOU, POOL_IN = 0.1, 0.3                     # 기존 정답과 IoU 0.1 미만이고, 작은 쪽 상자 넓이의 30% 미만만 겹칠 때만
POOL_MAX  = 1500                                 # 눈으로 다 보려고 정한 위쪽 끝. 더 많으면 확신도가 높은 것부터 이만큼만
# 채우기: model = 후보 중 확신도가 MODEL_CONF 이상인 것 전부 / claude = 후보 중 Claude가 사진을 보고 불량(missing)이라고 한 것 전부
MODEL_CONF = 0.35                                # hold 400장의 후보를 눈으로 본 판단에서, 07 모델의 확신도 0.35 이상이면 '빠진 표시'가 3분의 2쯤, '불량이 아님'은 3%쯤이었다
N_REAL, N_NORMAL = 40, 40                        # 시트에 몰래 섞는 진짜 정답과 멀쩡한 곳. 보는 눈이 믿을 만한지 확인한다

# 판정 기준 (돌리기 전에 정함)
MIN_GAIN  = 0.03                                 # 나머지 불량 recall 의 시드 평균이 3%p 이상 움직이고, 모든 시드가 같은 방향이고
MATCH     = 25                                   # 틀린 상자를 사진 100장당 25개로 맞춰도 같은 방향일 때만 '달라졌다'고 한다

LIMIT_H = 11                                     # Kaggle은 12시간에 끊긴다. 그 전에 저장하고 스스로 멈춘다
TRIES  = 3                                       # 학습 하나가 오류로 끊기면 저장된 에폭부터 이어서, 모두 3번까지
if TEST_RUN: STAGES, EPOCHS, N_HOLD, POOL_CONF, POOL_MAX, MODEL_CONF, N_REAL, N_NORMAL = STAGES[:1], 2, 12, 0.0, 10, 0.0, 3, 3

NAMES = ["short", "spur", "spurious_copper", "open", "mousebite", "hole_breakout", "scratch", "conductor_foreign", "base_foreign"]   # DsPCBSD+ 번호 0~8
N_IMG, N_BOX = {"train": 8208, "val": 2051}, {"train": 16184, "val": 4092}
VAL_PER_CLASS = [169, 929, 285, 338, 546, 608, 448, 423, 346]
RF = os.environ.get("DSP_RF", "RFDETRLarge")
ZIP_URL, ZIP_MD5 = "https://ndownloader.figshare.com/files/44069552", "508334b65bdaea7336f4c1b5d5a80a81"      # 공식 배포처 figshare, CC BY 4.0
MIRROR = "enisteper1/dataset-of-pcb-surface-defects-dspcbsd"                                                 # Kaggle에 올라온 같은 데이터 (CC BY 4.0)
WTS_URL, WTS_MD5 = "https://repo.roboflow.com/rfdetr/rf-detr-large-2026.pth", "5cb72153541cbcb9aa6efa26222acc75"   # COCO로 미리 학습된 공식 가중치
# 07의 결과 (같은 채점 코드로 다시 센 값). 앞에서부터 mAP50, 전체 recall, precision, 가운데 recall, 나머지 recall, 판단한 자리를 뺀 precision, FP를 맞춘 나머지 recall 두 가지
OLD = {42: {'recall': 0.78348, 'precision': 0.86206, 'recall_main': 0.88396, 'recall_side': 0.68251, 'precision_judged': 0.88932, 'n_judged': 114.0, 'side_match': 0.72317, 'side_match_raw': 0.68202, 'map50': 0.87065}, 43: {'recall': 0.80132, 'precision': 0.85346, 'recall_main': 0.89322, 'recall_side': 0.70897, 'precision_judged': 0.8843, 'n_judged': 134.0, 'side_match': 0.7364, 'side_match_raw': 0.69574, 'map50': 0.87132}}
OLD_CLS = {42: {'base_foreign': 0.6951, 'conductor_foreign': 0.5726, 'hole_breakout': 0.8886, 'mousebite': 0.5525, 'open': 0.7196, 'scratch': 0.619, 'short': 0.8594, 'spur': 0.6806, 'spurious_copper': 0.5567}, 43: {'base_foreign': 0.7317, 'conductor_foreign': 0.5769, 'hole_breakout': 0.9114, 'mousebite': 0.5992, 'open': 0.7103, 'scratch': 0.627, 'short': 0.875, 'spur': 0.7258, 'spurious_copper': 0.567}}

WORK = Path(os.environ.get("DSP_WORK", "/kaggle/working")); T = "_test" if TEST_RUN else ""
LOG, WTS, CKPT = WORK / f"logs{PART}{T}", WORK / f"weights{PART}{T}", WORK / f"ckpt{PART}{T}"        # 기록 / 다 배운 가중치 / 배우는 중간 저장 (끝나면 지운다)
BASE = Path(os.environ.get("DSP_BASE", "/tmp/dsp08")); DATA, CLAIM, PRE = BASE / f"data{PART}{T}", BASE / f"claims{T}", BASE / "pretrained"
INPUT = Path(os.environ.get("DSP_INPUT", "/kaggle/input"))
JUDGED = Path(__file__).resolve().parent / "judged.csv"                              # 07 모델이 의심한 곳을 사진으로 본 판단 (missing / unclear / not_defect)
REVIEWED = JUDGED.with_name("candidates_reviewed.csv")                               # 2번 노트북: 1번의 후보와 Claude의 판단
for d in (LOG, WTS, CKPT, BASE, PRE): d.mkdir(parents=True, exist_ok=True)
RUNS = [r for s in STAGES for r in s]
done = lambda r: (LOG / f"row_{r}.csv").exists()
left = lambda runs: [r for r in runs if not done(r)]
seed_of = lambda r: int(r.split("_s")[-1]); kind = lambda r: r.split("_s")[0]        # half_a, half_b, model, claude
def shout(text): print("\n" + "!" * 70 + f"\n{text}\n" + "!" * 70, flush=True)

# ── 2. 데이터: 받기, 확인하기, 나누기 (07과 같다) ─────────────────────────────────
def find_data(root):
    """images/train, images/val, labels/train, labels/val 이 있는 폴더를 찾는다. 몇 겹 안에 있어도 된다"""
    for d, sub, _ in os.walk(root, followlinks=True):
        if {"images", "labels"} <= set(sub) and all((Path(d) / a / b).is_dir() for a in ("images", "labels") for b in N_IMG): return Path(d)
        sub[:] = [s for s in sub if s not in ("images", "labels")]

def get_data():
    """붙여 둔 Input → 공식 배포처 → Kaggle 사본 순서로 찾는다"""
    got = find_data(INPUT) or find_data(BASE / "raw")
    if got: print("데이터: 이미 있는 것을 써요", got, flush=True); return got
    z = BASE / "DsPCBSD+.zip"; print("데이터: 공식 배포처(figshare)에서 받는 중 (123MB)", flush=True)
    r = subprocess.run(["curl", "-sSfL", "--retry", "3", "--connect-timeout", "30", "--max-time", "900", "-o", str(z), ZIP_URL], capture_output=True, text=True)
    if r.returncode == 0 and z.exists() and hashlib.md5(z.read_bytes()).hexdigest() == ZIP_MD5:
        with zipfile.ZipFile(z) as f: f.extractall(BASE / "raw", [n for n in f.namelist() if "Data_YOLO/" in n])
        z.unlink(); return find_data(BASE / "raw")
    print(f"공식 배포처에서 못 받아서 (코드 {r.returncode} {r.stderr.strip()[:200]}) Kaggle에 있는 사본을 받아요", flush=True)
    try:
        import kagglehub
        got = find_data(kagglehub.dataset_download(MIRROR))
        if got: return got
    except Exception as e: print("사본도 못 받았어요:", type(e).__name__, str(e)[:300], flush=True)
    raise SystemExit("오류: 데이터를 못 받았어요. 오른쪽 패널에서 Add Input → DsPCBSD 검색 → 'Dataset of PCB Surface Defects (DsPCBSD+)' (Enis Teper) 옆의 + 를 누르고 다시 돌려 주세요")

def read_split(root, part):
    """정답을 (종류, x1, y1, x2, y2) 픽셀로 읽는다. 사진 밖으로 나간 부분은 잘라 낸다"""
    from PIL import Image
    items = []
    for f in sorted((root / "images" / part).iterdir()):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"): continue
        W, H = Image.open(f).size; boxes = []
        lab = root / "labels" / part / f"{f.stem}.txt"
        for l in (lab.read_text().splitlines() if lab.exists() else []):
            if not l.strip(): continue
            c, x, y, w, h = map(float, l.split()[:5])
            x1, y1, x2, y2 = max(0, (x-w/2)*W), max(0, (y-h/2)*H), min(W, (x+w/2)*W), min(H, (y+h/2)*H)
            if x2 > x1 and y2 > y1: boxes.append([int(c), *(round(v, 2) for v in (x1, y1, x2, y2))])
        items.append(dict(image=f.stem, file=str(f), W=W, H=H, boxes=boxes))
    return items

def coco_json(items):
    ann = [dict(image_id=i, category_id=c, bbox=[x1, y1, round(x2-x1, 2), round(y2-y1, 2)], area=round((x2-x1)*(y2-y1), 2), iscrowd=0, segmentation=[])
           for i, x in enumerate(items) for c, x1, y1, x2, y2 in x["boxes"]]
    for k, a in enumerate(ann): a["id"] = k + 1
    return dict(info={}, licenses=[], images=[dict(id=i, file_name=f"{x['image']}.jpg", width=x["W"], height=x["H"]) for i, x in enumerate(items)],
                annotations=ann, categories=[dict(id=k, name=n, supercategory="defect") for k, n in enumerate(NAMES)])

def write_coco(name, train, hold):
    """RF-DETR이 읽는 모양: train 과 valid 폴더에 사진과 _annotations.coco.json"""
    for part, items in (("train", train), ("valid", hold)):
        d = DATA / name / part; d.mkdir(parents=True, exist_ok=True)
        for x in items:
            p = d / f"{x['image']}.jpg"
            if not p.exists():
                try: os.link(x["file"], p)
                except OSError: shutil.copy(x["file"], p)
        tmp = d / ".tmp"; tmp.write_text(json.dumps(coco_json(items))); os.replace(tmp, d / "_annotations.coco.json")

def prepare():
    if (DATA / "items.json").exists(): return
    raw = get_data(); full = {p: read_split(raw, p) for p in N_IMG}
    n = {p: (len(v), sum(len(x["boxes"]) for x in v)) for p, v in full.items()}; per = np.bincount([b[0] for x in full["val"] for b in x["boxes"]], minlength=9).tolist()
    print(f"받은 데이터: 학습 {n['train'][0]:,}장 불량 {n['train'][1]:,}개 | 시험 {n['val'][0]:,}장 불량 {n['val'][1]:,}개", flush=True)
    if os.environ.get("DSP_FAKE") != "1" and (n != {p: (N_IMG[p], N_BOX[p]) for p in N_IMG} or per != VAL_PER_CLASS):
        raise SystemExit(f"오류: 공식 데이터와 수가 달라요. 07과 견줄 수 없어서 멈춰요. 사진과 불량 {n}, 시험의 종류별 {per}")
    order = sorted(full["train"], key=lambda x: hashlib.md5(f"hold-{x['image']}".encode()).hexdigest())   # 07과 같은 순서라 같은 400장이 빠진다
    part = dict(hold=order[:N_HOLD], train=order[N_HOLD:], val=full["val"])
    cand = pd.read_csv(REVIEWED, dtype={"image": str}) if PART == 2 else None; seen = set(cand.image) if PART == 2 else ()
    if TEST_RUN: part["train"], part["val"] = sorted(part["train"], key=lambda x: x["image"] not in seen)[:32], part["val"][:16]
    for p, items in part.items():
        d = DATA / "images" / p; d.mkdir(parents=True, exist_ok=True)
        for x in items: shutil.copy(x["file"], d / f"{x['image']}.jpg"); x["file"] = str(d / f"{x['image']}.jpg")
    for k, x in enumerate(part["train"]): x["half"] = "ab"[k % 2]                                          # 해시로 섞인 순서에서 하나씩 번갈아
    if PART == 1:
        for h in "ab": write_coco(f"half_{h}", [x for x in part["train"] if x["half"] == h], part["hold"])
    else: fill(part, cand)
    big = sorted(part["train"], key=lambda x: -len(x["boxes"]))[:16]; write_coco("check", big, big[:4])     # 메모리 확인용: 불량이 가장 많은 사진 16장
    pd.DataFrame([dict(image=x["image"], part=p, half=x.get("half", ""), n_defects=len(x["boxes"])) for p, v in part.items() for x in v]).to_csv(LOG / "splits.csv", index=False)
    (DATA / "items.json").write_text(json.dumps(part))
    print("나눈 수 | " + " / ".join(f"{k} {len(part[p]):,}장 {sum(len(x['boxes']) for x in part[p]):,}개" for k, p in (("학습", "train"), ("기준선용", "hold"), ("시험", "val"))), flush=True)

def pretrained():
    f = PRE / WTS_URL.split("/")[-1]
    if not f.exists():
        subprocess.run(["curl", "-sSfL", "--retry", "3", "--connect-timeout", "30", "-o", f"{f}.part", WTS_URL], check=True); os.replace(f"{f}.part", f)
    if os.environ.get("DSP_FAKE") != "1" and hashlib.md5(f.read_bytes()).hexdigest() != WTS_MD5: f.unlink(); raise SystemExit("오류: 가중치 파일이 공식 파일과 달라요. 다시 돌려 주세요")
    return str(f)

# ── 3. 라벨 채우기 ─────────────────────────────────────────────────────────
def overlap(a, B):
    """상자 a와 상자들 B: (IoU, 겹친 넓이 ÷ 작은 쪽 넓이)"""
    B = np.asarray(B, float).reshape(-1, 4); a = np.asarray(a, float)
    inter = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None) * np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    s, S = max((a[2]-a[0]) * (a[3]-a[1]), 1e-6), np.maximum((B[:, 2]-B[:, 0]) * (B[:, 3]-B[:, 1]), 1e-6); return inter / (s + S - inter), inter / np.minimum(s, S)

def candidates(items, rows):
    """규칙에 맞는 예측만 고른다. 확신도가 높은 것부터 보고, 이미 고른 것과 겹치면 버린다. [사진, 종류, 확신도, 상자]"""
    by, out = group(rows, POOL_CONF), []
    for x in items:
        used = []
        for c, p, *b in sorted(by.get(x["image"], []), key=lambda r: -r[1]):
            if NAMES[c] in POOL_SKIP: continue
            if x["boxes"]:
                u, v = overlap(b, [g[1:] for g in x["boxes"]])
                if u.max() >= POOL_IOU or v.max() >= POOL_IN: continue
            if used:
                u, v = overlap(b, used)
                if u.max() >= POOL_IOU or v.max() >= POOL_IN: continue
            used.append(b); out.append([x["image"], c, p, *b])
    return sorted(out, key=lambda r: (-r[2], r[0]))

def read_preds(run, part):
    d = pd.read_csv(LOG / f"preds_{run}.csv.gz", dtype={"image": str}); return [tuple(r) for r in d[d.part == part].drop(columns="part").itertuples(index=False)]

def fill(part, cand):
    """후보로 라벨을 두 가지로 채운다. 원래 정답은 고치거나 지우지 않고 더하기만 한다"""
    names = {x["image"] for x in part["train"]}; assert TEST_RUN or set(cand.image) <= names, "후보가 학습 사진이 아닌 곳에 있어요"
    assert set(cand.verdict) <= {"missing", "unclear", "not_defect"}, set(cand.verdict); cand = cand[cand.image.isin(names)]
    for arm, use in (("model", cand[cand.conf >= MODEL_CONF]), ("claude", cand[cand.verdict == "missing"])):
        add = {}
        for r in use.itertuples(): add.setdefault(r.image, []).append([NAMES.index(r.cls), r.x1, r.y1, r.x2, r.y2])
        filled = [{**x, "boxes": x["boxes"] + add.get(x["image"], [])} for x in part["train"]]; old, new = (sum(len(x["boxes"]) for x in v) for v in (part["train"], filled)); assert new == old + len(use)
        write_coco(arm, filled, part["hold"]); use.to_csv(LOG / f"filled_{arm}.csv", index=False)
        print(f"채움 | {arm}: 원래 정답 {old:,}개에 {len(use):,}개를 더했어요 (사진 {len(add):,}장, {len(use)/old*100:.1f}%) | 판단별 {use.verdict.value_counts().to_dict()}", flush=True)

# ── 4. launch: 단계마다 worker 를 띄우고 지켜보기 ──────────────────────────────
def take_old():
    """Add Input 으로 붙인 예전 Output에서 끝난 학습과, 배우다 만 학습의 중간 저장을 가져온다"""
    before, mid = len(left(RUNS)), 0
    for d, sub, files in os.walk(INPUT, followlinks=True):
        sub[:] = [s for s in sub if s not in ("images", "labels")]; d = Path(d)
        if d.name == LOG.name:
            for r in left(RUNS):
                if f"row_{r}.csv" not in files: continue
                for f in files:
                    if r in f and not f.startswith("row_"): shutil.copy(d / f, LOG / f)
                for f in (d.parent / WTS.name).glob(f"{r}.*"): shutil.copy(f, WTS / f.name)
                shutil.copy(d / f"row_{r}.csv", LOG)
        if d.name == CKPT.name:
            for r in RUNS:
                if (d / r).is_dir() and not (CKPT / r).exists() and not done(r): shutil.copytree(d / r, CKPT / r); mid += 1
    if before - len(left(RUNS)) or mid: print(f"이어받기 | 끝난 학습 {before - len(left(RUNS))}번, 배우다 만 학습 {mid}번을 가져왔어요", flush=True)

def stage(k, n, t0):
    """k번째 단계의 학습을 GPU n개에 나눠 맡기고 다 끝날 때까지 지켜본다"""
    runs = STAGES[k]; todo = left(runs); print(f"\n{'='*20} {k+1}단계 | 남은 학습 {todo} {'='*20}", flush=True)
    if not todo: return
    shutil.rmtree(CLAIM, ignore_errors=True); CLAIM.mkdir(parents=True); tries = {}
    def start(g):
        own = BASE / f"gpu{g}"; own.mkdir(exist_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONUNBUFFERED": "1", "DSP_T0": str(t0), "DSP_NGPU": str(n), "DSP_STAGE": str(k), "MPLBACKEND": "Agg",
               "PYTORCH_ALLOC_CONF": "expandable_segments:True", "WANDB_MODE": "disabled", "NO_ALBUMENTATIONS_UPDATE": "1"}
        return subprocess.Popen([sys.executable, os.path.abspath(__file__), "worker", str(g)], cwd=own, env=env, stdout=open(LOG / f"gpu{g}.log", "a"), stderr=subprocess.STDOUT)
    for g in range(n): (LOG / f"gpu{g}.log").touch()
    ws = [dict(g=g, pos=(LOG / f"gpu{g}.log").stat().st_size, p=start(g), over=False) for g in range(n)]
    show = ("=====", "결과", "오류", "멈춤", "GPU:", "확인", "주의", "이어서", "[진행]", "[시간]")
    try:
        while not all(w["over"] for w in ws):                            # 자세한 기록은 gpu0.log, gpu1.log 에 남기고 여기엔 중요한 줄만 옮긴다
            time.sleep(2)
            for w in ws:
                if w["over"]: continue
                g, code = w["g"], w["p"].poll()                          # 끝났는지 먼저 보고 읽어야 마지막 줄을 안 놓친다
                with open(LOG / f"gpu{g}.log", "rb") as f: f.seek(w["pos"]); new = f.read()
                if code is None: new = new[:new.rfind(b"\n") + 1]
                w["pos"] += len(new)
                for l in new.decode(errors="replace").replace("\r", "\n").split("\n"):
                    if l.startswith(show): print(f"[GPU {g}] {l}", flush=True)
                if code is None: continue
                if code in (0, 7): w["over"] = True; continue            # 0: 할 일이 없다 / 7: 시간이 다 되어 저장하고 멈췄다
                tail = (LOG / f"gpu{g}.log").read_text(errors="replace")[-6000:].split("\n")[-15:]
                shout(f"[GPU {g}] 오류가 있었어요 (코드 {code}). 다른 GPU는 계속 돌아요\n" + "\n".join(tail))
                mine = [r for r in runs if (CLAIM / r / f"gpu{g}").exists() and not done(r)]   # 이 GPU가 맡았다가 못 끝낸 학습
                for r in mine:
                    tries[r] = tries.get(r, 1) + 1
                    if tries[r] <= TRIES: shutil.rmtree(CLAIM / r); print(f"[GPU {g}] {r}: 저장된 데부터 다시 해 봐요 ({tries[r]}/{TRIES}번째)", flush=True)
                    else: print(f"[GPU {g}] {r}: {TRIES}번 실패해서 건너뛰어요", flush=True)
                if mine: w["p"] = start(g)
                else: w["over"] = True                                   # 학습을 맡기도 전에 죽었다. 다시 띄워도 같다
    finally:
        for w in ws:
            if w["p"].poll() is None: w["p"].terminate()

def launch():
    import torch
    n = torch.cuda.device_count(); t0 = time.time()
    if n == 0 and os.environ.get("DSP_FAKE") != "1": raise SystemExit("GPU가 꺼져 있어요. 오른쪽 패널 Accelerator를 GPU T4 x2 로 바꿔 주세요")
    if n == 1: print("주의: GPU가 1개예요. T4 x2 로 바꾸면 두 배쯤 빨라요", flush=True)
    n = n or int(os.environ.get("DSP_NGPU", 1)); assert JUDGED.exists(), "judged.csv 가 없어요. 위 칸부터 차례로 돌려 주세요"
    take_old(); prepare(); print(f"GPU {n}개 | 남은 학습 {left(RUNS)}", flush=True)
    if left(RUNS): pretrained()
    for k in range(len(STAGES)):
        stage(k, n, t0)
        if (time.time() - t0) / 3600 > LIMIT_H: break
    spent = f"걸린 시간 {(time.time()-t0)/3600:.2f}시간"
    if left(RUNS): shout(f"{spent} | 못 끝낸 학습: {left(RUNS)}\n이 Output을 Add Input으로 붙이고 다시 돌리면, 끝난 것은 건너뛰고 배우다 만 것은 이어서 해요"); sys.exit(1)
    print(f"\n{spent} | 모두 끝났어요")

# ── 5. 학습 (07의 RF-DETR과 같다) ───────────────────────────────────────────
class Clock:
    """에폭이 끝날 때마다 부른다. 남은 시간을 알려 주고, 12시간 제한에 걸리겠으면 저장된 상태로 멈춘다"""
    def __init__(self, name, total, first): self.name, self.total, self.first, self.ends = name, total, first, [time.time()]
    def tick(self, epoch, note=""):
        self.ends.append(time.time()); n = len(self.ends) - 1; one = max(self.ends[-1] - self.ends[-2], 0.1); rest = self.total - epoch
        if n == min(2, self.total - self.first): print(f"\n[시간] {self.name}: 1에폭 {one/60:.1f}분 → 남은 {rest}에폭 약 {one*rest/3600:.1f}시간", flush=True)
        if epoch % max(1, self.total // 10) == 0: print(f"\n[진행] {self.name}: {epoch}/{self.total}에폭 {note}", flush=True)
        if rest and (time.time() - float(os.environ["DSP_T0"]) + one * 1.2) / 3600 > LIMIT_H:
            print(f"\n멈춤: 시간이 다 되어 {self.name}을 {epoch}에폭까지 저장하고 멈춰요", flush=True); os._exit(7)
        if os.environ.get("DSP_KILL_AT") == f"{self.name}:{epoch}" and not (BASE / "killed").exists(): (BASE / "killed").touch(); os._exit(9)   # 시험용: 배우다가 죽었을 때 이어지는지 본다

def loaders(): return max(1, (os.cpu_count() or 2) // int(os.environ.get("DSP_NGPU", 1)))   # 사진을 준비하는 일꾼 수
def rf_size(): return int(os.environ.get("DSP_SMALL") or IMG)

def saved_epoch(f):
    """중간 저장에 적힌 에폭 번호. 쓰다가 끊겨 깨진 파일이면 지우고 처음부터 한다"""
    import torch
    if not f.exists(): return None
    try: return int(torch.load(f, map_location="cpu", weights_only=False)["epoch"])
    except Exception as e: print(f"주의: 중간 저장이 깨져서 처음부터 다시 해요 ({type(e).__name__})", flush=True); f.unlink(); return None

def train(seed, out, data, epochs, batch, clock=None, resolution=None, multi_scale=True):
    """rfdetr 그대로. 끝나면 마지막 에폭의 EMA 가중치(last_ema.pth)를 쓴다"""
    import rfdetr.training as TR
    from pytorch_lightning.callbacks import Callback
    import rfdetr
    final, last = out / "last_ema.pth", out / "last.ckpt"
    if final.exists(): return final                                      # 다 배우고 채점하다 죽은 경우
    at = saved_epoch(last)
    if at is not None:
        at += 1
        print(f"이어서: {clock.name if clock else ''} {at}에폭까지 저장돼 있어요", flush=True)
        if clock: clock.first = at
    class Watch(Callback):
        def on_train_epoch_start(self, trainer, module):                 # last.ckpt 는 에폭이 끝난 뒤 써진다. 다음 에폭이 시작할 때는 이미 있다
            if clock and trainer.current_epoch > clock.first: clock.tick(trainer.current_epoch, f"| 기준선용 사진 mAP50 {float(trainer.callback_metrics.get('val/mAP_50', 0))*100:.1f}")
    plain = getattr(TR, "_plain_build_trainer", None) or TR.build_trainer; TR._plain_build_trainer = plain
    TR.build_trainer = lambda *a, **k: plain(*a, **{**k, "extra_callbacks": [*k.get("extra_callbacks", ()), Watch()]})
    m = getattr(rfdetr, RF)(pretrain_weights=pretrained(), num_classes=len(NAMES), resolution=rf_size())
    m.train(dataset_dir=str(DATA / data), dataset_file="roboflow", output_dir=str(out), epochs=epochs, batch_size=batch, grad_accum_steps=16 // batch, seed=seed, lr=1e-4, lr_encoder=1.5e-4, lr_scheduler="cosine",
            multi_scale=multi_scale, augmentation_backend="torchvision", num_workers=loaders(), class_names=NAMES, tensorboard=False, run_test=False, progress_bar=None, checkpoint_interval=10**6,
            resume=str(last) if at is not None else None, **({"resolution": resolution} if resolution else {}))
    return final

def predict(weights, items, batch=8):
    """사진마다 (사진, 종류, 확신도, 상자)를 모은다. 나중에 기준선을 바꿔 볼 수 있게 확신도 0.001부터 다 남긴다"""
    import rfdetr
    rows, files = [], [x["file"] for x in items]
    net = getattr(rfdetr, RF)(pretrain_weights=str(weights), num_classes=len(NAMES), resolution=rf_size())
    def run(f):
        out = net.predict(f, threshold=0.001); return [(d.xyxy, d.class_id, d.confidence) for d in (out if isinstance(out, list) else [out])]
    for a in range(0, len(files), batch):
        for x, (box, cls, conf) in zip(items[a:a+batch], run(files[a:a+batch])):
            for b, c, p in zip(box, cls, conf):
                if not 0 <= int(c) < len(NAMES): continue
                x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(x["W"], b[2]), min(x["H"], b[3])
                if x2 > x1 and y2 > y1: rows.append((x["image"], int(c), round(float(p), 5), *(round(float(v), 2) for v in (x1, y1, x2, y2))))
    return rows

# ── 6. 채점 (07과 같은 코드에 '가운데 불량'과 '나머지 불량' 나누기를 더했다) ─────────────────────────
def iou(a, b):
    """상자 하나 a와 상자 여러 개 b가 겹친 정도 (0~1)"""
    b = np.asarray(b, float).reshape(-1, 4); w = np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]); h = np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1]) - inter)

def sort_out(gt, preds):
    """사진 한 장에서 정답과 예측을 짝짓는다. gt: (종류, 상자), preds: (종류, 확신도, 상자). 돌려주는 것: 예측마다의 이름, 정답마다의 (이름, 짝이 된 예측)"""
    order = sorted(range(len(preds)), key=lambda k: -preds[k][1]); said, found = [None] * len(preds), [("missed", None)] * len(gt)
    def best(p, ok):                                                     # 아직 짝이 없는 정답 중 가장 많이 겹치는 것
        c = [g for g in range(len(gt)) if found[g][0] == "missed" and ok(gt[g][0])]
        if not c: return None
        v = iou(p[2:], [gt[g][1:] for g in c]); return c[int(v.argmax())] if v.max() >= IOU else None
    for k in order:                                                      # 1) 자리와 종류가 다 맞으면 hit
        g = best(preds[k], lambda c: c == preds[k][0])
        if g is not None: said[k] = "hit"; found[g] = ("hit", k)
    for k in order:                                                      # 2) 남은 예측: 자리만 맞음 / 이미 짝이 있는 불량에 또 / 불량에 걸치지만 상자가 어긋남 / 불량이 없는 곳
        if said[k]: continue
        g = best(preds[k], lambda c: True)
        if g is not None: said[k] = "wrong_type"; found[g] = ("wrong_type", k)
        else:
            v = iou(preds[k][2:], [t[1:] for t in gt]).max() if len(gt) else 0
            said[k] = "duplicate" if v >= IOU else "bad_box" if v >= 0.1 else "false_alarm"
    return said, found

def group(rows, conf=0.0):
    by = {}
    for i, c, p, *x in rows:
        if p >= conf: by.setdefault(i, []).append((c, p, *x))
    return by

def curve(items, rows):
    """기준선을 0.01부터 0.99까지 옮기며 recall, precision, 틀린 상자 수를 센다. 확신도 순서로 짝짓기 때문에 한 번만 짝지으면 된다"""
    by, P, H = group(rows, 0.01), [], []
    for x in items:
        ps = sorted(by.get(x["image"], []), key=lambda p: -p[1]); free = list(range(len(x["boxes"])))
        for p in ps:
            c = [g for g in free if x["boxes"][g][0] == p[0]]; v = iou(p[2:], [x["boxes"][g][1:] for g in c]) if c else np.zeros(1); ok = v.max() >= IOU
            if ok: free.remove(c[int(v.argmax())])
            P.append(p[1]); H.append(ok)
    P, H, n = np.array(P), np.array(H, bool), sum(len(x["boxes"]) for x in items); out = []
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        k = P >= t if len(P) else np.zeros(0, bool); hit, all_ = int(H[k].sum()), int(k.sum()); r, q = hit / n, hit / max(all_, 1)
        out.append(dict(threshold=t, recall=r, precision=q, f1=2*r*q/max(r+q, 1e-9), wrong_per_100=(all_ - hit) / len(items) * 100))
    return pd.DataFrame(out)

def coco_map(items, rows):
    """mAP: 표준 채점기 pycocotools. 두 모델을 똑같은 코드로 채점한다"""
    import contextlib, io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids = {x["image"]: i for i, x in enumerate(items)}; res = [dict(image_id=ids[i], category_id=c, bbox=[x1, y1, x2-x1, y2-y1], score=p) for i, c, p, x1, y1, x2, y2 in rows if i in ids]
    if not res: return 0.0, 0.0, [float("nan")] * len(NAMES), 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(); gt.dataset = coco_json(items); gt.createIndex(); e = COCOeval(gt, gt.loadRes(res), "bbox"); e.evaluate(); e.accumulate(); e.summarize()
    p = e.eval["precision"][0, :, :, 0, 2]                               # IoU 0.5, 종류별
    return float(e.stats[1]), float(e.stats[0]), [float(p[:, k].mean()) if (p[:, k] > -1).any() else float("nan") for k in range(p.shape[1])], float(e.stats[3])

# 세는 방법이 맞는지 작은 예로 확인: 맞음, 종류 틀림, 놓침, 빈 곳, 중복, 상자 어긋남이 하나씩
_g = [(0, 0, 0, 10, 10), (1, 50, 50, 60, 60), (2, 90, 90, 99, 99)]
_p = [(0, .9, 0, 0, 10, 10), (0, .8, 1, 0, 10, 10), (3, .7, 50, 50, 60, 60), (4, .6, 200, 200, 210, 210), (2, .5, 95, 90, 108, 99)]
assert sort_out(_g, _p) == (["hit", "duplicate", "wrong_type", "false_alarm", "bad_box"], [("hit", 0), ("wrong_type", 2), ("missed", None)])

def is_oom(e): return "out of memory" in str(e).lower()

def grade(run, parts, rows, extra):
    """기준선은 hold 에서 F1이 가장 높은 확신도. 그 값을 시험 사진에 그대로 쓴다. 반쪽 모델은 hold 로만 채점한다"""
    with gzip.open(LOG / f"preds_{run}.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["part", "image", "cls", "conf", "x1", "y1", "x2", "y2"])
        for p, r in rows.items(): w.writerows([p, *x] for x in r)
    c_hold = curve(parts["hold"], rows["hold"]); best = c_hold.f1.idxmax(); thr = float(c_hold.threshold[best]); hold50 = coco_map(parts["hold"], rows["hold"])[0]
    row = dict(run=run, kind=kind(run), seed=seed_of(run), threshold=thr, hold_map50=hold50, hold_recall=c_hold.recall[best], hold_precision=c_hold.precision[best])
    if "val" in rows:
        val = parts["val"]; curve(val, rows["val"]).round(5).to_csv(LOG / f"threshold_{run}.csv", index=False)
        m50, m5095, ap, small = coco_map(val, rows["val"]); D, P = measure(val, rows["val"]); D.to_csv(LOG / f"defects_{run}.csv", index=False)
        by, images = group(rows["val"], thr), []
        for x in val:
            said, found = sort_out(x["boxes"], by.get(x["image"], []))
            images.append(dict(image=x["image"], n_defects=len(x["boxes"]), **{h: said.count(h) for h in ("hit", "wrong_type", "bad_box", "false_alarm", "duplicate")}, missed=sum(h == "missed" for h, _ in found)))
        I = pd.DataFrame(images); I.to_csv(LOG / f"images_{run}.csv", index=False)
        row.update(map50=m50, map50_95=m5095, map_small=small, **score(D, P, thr, len(val)), **I[["hit", "wrong_type", "missed", "bad_box", "false_alarm", "duplicate"]].sum().astype(int).to_dict(),
                   **{f"ap50_{n}": ap[k] for k, n in enumerate(NAMES)}, n_defects=len(D), n_images=len(val))
    row = {k: round(float(v), 5) if isinstance(v, (float, np.floating)) else v for k, v in {**row, **extra}.items()}
    tmp = LOG / f".row_{run}"; pd.DataFrame([row]).to_csv(tmp, index=False); os.replace(tmp, LOG / f"row_{run}.csv")   # 이 파일까지 써져야 '끝난 학습'이 된다
    return row

def main_defect(x):
    """가운데 불량: 사진 한가운데에 가장 가까운 정답. 그 하나를 뺀 전부가 나머지 불량이다"""
    return int(np.argmin([np.hypot((b[1]+b[3]-x["W"]) / 2, (b[2]+b[4]-x["H"]) / 2) for b in x["boxes"]]))

def measure(items, rows):
    """불량마다 (가운데 불량인가, 맞게 찾은 상자의 확신도), 예측마다 (맞았나, 사진으로 보니 빠진 표시나 애매한 곳이었나)"""
    j = pd.read_csv(JUDGED, dtype={"image": str}); j = {i: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for i, g in j[(j.part == "val") & (j.verdict != "not_defect")].groupby("image")}
    by, D, P = group(rows, 0.01), [], []
    for x in items:
        if not x["boxes"]: main = -1
        else: main = main_defect(x)
        free, got = list(range(len(x["boxes"]))), [0.0] * len(x["boxes"])
        for p in sorted(by.get(x["image"], []), key=lambda p: -p[1]):
            c = [g for g in free if x["boxes"][g][0] == p[0]]; v = iou(p[2:], [x["boxes"][g][1:] for g in c]) if c else np.zeros(1); ok = bool(v.max() >= IOU)
            if ok: g = c[int(v.argmax())]; free.remove(g); got[g] = p[1]
            P.append((p[1], ok, not ok and x["image"] in j and bool(iou(p[2:], j[x["image"]]).max() >= IOU)))
        D += [dict(image=x["image"], cls=NAMES[b[0]], x1=b[1], y1=b[2], x2=b[3], y2=b[4], main=g == main, conf=got[g]) for g, b in enumerate(x["boxes"])]
    return pd.DataFrame(D), pd.DataFrame(P, columns=["conf", "hit", "judged"])

def score(D, P, thr, n):
    """기준선에서의 recall 과 precision, 그리고 틀린 상자 수를 07과 비슷한 수준(100장당 MATCH개)으로 맞췄을 때의 나머지 recall"""
    side, ok, k = D[~D.main], D.conf >= thr, P[P.conf >= thr]; out = dict(recall=ok.mean(), precision=k.hit.mean(), recall_main=ok[D.main].mean(), recall_side=ok[~D.main].mean(),
        precision_judged=k.hit.sum() / max(1, len(k) - k.judged.sum()), n_judged=int(k.judged.sum()))
    for name, wrong in (("side_match", ~P.hit & ~P.judged), ("side_match_raw", ~P.hit)):                     # 앞: 빠진 표시나 애매한 곳으로 본 자리는 틀린 상자로 세지 않는다 / 뒤: 원래 정답 그대로
        c = np.sort(P.conf[wrong])[::-1]; m = int(MATCH * n / 100); t = c[m] if len(c) > m else 0.0; out[name] = (side.conf > t).mean()
    return out

# ── 7. worker ───────────────────────────────────────────────────────────
def check(parts):
    """진짜 크기로 학습 1에폭, 저장, 예측까지 거쳐 본다. 학습 중에 나오는 가장 큰 크기(864)로 한다. 메모리가 모자라면 배치를 반으로 줄인다"""
    import torch
    note = PRE / "checked.json"
    if note.exists(): return json.loads(note.read_text())["batch"]
    for batch in (4, 2, 1):
        out = Path.cwd() / f"check_{batch}"; shutil.rmtree(out, ignore_errors=True); t = time.time()
        if torch.cuda.is_available(): torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            w = train(0, out, "check", 1, batch, resolution=rf_size() + 160 if not os.environ.get("DSP_SMALL") else None, multi_scale=False); rows = predict(w, parts["hold"][:8]); bad = [r for r in rows if not np.isfinite(r[2:]).all()]
            if not Path(w).exists() or not rows or bad: raise RuntimeError(f"예측이 이상해요 (상자 {len(rows)}개, 숫자가 아닌 것 {len(bad)}개)")
            gb = f" | GPU 메모리 최대 {torch.cuda.max_memory_reserved()/2**30:.1f}GB" if torch.cuda.is_available() else ""
            print(f"\n확인 | 진짜 크기로 학습부터 예측까지 됨 | 배치 {batch} | {time.time()-t:.0f}초{gb}", flush=True)
            note.write_text(json.dumps(dict(batch=batch))); shutil.rmtree(out, ignore_errors=True); return batch
        except Exception as e:
            if not is_oom(e): raise
            traceback.print_exc()
        print(f"\n주의: 배치 {batch}은 GPU 메모리가 모자라서 반으로 줄여요", flush=True)
    raise RuntimeError("이 GPU 메모리에 안 들어가요")

def worker(g):
    import torch
    from importlib.metadata import version
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    ver = dict(gpu=gpu, torch=torch.__version__, rfdetr=version("rfdetr")); print("GPU:", " | ".join(f"{k} {v}" for k, v in ver.items()), "| 사진 준비 일꾼", loaders(), flush=True)
    parts = json.loads((DATA / "items.json").read_text())
    for run in STAGES[int(os.environ["DSP_STAGE"])]:
        if done(run): continue
        k, seed = kind(run), seed_of(run); used = (time.time() - float(os.environ["DSP_T0"])) / 3600
        took = [float(pd.read_csv(f).total_min[0]) / 60 * (2 if "half" in f.name else 1) for f in LOG.glob("row_*.csv")]
        if took and not (CKPT / run).exists() and used + max(took) * 1.1 > LIMIT_H: print(f"멈춤: 시간이 모자라 {run}을 시작하지 않아요", flush=True); continue
        try: (CLAIM / run).mkdir()                                       # 폴더 만들기는 한쪽만 성공한다. 먼저 만든 쪽이 이 학습을 맡는다
        except FileExistsError: continue
        (CLAIM / run / f"gpu{g}").touch(); print(f"\n===== {run} =====", flush=True); t = time.time(); out = CKPT / run; half = PRE / f"smaller_{run}"
        try:
            batch = check(parts)
            if half.exists(): batch = max(1, batch // 2)
            w = train(seed, out, k, EPOCHS, batch, clock=Clock(run, EPOCHS, 0)); keep = WTS / f"{run}{Path(w).suffix}"; shutil.copy(w, keep)
            if (out / "metrics.csv").exists(): shutil.copy(out / "metrics.csv", LOG / f"curve_{run}.csv")
            train_min = (time.time() - t) / 60; print(f"\n[진행] {run}: 학습 끝, 예측하고 채점하는 중", flush=True)
            other = [x for x in parts["train"] if k in ("half_a", "half_b") and x["half"] != k[-1]]          # 반쪽 모델은 자기가 배우지 않은 반을 예측한다
            rows = dict(hold=predict(str(keep), parts["hold"]), **(dict(other=predict(str(keep), other)) if other else dict(val=predict(str(keep), parts["val"]))))
            r = grade(run, parts, rows, dict(epochs=EPOCHS, batch=batch, img=IMG, train_min=round(train_min, 1), total_min=round((time.time() - t) / 60, 1), **ver))
            print(f"\n결과 | {run} | " + (f"hold mAP50 {r['hold_map50']*100:.1f}" if other else f"mAP50 {r['map50']*100:.1f} | 기준선 {r['threshold']:.2f}에서 나머지 recall {r['recall_side']*100:.1f}, 가운데 recall {r['recall_main']*100:.1f}, precision {r['precision']*100:.1f}") + f" | {r['total_min']:.0f}분", flush=True)
            shutil.rmtree(out, ignore_errors=True)
        except Exception as e:                                           # CUDA 오류 뒤에는 이 프로세스에서 GPU를 못 쓴다. 바로 끝내면 launch 가 새로 띄운다
            if is_oom(e): half.touch()
            print(f"\n오류: {run} 실패. {type(e).__name__}: {str(e)[:300]}"); traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(3)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

# ── 8. 1번 노트북의 끝: 후보 목록과 사진 시트 ────────────────────────────────────
TILE, GAP, PER = 216, 10, 12                                             # 사진 한 칸의 크기, 사이, 시트 한 장에 담는 곳
def make_candidates():
    parts = json.loads((DATA / "items.json").read_text()); V = {x["image"]: x for x in parts["train"]}; P = {}; new = []
    for run, other in (("half_a_s42", "b"), ("half_b_s42", "a")):
        rows = read_preds(run, "other"); P.update(group(rows, 0.05)); new += candidates([x for x in parts["train"] if x["half"] == other], rows)
    new.sort(key=lambda r: (-r[2], r[0])); n = len(new); new = new[:POOL_MAX]
    print(f"후보 {n:,}곳" + (f" 중 확신도가 높은 {POOL_MAX:,}곳만 남겼어요 (남은 것 중 가장 낮은 확신도 {new[-1][2]:.2f})" if n > POOL_MAX else ""), f"| 그중 확신도 {MODEL_CONF} 이상 {sum(r[2] >= MODEL_CONF for r in new):,}곳")
    if not new: raise SystemExit("오류: 후보가 하나도 없어요")
    rng = np.random.default_rng(0); spots = [dict(kind="candidate", image=i, cls=NAMES[c], conf=p, box=b) for i, c, p, *b in new]
    labels = [(x["image"], k) for x in parts["train"] for k, b in enumerate(x["boxes"]) if len(x["boxes"]) > 1 and k != main_defect(x) and NAMES[b[0]] not in POOL_SKIP]
    for k in rng.permutation(len(labels))[:N_REAL]: i, m = labels[k]; c, *b = V[i]["boxes"][m]; spots.append(dict(kind="real", image=i, cls=NAMES[c], conf="", box=b, hide=m))   # 나머지 불량 중에서 고르고, 정답이라는 표시는 감춘다
    tries = 0
    while sum(s["kind"] == "normal" for s in spots) < N_NORMAL and tries < 5000:                             # 멀쩡한 곳: 후보와 같은 크기의 상자를 정답과도, 확신도 0.05 이상인 예측과도 겹치지 않게
        tries += 1; like = new[rng.integers(len(new))]; x = parts["train"][rng.integers(len(parts["train"]))]; w, h = like[5] - like[3], like[6] - like[4]
        if w >= x["W"] or h >= x["H"]: continue
        a, b = rng.uniform(0, x["W"] - w), rng.uniform(0, x["H"] - h); q = [round(v, 2) for v in (a, b, a + w, b + h)]; near = [g[1:] for g in x["boxes"]] + [p[2:] for p in P.get(x["image"], [])]
        if near and overlap(q, near)[1].max() > 0: continue
        spots.append(dict(kind="normal", image=x["image"], cls=NAMES[like[1]], conf="", box=q))
    spots = [spots[k] for k in rng.permutation(len(spots))]                                                  # 섞어서 번호를 매긴다. 번호만 봐서는 무엇인지 모른다
    out = LOG / "sheets"; shutil.rmtree(out, ignore_errors=True); out.mkdir()
    table = pd.DataFrame([dict(no=k + 1, kind=s["kind"], image=s["image"], cls=s["cls"], conf=s["conf"], x1=s["box"][0], y1=s["box"][1], x2=s["box"][2], y2=s["box"][3]) for k, s in enumerate(spots)])
    table.to_csv(LOG / "key_do_not_open_before_review.csv", index=False)                                     # 어느 번호가 무엇인지. 판단이 끝난 뒤에만 연다
    pd.DataFrame(dict(no=table.no, sheet=[k // PER + 1 for k in range(len(table))], cls=table.cls, verdict="")).to_csv(LOG / "review.csv", index=False)
    for k in range(0, len(spots), PER): sheet(out / f"sheet_{k//PER+1:03d}.jpg", spots[k:k+PER], k + 1, V)
    print(f"사진 시트 {-(-len(spots)//PER)}장 (후보 {len(new):,}곳, 섞은 진짜 정답 {(table.kind == 'real').sum()}곳, 멀쩡한 곳 {(table.kind == 'normal').sum()}곳)")
    j = pd.read_csv(JUDGED, dtype={"image": str}); j = j[j.part == "hold"]                                   # 같은 규칙을 hold 에 써 보고, 이미 눈으로 본 판단과 맞춰 본다
    for r in STAGES[0]:
        for t in (POOL_CONF, MODEL_CONF):
            count = dict(missing=0, unclear=0, not_defect=0, unseen=0)
            for i, c, p, *b in candidates(parts["hold"], read_preds(r, "hold")):
                if p < t: continue
                g = j[j.image == i]; v = iou(b, g[["x1", "y1", "x2", "y2"]]) if len(g) else np.zeros(1); count[g.verdict.iloc[int(v.argmax())] if v.max() >= IOU else "unseen"] += 1
            print(f"hold 400장에 같은 규칙 | {r}, 확신도 {t} 이상 | 빠진 표시로 본 곳 {count['missing']}, 애매 {count['unclear']}, 불량 아님 {count['not_defect']}, 안 본 곳 {count['unseen']}")

def sheet(file, spots, first, V):
    """한 곳에 세 칸: 확대 (상자 대신 네 귀퉁이 표시) | 사진 전체 (빨강 = 볼 곳, 초록 = 정답 표시) | 같은 사진의 같은 종류 정답 (없으면 빈칸)"""
    from PIL import Image, ImageDraw, ImageFont
    try: font = ImageFont.load_default(size=17)
    except TypeError: font = ImageFont.load_default()
    cw, ch = 3 * TILE + 2 * 4 + GAP * 2, TILE + 26 + GAP; S = Image.new("RGB", (2 * cw, -(-len(spots) // 2) * ch), "white"); D = ImageDraw.Draw(S)
    def zoom(im, b, color):
        W, H = im.size; side = min(max(56, 2.6 * max(b[2]-b[0], b[3]-b[1])), W, H); x0 = min(max(0, (b[0]+b[2]-side) / 2), W - side); y0 = min(max(0, (b[1]+b[3]-side) / 2), H - side); s = TILE / side
        t = im.resize((TILE, TILE), Image.BICUBIC, box=(x0, y0, x0 + side, y0 + side)); d = ImageDraw.Draw(t); a, c, e, g = ((b[0]-x0) * s - 5, (b[1]-y0) * s - 5, (b[2]-x0) * s + 5, (b[3]-y0) * s + 5); n = 11
        for px, py, dx, dy in ((a, c, 1, 1), (e, c, -1, 1), (a, g, 1, -1), (e, g, -1, -1)):
            for w, col in ((5, "white"), (2, color)): d.line([(px + dx * n, py), (px, py), (px, py + dy * n)], fill=col, width=w)
        return t
    for k, s in enumerate(spots):
        x, b = V[s["image"]], s["box"]; X, Y = k % 2 * cw + GAP, k // 2 * ch + 4; im = Image.open(x["file"]).convert("RGB"); mine = [q for m, q in enumerate(x["boxes"]) if m != s.get("hide")]
        D.text((X, Y), f"{first + k}   {s['cls']}", fill="black", font=font); Y += 22; S.paste(zoom(im, b, "red"), (X, Y))
        t = im.resize((TILE, TILE), Image.BICUBIC); d = ImageDraw.Draw(t); u = TILE / x["W"]; z = TILE / x["H"]
        for q, col in [(q[1:], "#00c853") for q in mine] + [(b, "red")]: d.rectangle([q[0]*u - 2, q[1]*z - 2, q[2]*u + 2, q[3]*z + 2], outline=col, width=2)
        S.paste(t, (X + TILE + 4, Y)); same = [q[1:] for q in mine if NAMES[q[0]] == s["cls"]]
        if same: S.paste(zoom(im, same[0], "#00c853"), (X + 2 * (TILE + 4), Y))
    S.save(file, quality=82)

# ── 9. 2번 노트북의 끝: 표와 판정 ───────────────────────────────────────────────
def report():
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if TEST_RUN: print("점검이라 숫자는 아무 뜻이 없어요. 끝까지 나오면 정상이에요")
        if left(RUNS): print(f"아직 못 끝낸 학습: {left(RUNS)}")
        make_candidates() if PART == 1 else tables()
    text = buf.getvalue(); print(text); (LOG / "summary.txt").write_text(text); name = f"08-{'1-candidates' if PART == 1 else '2-results'}{T}.zip"
    with zipfile.ZipFile(WORK / name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(LOG.rglob("*")):
            if f.is_file() and not f.name.startswith("."): z.write(f, f"{name[:-4]}/{f.relative_to(LOG)}")
    print(f"기록을 묶었어요: {name} ({(WORK / name).stat().st_size/2**20:.0f}MB)")

ARMS = {"base": "원래 라벨 (07)", "model": "모델 혼자 채움", "claude": "Claude가 보고 채움"}
COLS = (("mAP50", "map50"), ("나머지 recall", "recall_side"), ("가운데 recall", "recall_main"), ("전체 recall", "recall"), ("precision", "precision"), ("precision (빠짐, 애매 제외)", "precision_judged"), ("FP를 맞춘 나머지 recall", "side_match"), ("FP를 맞춘 나머지 recall (원래 정답 그대로)", "side_match_raw"))

def verdict(a, b):
    """a: 나머지 recall 의 차이, b: FP를 맞춘 나머지 recall 의 차이. 시드마다 하나씩"""
    a, b = np.array(a), np.array(b)
    if a.mean() >= MIN_GAIN and (a > 0).all() and (b > 0).all(): return "더 찾는다"
    if a.mean() <= -MIN_GAIN and (a < 0).all() and (b < 0).all(): return "덜 찾는다"
    return "차이를 가릴 수 없다"

def tables():
    line = lambda *c: print("| " + " | ".join(map(str, c)) + " |"); bar = lambda k: line(*["---"] * k); f = lambda v: f"{v*100:.1f}"; d = lambda v: f"{v*100:+.1f}"
    rows = [pd.read_csv(p) for p in sorted(LOG.glob("row_*.csv"))]
    if not rows: print("끝난 학습이 없어요. 위 칸의 오류를 봐 주세요"); return
    R = pd.concat(rows).set_index("run"); R.to_csv(LOG / "summary.csv"); parts = json.loads((DATA / "items.json").read_text()); had = pd.Series([NAMES[b[0]] for x in parts["train"] for b in x["boxes"]]).value_counts()
    F = {a: pd.read_csv(LOG / f"filled_{a}.csv") for a in ("model", "claude")}; both = len(F["model"].merge(F["claude"], on=["no"]))
    print(f"\n### 1. 채운 표시: 모델 혼자 {len(F['model']):,}개, Claude {len(F['claude']):,}개, 둘 다 채운 곳 {both:,}개\n"); line("종류", "원래 정답", "모델 혼자", "Claude"); bar(4)
    for n in NAMES: line(n, f"{int(had.get(n, 0)):,}", *[int((F[a].cls == n).sum()) for a in F])
    S = {**{("base", s): v for s, v in OLD.items()}, **{(kind(r), seed_of(r)): R.loc[r].to_dict() for r in R.index}}; seeds = [s for s in (42, 43) if ("model", s) in S and ("claude", s) in S]
    print("\n### 2. 점수 (시험 사진, 원래 정답으로 채점, %)\n"); line("라벨", "시드", *[c for c, _ in COLS]); bar(2 + len(COLS))
    for a in ARMS:
        for s in (42, 43):
            if (a, s) in S: line(ARMS[a], s, *[f(S[a, s][c]) for _, c in COLS])
    for new, old in (("model", "base"), ("claude", "base"), ("claude", "model")):
        ss = [s for s in (42, 43) if (new, s) in S and (old, s) in S]
        if not ss: continue
        diff = {c: [S[new, s][c] - S[old, s][c] for s in ss] for _, c in COLS}
        print(f"\n### 3. {ARMS[new]} - {ARMS[old]} (%p)\n"); line("지표", *[f"시드 {s}" for s in ss], "평균"); bar(2 + len(ss))
        for n, c in COLS: line(n, *[d(v) for v in diff[c]], f"**{d(np.mean(diff[c]))}**")
        print(f"\n판정 (돌리기 전에 정한 기준): 나머지 불량 | **{verdict(diff['recall_side'], diff['side_match'])}**" + ("" if len(ss) == 2 else " (시드 하나뿐이라 아직 임시)"))
    new = {}
    for r in R.index: q = pd.read_csv(LOG / f"defects_{r}.csv"); q["ok"] = q.conf >= R.loc[r, "threshold"]; new.setdefault(kind(r), []).append(q[~q.main].groupby("cls").ok.mean())
    print("\n### 4. 종류별 나머지 recall (끝난 시드의 평균, %)\n"); line("종류", *ARMS.values()); bar(4)
    for n in NAMES: line(n, f(np.mean([OLD_CLS[s][n] for s in OLD_CLS])), *[f(np.mean([g.get(n, np.nan) for g in new.get(a, [{}])])) for a in ("model", "claude")])

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "worker": worker(int(sys.argv[2]))
    else: dict(launch=launch, report=report)[a]()
