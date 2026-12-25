"""07. 실제 공장 기판 불량(DsPCBSD+)에 가장 좋은 공개 모델을 돌려 보기: RF-DETR Large와 YOLOv8s
노트북(dspcbsd_kaggle.ipynb)이 이 파일을 써 놓고 실행한다. 하는 일은 네 가지다.
  python dspcbsd_kaggle.py launch      데이터를 받아 나눠 두고, GPU마다 worker 를 하나씩 띄우고 지켜본다
  python dspcbsd_kaggle.py worker 0    GPU 0번에서 남은 실행을 하나씩 가져와 학습하고 채점한다
  python dspcbsd_kaggle.py figures     놓친 불량과 FP를 두 모델 나란히 그린다
  python dspcbsd_kaggle.py summary     표를 찍는다
학습 하나는 항상 GPU 하나만 쓴다.
"""
# ── 1. 설정 ─────────────────────────────────────────────────────────────
import csv, gzip, hashlib, json, os, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np, pandas as pd

TEST_RUN = os.environ.get("DSP_TEST") == "1"     # 노트북 첫 칸에서 정한다. 사진 몇 장으로 끝까지 가 본다
RUNS   = [("rfdetr", 42), ("yolov8s", 42), ("yolov8s", 43), ("rfdetr", 43)]   # 앞에서부터 GPU 두 장이 하나씩 가져간다
EPOCHS = {"rfdetr": 10, "yolov8s": 100}          # RF-DETR은 이 데이터에서 6에폭쯤이면 점수가 멈춘다는 공개 기록이 있다. YOLOv8s는 견줄 공개 결과(84.1)와 같은 값
IMG    = {"rfdetr": 704, "yolov8s": 640}         # 각 모델의 기본 입력 크기. 원본은 226x226이라 둘 다 키워서 넣는다
N_HOLD = 400                                     # 학습 사진에서 떼어 두는 장수. 확신도 기준선을 여기서 정한다. 시험 사진은 채점에만 쓴다
IOU    = 0.5                                     # 상자가 정답과 이만큼 겹쳐야 찾은 것으로 친다 (mAP50과 같은 기준)
LIMIT_H = 11                                     # Kaggle은 12시간에 끊긴다. 그 전에 저장하고 스스로 멈춘다
TRIES  = 3                                       # 실행 하나가 오류로 끊기면 저장된 에폭부터 이어서, 모두 3번까지 해 본다
if TEST_RUN: RUNS, EPOCHS, N_HOLD = RUNS[:2], {"rfdetr": 2, "yolov8s": 2}, 12

NAMES = ["short", "spur", "spurious_copper", "open", "mousebite", "hole_breakout", "scratch", "conductor_foreign", "base_foreign"]   # DsPCBSD+ 번호 0~8: SH SP SC OP MB HB CS CFO BMFO
N_IMG = {"train": 8208, "val": 2051}             # 공식 나누기의 사진 수
N_BOX = {"train": 16184, "val": 4092}            # 공식 나누기의 불량 수
VAL_PER_CLASS = [169, 929, 285, 338, 546, 608, 448, 423, 346]   # val의 종류별 불량 수. 종류 번호가 밀리지 않았는지 확인한다
RF    = os.environ.get("DSP_RF", "RFDETRLarge")
KO    = {"rfdetr": "RF-DETR Large", "yolov8s": "YOLOv8s"}
ZIP_URL, ZIP_MD5 = "https://ndownloader.figshare.com/files/44069552", "508334b65bdaea7336f4c1b5d5a80a81"      # 공식 배포처 figshare, CC BY 4.0
MIRROR = "enisteper1/dataset-of-pcb-surface-defects-dspcbsd"                                                 # Kaggle에 올라온 같은 데이터 (CC BY 4.0)
WTS_URL = {"rfdetr":  ("https://repo.roboflow.com/rfdetr/rf-detr-large-2026.pth", "5cb72153541cbcb9aa6efa26222acc75"),   # COCO로 미리 학습된 공식 가중치. 확인 번호는 rfdetr 1.14.0에 적힌 값
           "yolov8s": ("https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s.pt", None)}

WORK = Path(os.environ.get("DSP_WORK", "/kaggle/working")); T = "_test" if TEST_RUN else ""
LOG, WTS, CKPT = WORK / f"logs{T}", WORK / f"weights{T}", WORK / f"ckpt{T}"        # 기록 / 다 배운 가중치 / 배우는 중간 저장 (끝나면 지운다)
BASE = Path(os.environ.get("DSP_BASE", "/tmp/dsp07")) ; DATA, CLAIM, PRE = BASE / f"data{T}", BASE / f"claims{T}", BASE / "pretrained"   # Output에 남지 않는 곳
INPUT = Path(os.environ.get("DSP_INPUT", "/kaggle/input"))
for d in (LOG, WTS, CKPT, BASE, PRE): d.mkdir(parents=True, exist_ok=True)
tag  = lambda m, s: f"{m}_s{s}"
done = lambda m, s: (LOG / f"row_{tag(m, s)}.csv").exists()
left_runs = lambda: [r for r in RUNS if not done(*r)]
def shout(text): print("\n" + "!" * 70 + f"\n{text}\n" + "!" * 70, flush=True)

# ── 2. 데이터: 받기, 확인하기, 나누기 ─────────────────────────────────────────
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

def write_yolo(root, part, items):
    """YOLOv8s가 읽는 모양: 사진 폴더와, 같은 이름의 txt"""
    (root / "images" / part).mkdir(parents=True, exist_ok=True); (root / "labels" / part).mkdir(parents=True, exist_ok=True)
    for x in items:
        p = root / "images" / part / f"{x['image']}.jpg"
        if not p.exists(): shutil.copy(x["file"], p)
        (root / "labels" / part / f"{x['image']}.txt").write_text("".join(
            f"{c} {(x1+x2)/2/x['W']:.6f} {(y1+y2)/2/x['H']:.6f} {(x2-x1)/x['W']:.6f} {(y2-y1)/x['H']:.6f}\n" for c, x1, y1, x2, y2 in x["boxes"]))

def coco_json(items):
    ann = [dict(image_id=i, category_id=c, bbox=[x1, y1, round(x2-x1, 2), round(y2-y1, 2)], area=round((x2-x1)*(y2-y1), 2), iscrowd=0, segmentation=[])
           for i, x in enumerate(items) for c, x1, y1, x2, y2 in x["boxes"]]
    for k, a in enumerate(ann): a["id"] = k + 1
    return dict(info={}, licenses=[], images=[dict(id=i, file_name=f"{x['image']}.jpg", width=x["W"], height=x["H"]) for i, x in enumerate(items)],
                annotations=ann, categories=[dict(id=k, name=n, supercategory="defect") for k, n in enumerate(NAMES)])

def write_coco(root, part, items):
    """RF-DETR이 읽는 모양: 사진과 _annotations.coco.json 이 한 폴더에"""
    d = root / part; d.mkdir(parents=True, exist_ok=True)
    for x in items:
        p = d / f"{x['image']}.jpg"
        if not p.exists(): shutil.copy(x["file"], p)
    (d / "_annotations.coco.json").write_text(json.dumps(coco_json(items)))

def yolo_yaml(root, train, val):
    y = root / f"{train}_{val}.yaml"; y.write_text(f"path: {root}\ntrain: images/{train}\nval: images/{val}\nnames: {NAMES}\n"); return str(y)

def prepare():
    if (DATA / "items.json").exists(): return
    raw = get_data(); full = {p: read_split(raw, p) for p in N_IMG}
    n = {p: (len(v), sum(len(x["boxes"]) for x in v)) for p, v in full.items()}; per = np.bincount([b[0] for x in full["val"] for b in x["boxes"]], minlength=9).tolist()
    print(f"받은 데이터: 학습 {n['train'][0]:,}장 불량 {n['train'][1]:,}개 | 시험 {n['val'][0]:,}장 불량 {n['val'][1]:,}개", flush=True)
    if os.environ.get("DSP_FAKE") != "1" and (n != {p: (N_IMG[p], N_BOX[p]) for p in N_IMG} or per != VAL_PER_CLASS):
        raise SystemExit(f"오류: 공식 데이터와 수가 달라요. 공개 점수와 견줄 수 없어서 멈춰요. 사진과 불량 {n}, 시험의 종류별 {per}")
    order = sorted(full["train"], key=lambda x: hashlib.md5(f"hold-{x['image']}".encode()).hexdigest())   # 이름의 해시로 섞어서 언제 어디서 돌려도 같다
    part = dict(hold=order[:N_HOLD], train=order[N_HOLD:], val=full["val"])
    if TEST_RUN: part["train"], part["val"] = part["train"][:32], part["val"][:16]
    for p, items in part.items(): write_yolo(DATA / "yolo", p, items)
    write_coco(DATA / "coco", "train", part["train"]); write_coco(DATA / "coco", "valid", part["hold"])
    big = sorted(part["train"], key=lambda x: -len(x["boxes"]))[:16]                                       # 시작 확인용: 불량이 가장 많은 사진 16장
    write_yolo(DATA / "check_yolo", "train", big); write_yolo(DATA / "check_yolo", "hold", big[:4])
    write_coco(DATA / "check_coco", "train", big); write_coco(DATA / "check_coco", "valid", big[:4])
    pd.DataFrame([dict(image=x["image"], part=p, n_defects=len(x["boxes"])) for p, v in part.items() for x in v]).to_csv(LOG / "splits.csv", index=False)
    for p in part:
        for x in part[p]: x["file"] = str(DATA / "yolo" / "images" / p / f"{x['image']}.jpg")
    (DATA / "items.json").write_text(json.dumps(part))
    print("나눈 수 | " + " / ".join(f"{k} {len(part[p]):,}장 {sum(len(x['boxes']) for x in part[p]):,}개" for k, p in (("학습", "train"), ("기준선용", "hold"), ("시험", "val"))), flush=True)

def pretrained(m):
    url, md5 = WTS_URL[m]; f = PRE / url.split("/")[-1]
    if not f.exists():
        subprocess.run(["curl", "-sSfL", "--retry", "3", "--connect-timeout", "30", "-o", f"{f}.part", url], check=True); os.replace(f"{f}.part", f)
    if md5 and os.environ.get("DSP_FAKE") != "1" and hashlib.md5(f.read_bytes()).hexdigest() != md5: f.unlink(); raise SystemExit("오류: 가중치 파일이 공식 파일과 달라요. 다시 돌려 주세요")
    return str(f)

# ── 3. launch: worker 를 띄우고 지켜보기 ─────────────────────────────────
def take_old():
    """Add Input 으로 붙인 예전 Output에서 끝난 실행과, 배우다 만 실행의 중간 저장을 가져온다"""
    before = len(left_runs()); mid = 0
    for d, sub, files in os.walk(INPUT, followlinks=True):
        sub[:] = [s for s in sub if s not in ("images", "labels")]; d = Path(d)
        if d.name == LOG.name:
            for m, s in RUNS:
                if f"row_{tag(m, s)}.csv" in files and not done(m, s):
                    for f in files:
                        if tag(m, s) in f and not f.startswith("row_"): shutil.copy(d / f, LOG / f)
                    for f in (d.parent / WTS.name).glob(f"{tag(m, s)}.*"): shutil.copy(f, WTS / f.name)
                    shutil.copy(d / f"row_{tag(m, s)}.csv", LOG)
        if d.name == CKPT.name:
            for m, s in RUNS:
                if (d / tag(m, s)).is_dir() and not (CKPT / tag(m, s)).exists(): shutil.copytree(d / tag(m, s), CKPT / tag(m, s)); mid += 1
    if before - len(left_runs()) or mid: print(f"이어받기 | 끝난 실행 {before - len(left_runs())}번, 배우다 만 실행 {mid}번을 가져왔어요", flush=True)

def launch():
    import torch
    n = torch.cuda.device_count()
    if n == 0 and not TEST_RUN: raise SystemExit("GPU가 꺼져 있어요. 오른쪽 패널 Accelerator를 GPU T4 x2 로 바꿔 주세요")
    if n == 1: print("주의: GPU가 1개예요. T4 x2 로 바꾸면 두 배쯤 빨라요", flush=True)
    n = n or int(os.environ.get("DSP_NGPU", 1)); t0 = time.time()
    take_old(); prepare()
    todo = left_runs(); print(f"GPU {n}개 | 전체 {len(RUNS)}번 중 남은 실행 {len(todo)}번: {[tag(*r) for r in todo]}", flush=True)
    if not todo: merge_rows(); print("모두 끝났어요"); return
    for m in {m for m, _ in todo}: pretrained(m)
    shutil.rmtree(CLAIM, ignore_errors=True); CLAIM.mkdir(parents=True); tries = {}
    def start(g):
        own = BASE / f"gpu{g}"; own.mkdir(exist_ok=True)                 # 작업 폴더를 따로 줘서 설정, 캐시 파일이 안 겹친다
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONUNBUFFERED": "1", "DSP_T0": str(t0), "DSP_NGPU": str(n), "YOLO_CONFIG_DIR": str(own), "MPLBACKEND": "Agg",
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
                mine = [r for r in RUNS if (CLAIM / tag(*r) / f"gpu{g}").exists() and not done(*r)]   # 이 GPU가 맡았다가 못 끝낸 실행
                for r in mine:
                    tries[r] = tries.get(r, 1) + 1
                    if tries[r] <= TRIES: shutil.rmtree(CLAIM / tag(*r)); print(f"[GPU {g}] {tag(*r)}: 저장된 데부터 다시 해 봐요 ({tries[r]}/{TRIES}번째)", flush=True)
                    else: print(f"[GPU {g}] {tag(*r)}: {TRIES}번 실패해서 건너뛰어요", flush=True)
                if mine: w["p"] = start(g)
                else: w["over"] = True                                   # 실행을 맡기도 전에 죽었다. 다시 띄워도 같다
    finally:
        for w in ws:
            if w["p"].poll() is None: w["p"].terminate()
    merge_rows(); rest = left_runs(); spent = f"걸린 시간 {(time.time()-t0)/3600:.2f}시간"
    if rest: shout(f"{spent} | 못 끝낸 실행: {[tag(*r) for r in rest]}\n이 Output을 Add Input으로 붙이고 다시 돌리면, 끝난 것은 건너뛰고 배우다 만 것은 이어서 해요")
    else: print(f"\n{spent} | 모두 끝났어요")

def merge_rows():
    files = sorted(LOG.glob("row_*.csv"))
    if files: tmp = LOG / f".summary{os.getpid()}"; pd.concat([pd.read_csv(f) for f in files]).to_csv(tmp, index=False); os.replace(tmp, LOG / "summary.csv")

# ── 4. 학습 ─────────────────────────────────────────────────────────────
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

def loaders(): return max(1, (os.cpu_count() or 2) // int(os.environ.get("DSP_NGPU", 1)))   # 사진을 준비하는 일꾼 수. CPU를 GPU 수만큼 나눠 쓴다

def saved_epoch(f):
    """중간 저장에 적힌 에폭 번호. 쓰다가 끊겨 깨진 파일이면 지우고 처음부터 한다"""
    import torch
    if not f.exists(): return None
    try: return int(torch.load(f, map_location="cpu", weights_only=False)["epoch"])
    except Exception as e: print(f"주의: 중간 저장이 깨져서 처음부터 다시 해요 ({type(e).__name__})", flush=True); f.unlink(); return None

def train_yolo(seed, out, data, epochs, batch, clock=None):
    """Ultralytics 그대로. 끝나면 마지막 에폭의 가중치(EMA)를 쓴다"""
    import torch
    from ultralytics import YOLO
    last = out / "weights" / "last.pt"; model = None
    at = saved_epoch(last)
    if at is not None:
        if at < 0: return last                                           # 다 배우고 채점하다 죽은 경우
        print(f"이어서: {clock.name if clock else ''} {at + 1}에폭까지 저장돼 있어요", flush=True); model = YOLO(last)
        if clock: clock.first = at + 1
    m = model or YOLO(pretrained("yolov8s"))
    if clock:
        m.add_callback("on_model_save", lambda tr: clock.tick(tr.epoch + 1, f"| 기준선용 사진 mAP50 {tr.metrics.get('metrics/mAP50(B)', 0)*100:.1f}"))
    if model: m.train(resume=True)
    else:
        m.train(data=data, epochs=epochs, batch=batch, imgsz=IMG["yolov8s"] if not os.environ.get("DSP_SMALL") else 160, seed=seed, optimizer="AdamW", lr0=0.0005, weight_decay=0.0005, momentum=0.9, warmup_bias_lr=0.0,
                patience=epochs, plots=False, device=0 if torch.cuda.is_available() else "cpu", workers=loaders(), project=str(out.parent), name=out.name, exist_ok=True)
    return last

def rf_size(): return int(os.environ.get("DSP_SMALL") or IMG["rfdetr"])

def train_rfdetr(seed, out, data, epochs, batch, clock=None, resolution=None, multi_scale=True):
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
    m = getattr(rfdetr, RF)(pretrain_weights=pretrained("rfdetr"), num_classes=len(NAMES), resolution=rf_size())
    m.train(dataset_dir=data, dataset_file="roboflow", output_dir=str(out), epochs=epochs, batch_size=batch, grad_accum_steps=16 // batch, seed=seed, lr=1e-4, lr_encoder=1.5e-4, lr_scheduler="cosine",
            multi_scale=multi_scale, augmentation_backend="torchvision", num_workers=loaders(), class_names=NAMES, tensorboard=False, run_test=False, progress_bar=None, checkpoint_interval=10**6,
            resume=str(last) if at is not None else None, **({"resolution": resolution} if resolution else {}))
    return final

def predict(m, weights, items, batch=8):
    """사진마다 (사진, 종류, 확신도, 상자)를 모은다. 나중에 기준선을 바꿔 볼 수 있게 확신도 0.001부터 다 남긴다"""
    import torch
    rows, files = [], [x["file"] for x in items]
    if m == "yolov8s":
        from ultralytics import YOLO
        net = YOLO(weights); run = lambda f: [(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in
              net.predict(f, imgsz=IMG[m] if not os.environ.get("DSP_SMALL") else 160, conf=0.001, iou=0.7, max_det=300, device=0 if torch.cuda.is_available() else "cpu", verbose=False)]
    else:
        import rfdetr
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

# ── 5. 채점 ─────────────────────────────────────────────────────────────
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

def grade(m, seed, parts, rows, extra):
    """기준선은 떼어 둔 사진에서 F1이 가장 높은 확신도. 그 값을 시험 사진에 그대로 쓴다"""
    name, val = tag(m, seed), parts["val"]
    with gzip.open(LOG / f"preds_{name}.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["part", "image", "cls", "conf", "x1", "y1", "x2", "y2"])
        for p, r in rows.items(): w.writerows([p, *x] for x in r)
    c_hold, c_val = curve(parts["hold"], rows["hold"]), curve(val, rows["val"]); c_val.round(5).to_csv(LOG / f"threshold_{name}.csv", index=False)
    thr = float(c_hold.threshold[c_hold.f1.idxmax()]); by = group(rows["val"], thr); boxes, images = [], []; said_cls = np.zeros(len(NAMES), int)
    for x in val:
        ps = by.get(x["image"], []); said, found = sort_out(x["boxes"], ps)
        for p in ps: said_cls[p[0]] += 1
        for (c, *b), (how, k) in zip(x["boxes"], found):
            boxes.append(dict(image=x["image"], cls=NAMES[c], x1=b[0], y1=b[1], x2=b[2], y2=b[3], size=round(((b[2]-b[0])*(b[3]-b[1])) ** .5, 1), how=how, said=NAMES[ps[k][0]] if k is not None else "", conf=ps[k][1] if k is not None else ""))
        images.append(dict(image=x["image"], n_defects=len(x["boxes"]), **{h: said.count(h) for h in ("hit", "wrong_type", "bad_box", "false_alarm", "duplicate")}, missed=sum(h == "missed" for h, _ in found)))
    B, I = pd.DataFrame(boxes), pd.DataFrame(images); B.to_csv(LOG / f"boxes_{name}.csv", index=False); I.to_csv(LOG / f"images_{name}.csv", index=False)
    m50, m5095, ap, small = coco_map(val, rows["val"]); ok = B.how == "hit"; s = I[["hit", "wrong_type", "missed", "bad_box", "false_alarm", "duplicate"]].sum().astype(int)
    per = pd.DataFrame([dict(model=m, seed=seed, cls=n, n_defects=int((B.cls == n).sum()), recall=ok[B.cls == n].mean(), precision=ok[B.cls == n].sum() / max(said_cls[k], 1), ap50=ap[k]) for k, n in enumerate(NAMES)])
    per.round(5).to_csv(LOG / f"classes_{name}.csv", index=False); few = c_val[c_val.wrong_per_100 <= 20]
    row = dict(model=m, seed=seed, map50=m50, map50_95=m5095, map_small=small, threshold=thr, recall=ok.mean(), precision=s.hit / max(int(said_cls.sum()), 1), recall_at_20_wrong=few.recall.max() if len(few) else float("nan"),
               **s.to_dict(), n_defects=len(B), n_images=len(val), **extra)
    row = {k: round(float(v), 5) if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
    tmp = LOG / f".row_{name}"; pd.DataFrame([row]).to_csv(tmp, index=False); os.replace(tmp, LOG / f"row_{name}.csv"); merge_rows()   # 이 파일까지 써져야 '끝난 실행'이 된다
    return row

# ── 6. worker ───────────────────────────────────────────────────────────
TRAIN = {"yolov8s": train_yolo, "rfdetr": train_rfdetr}

def is_oom(e): return "out of memory" in str(e).lower()

def data_for(m, check=False):
    r = DATA / f"{'check_' if check else ''}{'yolo' if m == 'yolov8s' else 'coco'}"
    return yolo_yaml(r, "train", "hold") if m == "yolov8s" else str(r)

def check(m, parts):
    """진짜 크기로 학습 1에폭, 저장, 예측까지 한 번 거쳐 본다. RF-DETR은 학습 중에 나오는 가장 큰 크기(864)로 한다. 메모리가 모자라면 배치를 반으로 줄이고, 다른 문제면 여기서 바로 드러난다"""
    import torch
    note = PRE / f"checked_{m}{T}.json"
    if note.exists(): return json.loads(note.read_text())["batch"]
    for batch in ((4, 2, 1) if m == "rfdetr" else (16, 8)):
        out = Path.cwd() / f"check_{m}_{batch}"; shutil.rmtree(out, ignore_errors=True); t = time.time()
        if torch.cuda.is_available(): torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            more = dict(resolution=rf_size() + 160 if not os.environ.get("DSP_SMALL") else None, multi_scale=False) if m == "rfdetr" else {}
            w = TRAIN[m](0, out, data_for(m, True), 1, batch, **more); rows = predict(m, w, parts["hold"][:8]); bad = [r for r in rows if not np.isfinite(r[2:]).all()]
            if not Path(w).exists() or not rows or bad: raise RuntimeError(f"예측이 이상해요 (상자 {len(rows)}개, 숫자가 아닌 것 {len(bad)}개)")
            gb = f" | GPU 메모리 최대 {torch.cuda.max_memory_reserved()/2**30:.1f}GB" if torch.cuda.is_available() else ""
            print(f"\n확인 | {KO[m]}가 진짜 크기로 학습부터 예측까지 됨 | 배치 {batch} | {time.time()-t:.0f}초{gb}", flush=True)
            note.write_text(json.dumps(dict(batch=batch))); shutil.rmtree(out, ignore_errors=True); return batch
        except Exception as e:
            if not is_oom(e): raise
            traceback.print_exc()
        print(f"\n주의: {KO[m]} 배치 {batch}은 GPU 메모리가 모자라서 반으로 줄여요", flush=True)
    raise RuntimeError(f"{KO[m]}가 이 GPU 메모리에 안 들어가요")

def worker(g):
    import torch, ultralytics
    from importlib.metadata import version
    ultralytics.settings.update({"sync": False, "wandb": False})         # 사용 기록 전송과 wandb 로그인 창을 끈다
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    ver = dict(gpu=gpu, torch=torch.__version__, ultralytics=ultralytics.__version__, rfdetr=version("rfdetr")); print("GPU:", " | ".join(f"{k} {v}" for k, v in ver.items()), "| 사진 준비 일꾼", loaders(), flush=True)
    parts = json.loads((DATA / "items.json").read_text())
    for m, seed in RUNS:
        name = tag(m, seed)
        if done(m, seed): continue
        used = (time.time() - float(os.environ["DSP_T0"])) / 3600; same = [float(pd.read_csv(f).total_min[0]) / 60 for f in LOG.glob(f"row_{m}_s*.csv")]
        if same and not (CKPT / name).exists() and used + max(same) * 1.1 > LIMIT_H: print(f"멈춤: 시간이 모자라 {name}을 시작하지 않아요", flush=True); continue
        try: (CLAIM / name).mkdir()                                      # 폴더 만들기는 한쪽만 성공한다. 먼저 만든 쪽이 이 실행을 맡는다
        except FileExistsError: continue
        (CLAIM / name / f"gpu{g}").touch(); print(f"\n===== {KO[m]} | 시드 {seed} =====", flush=True); t = time.time()
        out = CKPT / name; half = PRE / f"half_{name}"
        try:
            batch = check(m, parts)
            if half.exists(): batch = max(1, batch // 2)
            w = TRAIN[m](seed, out, data_for(m), EPOCHS[m], batch, clock=Clock(name, EPOCHS[m], 0))
            keep = WTS / f"{name}{Path(w).suffix}"; shutil.copy(w, keep)
            hist = out / ("results.csv" if m == "yolov8s" else "metrics.csv")
            if hist.exists(): shutil.copy(hist, LOG / f"curve_{name}.csv")
            train_min = (time.time() - t) / 60; print(f"\n[진행] {name}: 학습 끝, 채점 중", flush=True)
            rows = {p: predict(m, str(keep), parts[p]) for p in ("hold", "val")}
            r = grade(m, seed, parts, rows, dict(epochs=EPOCHS[m], batch=batch, img=IMG[m], n_train=len(parts["train"]), train_min=round(train_min, 1), total_min=round((time.time() - t) / 60, 1), **ver))
            print(f"\n결과 | {KO[m]} 시드 {seed} | mAP50 {r['map50']*100:.1f} mAP50:95 {r['map50_95']*100:.1f} | 기준선 {r['threshold']:.2f}에서 recall {r['recall']*100:.1f} precision {r['precision']*100:.1f} | {r['total_min']:.0f}분", flush=True)
            shutil.rmtree(out, ignore_errors=True)
        except Exception as e:                                           # CUDA 오류 뒤에는 이 프로세스에서 GPU를 못 쓴다. 바로 끝내면 launch 가 새로 띄운다
            if is_oom(e): half.touch()
            print(f"\n오류: {name} 실패. {type(e).__name__}: {str(e)[:300]}"); traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(3)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

# ── 7. figures: 눈으로 보기 ───────────────────────────────────────────────
BLUE, ORANGE, RED, GREY = "#2a78d6", "#eda100", "#e34948", "#6b6a63"     # 맞음 / 놓침 / 틀린 상자 / 글자
def cut_short(name): return {"spurious_copper": "sp_copper", "hole_breakout": "hole_brk", "conductor_foreign": "cond_foreign"}.get(name, name)

def finished(): return [r for r in RUNS if done(*r)]

def pair():
    """그림에 쓸 실행 한 쌍: 두 모델이 다 끝난 첫 시드"""
    both = [s for _, s in RUNS if done("yolov8s", s) and done("rfdetr", s)]
    return both[0] if both else None

def load_run(m, s):
    p = pd.read_csv(LOG / f"preds_{tag(m, s)}.csv.gz"); p = p[p.part == "val"]; thr = pd.read_csv(LOG / f"row_{tag(m, s)}.csv").threshold[0]; p = p[p.conf >= thr]
    return {i: [tuple(r) for r in g[["cls", "conf", "x1", "y1", "x2", "y2"]].itertuples(index=False)] for i, g in p.groupby("image")}, float(thr)

def draw(ax, x, preds, title, zoom=None):
    """preds 가 None 이면 정답을, 아니면 모델의 답을 그린다. zoom 은 확대해서 볼 상자"""
    from PIL import Image
    from matplotlib.patches import Rectangle
    ax.imshow(Image.open(x["file"])); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9, color=GREY, pad=3)
    X0, Y0, X1, Y1 = 0, 0, x["W"], x["H"]
    if zoom is not None:                                                 # 불량이 10~20픽셀로 아주 작아서, 그 둘레만 잘라서 키운다
        side = min(max(90, 2.2 * max(zoom[2]-zoom[0], zoom[3]-zoom[1])), x["W"], x["H"]); X0 = min(max(0, (zoom[0]+zoom[2]-side)/2), x["W"]-side); Y0 = min(max(0, (zoom[1]+zoom[3]-side)/2), x["H"]-side); X1, Y1 = X0 + side, Y0 + side
    ax.set_xlim(X0 - .5, X1 - .5); ax.set_ylim(Y1 - .5, Y0 - .5); u = (X1 - X0) / 226
    def box(b, color, text, style="-"):
        if b[2] < X0 or b[0] > X1 or b[3] < Y0 or b[1] > Y1: return      # 확대한 곳 밖
        for color_, lw, ls in (("white", 3.4, "-"), (color, 1.9, style)): ax.add_patch(Rectangle((b[0]-1, b[1]-1), b[2]-b[0]+1, b[3]-b[1]+1, fill=False, ec=color_, lw=lw, ls=ls))
        up = b[1] - Y0 > 18 * u
        ax.text(min(max(b[0], X0 + 2*u), X1 - 90*u), b[1] - 4*u if up else min(b[3] + 3*u, Y1 - 16*u), text, fontsize=7, color="white", va="bottom" if up else "top", clip_on=True, bbox=dict(fc=color, ec="none", pad=1))
    if preds is None:
        for c, *b in x["boxes"]: box(b, GREY, cut_short(NAMES[c]))
        return
    said, found = sort_out(x["boxes"], preds)
    for (c, *b), (how, _) in zip(x["boxes"], found):
        if how == "missed": box(b, ORANGE, f"MISSED {cut_short(NAMES[c])}", "--")
    for (c, p, *b), how in zip(preds, said): box(b, BLUE if how == "hit" else RED, f"{'' if how == 'hit' else {'wrong_type': 'WRONG TYPE ', 'bad_box': 'BOX OFF ', 'false_alarm': 'FP ', 'duplicate': 'DOUBLE '}[how]}{cut_short(NAMES[c])} {p:.2f}")

def sheet(file, title, picks, V, P, seed):
    """사진마다 [정답 | YOLOv8s | RF-DETR] 세 칸을 나란히. 한 줄에 두 장씩"""
    import matplotlib.pyplot as plt
    if not picks: return
    n = -(-len(picks) // 2); high = 3.05 * n + .5; fig, ax = plt.subplots(n, 6, figsize=(17, high), squeeze=False)
    for a in ax.ravel(): a.axis("off")
    for k, (i, where) in enumerate(picks):
        for j, m in enumerate((None, "yolov8s", "rfdetr")):
            a = ax[k // 2, k % 2 * 3 + j]; a.axis("on"); draw(a, V[i], None if m is None else P[m].get(i, []), f"{i} (real)" if m is None else KO[m], where)
    fig.suptitle(f"{title}   (zoomed in, grey = real defect, blue = correct, orange dashed = missed, red = wrong box, seed {seed})", fontsize=11, x=.01, ha="left"); fig.subplots_adjust(left=.01, right=.99, bottom=.02 / n, top=1 - .7 / high, wspace=.04, hspace=.1)
    fig.savefig(LOG / "figures" / file, dpi=100); plt.close(fig)

def shuffled(names): return sorted(names, key=lambda i: hashlib.md5(f"pick-{i}".encode()).hexdigest())

def by_class(table, many):
    """종류마다 돌아가며 하나씩 (사진, 확대할 상자). 보기 좋은 것만 고르지 않으려고 순서는 이름의 해시로 정한다"""
    queue = {c: [(i, tuple(g[g.image == i].iloc[0][["x1", "y1", "x2", "y2"]])) for i in shuffled(set(g.image))[:many * 3]] for c, g in table.groupby("cls")}; out = []
    while len(out) < many and any(queue.values()):
        for c in NAMES:
            while queue.get(c):
                pick = queue[c].pop(0)
                if pick[0] not in [o[0] for o in out]: out.append(pick); break
            if len(out) >= many: break
    return out

def figures():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (LOG / "figures").mkdir(exist_ok=True); parts = json.loads((DATA / "items.json").read_text()); V = {x["image"]: x for x in parts["val"]}
    fig, ax = plt.subplots(3, 9, figsize=(18, 6.6))                       # 0) 불량 9종이 어떻게 생겼나 (학습 사진에서)
    for k, name in enumerate(NAMES):
        have = {x["image"]: x for x in parts["train"] if any(b[0] == k for b in x["boxes"])}
        for r in range(3):
            a = ax[r, k]; names = shuffled(have); a.axis("on" if r < len(names) else "off")
            if r < len(names):
                x = have[names[r]]; b = [b for b in x["boxes"] if b[0] == k][0]; draw(a, {**x, "boxes": [b]}, None, name if r == 0 else "", b[1:]); [t.remove() for t in list(a.texts)]
    fig.suptitle("The 9 defect types, zoomed in (3 training photos each)", x=.01, ha="left", fontsize=12); fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(LOG / "figures" / "0_types.png", dpi=80); plt.close(fig)
    runs = finished(); s = pair()
    if runs:                                                             # 1) 종류별 recall 과 precision. 점 하나가 실행 하나
        d = pd.concat([pd.read_csv(LOG / f"classes_{tag(*r)}.csv") for r in runs]); fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
        for a, col in zip(ax, ("recall", "precision")):
            for j, (m, color) in enumerate((("yolov8s", "#898781"), ("rfdetr", BLUE))):
                q = d[d.model == m]
                if not len(q): continue
                y = np.arange(len(NAMES)) + (j - .5) * .36; avg = q.groupby("cls")[col].mean().reindex(NAMES) * 100; a.barh(y, avg, .33, color=color, label=KO[m])
                for v, h in zip(avg, y): a.text(1.5, h, f"{v:.0f}", va="center", fontsize=8, color="white")
                for z in q.itertuples(): a.plot(getattr(z, col) * 100, NAMES.index(z.cls) + (j - .5) * .36, "o", ms=3.5, color="#0b0b0b")
            a.set_xlim(0, 100); a.set_title(f"{col} (%)", loc="left"); a.grid(axis="x", color="#e1e0d9"); a.set_axisbelow(True); [a.spines[z].set_visible(False) for z in ("top", "right", "left")]
        ax[0].set_yticks(range(len(NAMES)), NAMES); ax[0].invert_yaxis(); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
        fig.suptitle("Recall and precision by defect type (bar = mean, dot = one run)", x=.01, ha="left"); fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(LOG / "figures" / "1_by_type.png", dpi=100); plt.close(fig)
    if s is None: print("두 모델이 같은 시드로 다 끝나야 나란히 그릴 수 있어요"); return
    P = {}; B = {}
    for m in ("yolov8s", "rfdetr"): P[m], _ = load_run(m, s); B[m] = pd.read_csv(LOG / f"boxes_{tag(m, s)}.csv")
    y, r = B["yolov8s"].how == "missed", B["rfdetr"].how == "missed"; t = B["rfdetr"]
    sheet("2_missed_by_both.png", "Missed by BOTH models", by_class(t[y & r], 12), V, P, s)
    sheet("3_missed_only_by_yolo.png", "Missed only by YOLOv8s", by_class(t[y & ~r], 8), V, P, s)
    sheet("4_missed_only_by_rfdetr.png", "Missed only by RF-DETR", by_class(t[~y & r], 8), V, P, s)
    for n, m in ((5, "yolov8s"), (6, "rfdetr")):                         # 불량이 없는 곳을 가장 자신 있게 불량이라고 한 것
        fp = []
        for i, ps in P[m].items(): said, _ = sort_out(V[i]["boxes"], ps); fp += [(p[1], i, p[2:]) for p, h in zip(ps, said) if h == "false_alarm"]
        top = []
        for _, i, b in sorted(fp, reverse=True): top += [(i, b)] if i not in [t[0] for t in top] else []
        sheet(f"{n}_fp_{m}.png", f"Most confident FPs of {KO[m]} (no defect there)", top[:8], V, P, s)
    print("그림:", *[f.name for f in sorted((LOG / "figures").glob("*.png"))])

# ── 8. summary: 표 ──────────────────────────────────────────────────────
PAPER = [("YOLOv8s", "arXiv 2606.03508, 학습 8,208장", 84.1, 50.7), ("YOLOv6-L6", "데이터 논문의 최고", 85.1, 51.4), ("RF-DETR Large", "공개 저장소 boardeye, 불량을 붙여 넣어 학습 사진을 늘리고 시험 사진으로 고른 에폭", 86.8, 54.0)]

def summary():
    merge_rows(); runs = finished(); line = lambda *c: print("| " + " | ".join(map(str, c)) + " |"); bar = lambda k: line(*["---"] * k)
    if not runs: print("끝난 실행이 없어요. 위 칸의 오류를 봐 주세요"); return
    if TEST_RUN: print("시험이라 점수는 아무 뜻이 없어요. 표가 끝까지 나오면 정상이에요")
    if left_runs(): shout(f"아직 못 끝낸 실행: {[tag(*r) for r in left_runs()]}. 표에는 끝난 것만 나와요")
    d = pd.read_csv(LOG / "summary.csv"); f = lambda v: f"{v*100:.1f}"
    print(f"\n### 1. 전체 점수 (시험 사진 {int(d.n_images[0]):,}장, 불량 {int(d.n_defects[0]):,}개)\n"); line("모델", "시드", "mAP50", "mAP50:95", "작은 불량 mAP50:95", "기준선", "recall", "precision", "학습 시간 (분)"); bar(9)
    for m in ("yolov8s", "rfdetr"):
        q = d[d.model == m].sort_values("seed")
        for z in q.itertuples(): line(KO[m], z.seed, f(z.map50), f(z.map50_95), f(z.map_small), f"{z.threshold:.2f}", f(z.recall), f(z.precision), f"{z.train_min:.0f}")
        if len(q) > 1: line(f"**{KO[m]} 평균**", "", *[f"**{f(q[c].mean())}**" for c in ("map50", "map50_95", "map_small")], "", *[f"**{f(q[c].mean())}**" for c in ("recall", "precision")], f"{q.train_min.mean():.0f}")
    print("\n공개된 점수 (채점 방식과 학습 사진 수가 조금씩 달라서 대략만 견줄 수 있어요)\n"); line("모델", "출처", "mAP50", "mAP50:95"); bar(4)
    for p in PAPER: line(*p)
    print("\n### 2. 무엇을 틀렸나 (위 기준선에서, 개수)\n"); line("모델", "시드", "맞음", "놓침", "종류 틀림", "상자가 어긋남", "불량이 없는 곳에 상자", "같은 불량에 또", "틀린 상자를 100장당 20개로 맞췄을 때 recall"); bar(9)
    for z in d.sort_values(["model", "seed"], ascending=[False, True]).itertuples(): line(KO[z.model], z.seed, z.hit, z.missed, z.wrong_type, z.bad_box, z.false_alarm, z.duplicate, f(z.recall_at_20_wrong))
    c = pd.concat([pd.read_csv(LOG / f"classes_{tag(*r)}.csv") for r in runs]); ms = [m for m in ("yolov8s", "rfdetr") if m in set(c.model)]; g = c.groupby(["model", "cls"])[["recall", "precision", "ap50"]].mean()
    print("\n### 3. 종류별 (시드 평균, %)\n"); line("종류", "불량 수", *[f"{KO[m]} {k}" for k in ("recall", "precision", "AP50") for m in ms]); bar(2 + 3 * len(ms))
    for n in NAMES: line(n, int(c[c.cls == n].n_defects.iloc[0]), *[f(g.loc[(m, n), k]) for k in ("recall", "precision", "ap50") for m in ms])
    print("\n### 4. 불량 크기별 recall (시드 평균, %. 크기 = 상자 넓이의 제곱근, 원본 사진의 픽셀)\n"); cut, lab = [0, 16, 32, 64, 999], ["16 미만", "16~32", "32~64", "64 이상"]; line("크기", "불량 수", *[KO[m] for m in ms]); bar(2 + len(ms)); size = {}
    for m, s in runs: b = pd.read_csv(LOG / f"boxes_{tag(m, s)}.csv"); size.setdefault(m, []).append(b.assign(ok=b.how == "hit").groupby(pd.cut(b["size"], cut, labels=lab, right=False), observed=False).ok.agg(["mean", "size"]))
    for l in lab: line(l, int(size[ms[0]][0]["size"][l]), *[f(np.mean([t["mean"][l] for t in size[m]])) for m in ms])
    s = pair()
    if s is not None:
        a, b = (pd.read_csv(LOG / f"boxes_{tag(m, s)}.csv").how == "missed" for m in ("yolov8s", "rfdetr"))
        print(f"\n### 5. 누가 놓쳤나 (시드 {s})\n"); line("둘 다 놓침", "YOLOv8s만 놓침", "RF-DETR만 놓침"); bar(3); line(int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()))

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "worker": worker(int(sys.argv[2]))
    else: {"launch": launch, "figures": figures, "summary": summary}[a]()
