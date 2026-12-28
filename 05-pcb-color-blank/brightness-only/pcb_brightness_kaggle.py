"""05 보충 실험. 색 변형 다섯 중 밝기만 켜면 상자 크기가 돌아오나 (DeepPCB, YOLOv8s, 정상 사진 없음)
05의 pcb_color_blank_kaggle.py 에서 입력(04의 '뺌'과 같게)과 켜는 변형만 바꾼 것이다. 노트북(pcb_brightness_kaggle.ipynb)이 이 파일을 써 놓고 실행한다. 하는 일은 세 가지다.
  python pcb_brightness_kaggle.py launch      데이터를 받고, GPU마다 worker 를 하나씩 띄우고 지켜본다
  python pcb_brightness_kaggle.py worker 0    GPU 0번에서 남은 실행을 하나씩 가져와 학습하고 채점한다
  python pcb_brightness_kaggle.py summary     끝난 실행을 모아 03, 04 결과와 견준 표를 찍는다
학습 하나는 항상 GPU 하나만 쓴다. GPU 2개로 나눠 학습하면(DDP) 배치가 쪼개져 조건이 달라지기 때문이다.
"""
# ── 1. 설정 ─────────────────────────────────────────────────────────────
import csv, glob, gzip, hashlib, io, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
import pandas as pd

TEST_RUN = os.environ.get("PCB_TEST") == "1"   # 노트북 첫 칸에서 정한다. 사진 몇 장, 2에폭으로 끝까지 가 본다
# 입력은 둘 다 검사 / 검사 / 검사 (03, 04 '뺌'과 같다. 정상 사진 없음). 다른 것은 켜는 변형뿐이다
# bright: 밝기(hsv_v)만 라이브러리 기본값 0.4로 켬 / rest: HSV는 끄고, 1% 확률로 걸리는 넷만 기본값으로 켬
ARMS   = ["bright", "rest"]
FRACS  = [100]           # 학습 사진 비율(%). 900장만 돌린다
SEEDS  = [42, 43, 44]
MODEL  = "yolov8s.pt"    # COCO로 미리 학습된 가중치에서 시작. 같은 데이터에 쓴 공개 결과가 있어 견줘 볼 수 있다
EPOCHS, BATCH, IMG = (2 if TEST_RUN else 50), 16, 640   # 그 공개 결과와 같은 값
NO_HSV = dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)
NO_MIX = dict(**NO_HSV, augmentations=[])   # 04에서 쓴 설정. 다섯을 모두 끈다
AUG    = {"bright": dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.4, augmentations=[]), "rest": NO_HSV}   # augmentations 를 안 적으면 라이브러리 기본값 넷이 켜진다
WANT   = {"bright": ((0.0, 0.0, 0.4), []), "rest": ((0.0, 0.0, 0.0), ["Blur", "MedianBlur", "ToGray", "CLAHE"])}   # 실제로 이렇게 켜졌는지 확인하는 데 쓴다
SAME_AS = dict(gpu="Tesla T4", torch="2.11.0+cu130", ultralytics="8.4.253")      # 03, 04를 돌린 환경. 다르면 알려 준다
LIMIT_H = 11             # Kaggle은 12시간에 끊긴다. 다음 실행이 이 시간을 넘길 것 같으면 시작하지 않고 끝낸다

WORK = Path("/kaggle/working"); LOG = WORK / ("logs_test" if TEST_RUN else "logs"); WTS = WORK / ("weights_test" if TEST_RUN else "weights")
BASE = Path("/tmp/pcb05b"); RAW = BASE / "raw"; CLAIM = BASE / "claims"   # Output에 남지 않는 곳 (DeepPCB 사진을 다시 배포하지 않으려고)
SUMMARY = LOG / "summary.csv"
for d in (LOG, WTS, BASE): d.mkdir(parents=True, exist_ok=True)

def merge_rows():
    """실행마다 따로 남긴 row_*.csv 를 모아 summary.csv 를 만든다. worker 둘이 한 파일에 같이 쓰지 않으려는 것"""
    files = sorted(LOG.glob("row_*.csv"))
    if not files: return
    tmp = LOG / f".summary{os.getpid()}"; pd.concat([pd.read_csv(f) for f in files]).to_csv(tmp, index=False); os.replace(tmp, SUMMARY)

def all_runs():
    """밝기만 켠 세 번을 먼저 끝낸다. 도중에 끊겨도 알고 싶은 쪽의 답은 남는다. 이미 끝난 실행은 뺀다"""
    return [(a, f, s) for a in ARMS for f in FRACS for s in SEEDS if not (LOG / f"row_{a}_f{f}_s{s}.csv").exists()]

# ── 2. launch: worker 를 띄우고 지켜보기 ─────────────────────────────────
def launch():
    import torch
    n = torch.cuda.device_count()
    if n == 0 and not TEST_RUN: raise SystemExit("GPU가 꺼져 있어요. 오른쪽 패널 Accelerator를 GPU T4 x2 로 바꿔 주세요")
    n = n or 2                                                  # GPU가 없는 곳에서 시험할 때는 CPU로 두 개를 띄운다
    if not (RAW / "PCBData").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/tangsanli5201/DeepPCB.git", str(RAW)], check=True)
    for old in glob.glob(f"/kaggle/input/**/{LOG.name}/summary.csv", recursive=True):   # Add Input 으로 붙인 예전 Output
        was = pd.read_csv(old)
        if "arm" not in was or not set(was.arm) <= set(ARMS): continue   # 03, 04, 05의 Output 이 붙어 있으면 건너뛴다
        src = Path(old).parent
        for f in [*src.glob("*.gz"), *src.glob("curve_*.csv")]: shutil.copy(f, LOG)
        for f in (src.parent / WTS.name).glob("*.pt"): shutil.copy(f, WTS)
        for _, row in was.iterrows(): row.to_frame().T.to_csv(LOG / f"row_{row.arm}_f{row.frac}_s{row.seed}.csv", index=False)
    todo = [x for x in all_runs() if x[2] == SEEDS[0]] if TEST_RUN else all_runs()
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
                    if l.startswith(("[시간]", "[진행]", "=====", "결과", "오류", "멈춤", "GPU:", "나눈", "학습 ", "입력 확인", "변형 확인", "주의")): print(f"[GPU {g}] {l}", flush=True)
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

# ── 3. summary: 보고서에 그대로 붙이는 표 ─────────────────────────────
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]   # DeepPCB 번호 1~6 → YOLO 번호 0~5
KO = {"without": "04 뺌: 다섯 모두 끔", "bright": "밝기만 켬", "rest": "나머지 넷만 켬", "03": "03: 다섯 모두 켬"}
# 비교 상대. 03과 04 뺌의 900장 결과를 옮겨 적었다 (summary.csv 와 preds 에서 계산. box_ratio 는 아래 box_ratio() 와 같은 방법)
REF = """
arm,seed,threshold,recall_new,precision_new,map50_new,map50_95_new,missed_new,wrong_type_new,false_alarm_new,duplicate_new,clean_with_alarm,box_ratio,recall_open,recall_short,recall_mousebite,recall_spur,recall_copper,recall_pin-hole
03,42,0.6,0.9623,0.9523,0.9734,0.6745,73,6,91,4,56,0.935,0.9553,0.8868,0.984,0.9681,0.9842,0.9938
03,43,0.51,0.9718,0.9276,0.9716,0.6817,52,7,145,7,100,0.9347,0.9642,0.9088,0.9947,0.9776,0.9842,1.0
03,44,0.51,0.969,0.9477,0.9721,0.6729,60,5,102,5,60,0.9334,0.9732,0.8899,0.9867,0.9808,0.9873,0.9908
without,42,0.62,0.9499,0.9684,0.8717,0.2357,94,11,50,4,41,0.7883,0.9642,0.8522,0.9707,0.9712,0.9778,0.9538
without,43,0.65,0.9284,0.9701,0.7511,0.1746,145,5,53,2,26,0.7632,0.9441,0.8019,0.9654,0.9329,0.9589,0.9538
without,44,0.48,0.9475,0.9457,0.8359,0.2187,97,13,92,9,54,0.7818,0.962,0.8585,0.984,0.9585,0.9589,0.9508
"""

def summary():
    merge_rows()
    if not SUMMARY.exists(): print("끝난 실행이 없어요. 위 칸의 오류를 봐 주세요"); return
    mine = pd.read_csv(SUMMARY); types = [f"recall_{c}" for c in NAMES]
    d = pd.concat([pd.read_csv(io.StringIO(REF), dtype={"arm": str}), mine]).sort_values("seed")
    for c in [c for c in d if c.startswith(("recall_", "precision_", "map50", "box_ratio"))]: d[c] = pd.to_numeric(d[c]) * 100
    get = lambda col, arm: d[d.arm == arm].set_index("seed")[col].dropna()
    arms = [a for a in KO if len(get("recall_new", a))]
    line = lambda *c: print("| " + " | ".join(map(str, c)) + " |")
    if TEST_RUN: print("시험이라 밝기만 켬, 나머지 넷만 켬의 점수는 0에 가까운 것이 정상이에요. 03, 04 줄은 본 실험 결과예요")
    def table(title, cols, digits=2):
        print(f"\n### {title}\n"); line("설정", "지표", *[f"시드 {s}" for s in SEEDS], "평균"); line(*["---"] * (3 + len(SEEDS)))
        for a in arms:
            for col, name in cols:
                v = get(col, a); line(KO[a], name, *[f"{v[s]:.{digits}f}" if s in v else "" for s in SEEDS], f"{v.mean():.2f}")
    table("상자 크기 (정답 상자의 몇 %)", [("box_ratio", "상자 크기")], 1)
    table("점수 (900장, 처음 보는 기판 332장, %)", [("map50_95_new", "mAP50-95"), ("map50_new", "mAP50"), ("recall_new", "recall"), ("precision_new", "precision")])
    table("틀린 것 (개)", [("false_alarm_new", "배경 FP"), ("missed_new", "놓침"), ("wrong_type_new", "종류 틀림"), ("duplicate_new", "중복"), ("clean_with_alarm", "FP가 나온 정상 기판")], 0)
    print("\n### 종류별 recall (%, 시드 평균)\n"); line("설정", *NAMES); line(*["---"] * 7)
    for a in arms: line(KO[a], *[f"{get(c, a).mean():.1f}" for c in types])
    left = [f"{KO[a]} 시드 {x}" for a in ARMS for x in SEEDS if x not in get("recall_new", a).index]
    print("\n" + (f"아직 안 끝난 실행: {left}" if left else "6번 모두 끝났어요. logs 폴더를 받아 주세요"))
    for k, v in SAME_AS.items():
        other = sorted(set(mine[k].astype(str)) - {v})
        if other: print(f"주의: {k} 가 03, 04({v})와 다르다: {other}. 보고서의 한계에 적는다")

if __name__ == "__main__" and sys.argv[1] in ("launch", "summary"):
    {"launch": launch, "summary": summary}[sys.argv[1]](); sys.exit()

# ── 여기부터는 worker 만 실행한다 (GPU 하나에 하나씩) ───────────────────────
import cv2, random, numpy as np, torch, ultralytics
from ultralytics import YOLO, settings
from ultralytics.data.augment import Albumentations, RandomHSV
settings.update({"sync": False, "wandb": False})                # 사용 기록 전송과 wandb 로그인 창을 끈다
GPU, N_GPU, T0, TODO = int(sys.argv[2]), int(os.environ["PCB_NGPU"]), float(os.environ["PCB_T0"]), eval(os.environ["PCB_TODO"])
TMP = BASE / f"gpu{GPU}"
dev = 0 if torch.cuda.is_available() else "cpu"                 # launch 가 GPU 하나만 보이게 해서 번호는 늘 0이다
N_LOAD = max(1, min(4, os.cpu_count() // N_GPU))                # 사진을 준비하는 일꾼 수. CPU를 GPU 수만큼 나눠 쓴다
gpu = torch.cuda.get_device_name(0) if dev == 0 else "cpu"
print("GPU:", gpu, "| torch", torch.__version__, "| ultralytics", ultralytics.__version__, "| 사진 준비 일꾼", N_LOAD)
for k, v in dict(gpu=gpu, torch=torch.__version__, ultralytics=ultralytics.__version__).items():
    if v != SAME_AS[k]: print(f"주의: {k} 가 03, 04와 달라요 (지금 {v}, 그때 {SAME_AS[k]})")

# ── 4. 데이터 ────────────────────────────────────────────────────────────
KINDS = ("images", "temps")   # images: 검사할 사진 / temps: 불량이 없는 기판을 검사할 때. 두 설정의 입력이 같아서 폴더를 함께 쓴다
IMGS, TEMPS = (TMP / k / "images" for k in KINDS)   # YOLO는 images 옆의 labels 폴더에서 정답을 찾는다
for d in (IMGS, TEMPS, IMGS.parent / "labels"): d.mkdir(parents=True, exist_ok=True)
STEM = {}                                                       # 사진 이름 → 원본 위치

def save3(path, g):
    """흑백 사진 하나를 세 채널에 똑같이 넣어 저장한다. PNG는 손실이 없다 (04의 '뺌'과 같다)"""
    cv2.imwrite(str(path), cv2.merge([g, g, g]), [cv2.IMWRITE_PNG_COMPRESSION, 1])

def gray(iid, kind):
    """흑백으로 읽는다. kind: test(검사할 사진, 불량이 있다) / temp(짝이 되는 정상 사진)"""
    return cv2.imread(str(RAW / "PCBData" / f"{STEM[iid]}_{kind}.jpg"), cv2.IMREAD_GRAYSCALE)

def read_list(name):
    """목록 파일을 읽어 입력을 만들고 정답을 YOLO 형식(번호, 가운데 x·y, 너비, 높이를 0~1로)으로 바꾼다"""
    items = []
    for line in open(RAW / "PCBData" / name):
        if not line.strip(): continue
        img, lab = line.split(); stem = img[:-4]; iid = Path(stem).name
        boxes = [list(map(int, l.replace(",", " ").split())) for l in open(RAW / "PCBData" / lab) if l.strip()]
        STEM[iid] = stem; save3(IMGS / f"{iid}.png", gray(iid, "test"))
        if name == "test.txt": save3(TEMPS / f"{iid}.png", gray(iid, "temp"))   # 시험할 때만 쓴다
        text = "".join(f"{c-1} {(x1+x2)/2/640:.6f} {(y1+y2)/2/640:.6f} {(x2-x1)/640:.6f} {(y2-y1)/640:.6f}\n" for x1, y1, x2, y2, c in boxes)
        (IMGS.parent / "labels" / f"{iid}.txt").write_text(text)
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
        (TMP / f"{name}_{part}.txt").write_text("\n".join(str(IMGS / f"{i}.png") for i in ids))
    y = TMP / f"{name}.yaml"
    y.write_text(f"train: {TMP}/{name}_train.txt\nval: {TMP}/{name}_val.txt\ntest: {TMP}/{name}_test.txt\nnames: {NAMES}\n")
    return str(y)

def color_settings(ds):
    """이 데이터 묶음에 실제로 걸려 있는 색 변형: (HSV 세 값, albumentations 이름들)"""
    hsv = next((t.hgain, t.sgain, t.vgain) for t in ds.transforms.transforms if isinstance(t, RandomHSV))
    alb = next(t for t in ds.transforms.transforms if isinstance(t, Albumentations))
    return hsv, [type(x).__name__ for x in alb.transform.transforms if x.p > 0] if alb.transform is not None else []   # 확률 0으로 들어 있는 것은 뺀다

def check_color(arm, ds):
    got = color_settings(ds); assert got == WANT[arm], f"{arm} 의 변형이 계획과 다르다. 계획 {WANT[arm]}, 실제 {got}"
    return got

def check_input():
    """학습 전에 픽셀로 확인한다.
    1) 설정마다 변형이 계획대로 켜지고 꺼지나
    2) 세 채널이 같은가 (04의 '뺌'과 같은 입력)
    3) bright 에서 달라지는 것이 밝기뿐인가. 같은 난수로 HSV 셋을 다 켠 것(03)과 픽셀까지 같아야 한다. 흑백이라 색조와 채도는 바꿀 것이 없다"""
    from ultralytics.cfg import get_cfg
    from ultralytics.data import YOLODataset
    ids = pool[:12]; lst = TMP / "check.txt"; lst.write_text("\n".join(str(IMGS / f"{i}.png") for i in ids))
    dataset = lambda over: YOLODataset(img_path=str(lst), imgsz=IMG, batch_size=BATCH, augment=True, hyp=get_cfg(overrides=over), data={"names": dict(enumerate(NAMES)), "channels": 3})
    def make(over):
        ds = dataset(over); random.seed(0); np.random.seed(0); torch.manual_seed(0)
        return [ds[k]["img"] for k in range(len(ids))]
    for a in ARMS: hsv, alb = check_color(a, dataset(AUG[a])); print(f"변형 확인: {a} ({KO[a]}) | HSV {hsv} | 1% 확률로 걸리는 것 {alb or '없음'}")
    bright, hsv_all, off = make(AUG["bright"]), make(dict(augmentations=[])), make(NO_MIX)
    assert all(torch.equal(x[0], x[1]) and torch.equal(x[0], x[2]) for x in bright + off), "세 채널이 서로 다르다"
    assert all(torch.equal(x, y) for x, y in zip(bright, hsv_all)), "밝기만 켠 것이 HSV를 다 켠 것과 다르다"
    assert not all(torch.equal(x, y) for x, y in zip(bright, off)), "밝기가 바뀌지 않았다"
    print(f"입력 확인: 학습 사진 {len(ids)}장에서 세 채널이 같고, 밝기만 켠 것이 03처럼 HSV를 다 켠 것과 픽셀까지 같아요 (흑백이라 색조, 채도는 하는 일이 없어요)")

def train(arm, frac, seed, rounds):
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
        if e % 10 == 0: print(f"\n[진행] {arm} {frac}% 시드 {seed}: {e}/{EPOCHS}에폭")
    def check(tr):                                             # 실제 학습에 걸린 변형을 다시 본다. 난수를 쓰지 않아서 학습 결과에 영향이 없다
        hsv, alb = check_color(arm, tr.train_loader.dataset); print(f"\n변형 확인: 학습 시작 {arm} 시드 {seed} | HSV {hsv} | {alb or '1% 변형 없음'}")
    model = YOLO(MODEL); model.add_callback("on_train_epoch_end", eta); model.add_callback("on_train_start", check)
    model.train(data=write_yaml(f"{arm}_f{frac}_s{seed}", epoch_ids, test_new), epochs=EPOCHS, batch=BATCH, imgsz=IMG, seed=seed,
                optimizer="AdamW", lr0=0.001, momentum=0.9, warmup_bias_lr=0.0, **AUG[arm],   # 자동 선택이 고르는 값을 고정해 적은 것
                val=False, save=False, plots=False,             # 중간 점수로 모델을 고르지 않는다. 항상 마지막 에폭을 쓴다
                device=dev, workers=N_LOAD, project=str(TMP / "runs"), name=f"{arm}_f{frac}_s{seed}", exist_ok=True)
    return Path(model.trainer.last), Path(model.trainer.csv), n

def score(model, arm, name, ids):
    """mAP(정답 상자를 얼마나 잘 찾았는지 0~1). Ultralytics 채점기를 그대로 쓴다"""
    b = model.val(data=write_yaml(f"eval_{arm}_{name}", ids, ids), split="test", imgsz=IMG, batch=BATCH, rect=False, plots=False,
                  verbose=False, device=dev, workers=N_LOAD, project=str(TMP / "runs"), name="val", exist_ok=True).box
    per = {f"ap50_{NAMES[c]}": round(float(a), 4) for c, a in zip(b.ap_class_index, b.ap50)}
    return round(float(b.map50), 4), round(float(b.map), 4), per

def predict(model, folder, ids):
    """사진마다 예측 상자를 (사진, 종류, 확신도, 상자)로 모은다. 나중에 기준선을 바꿔 볼 수 있게 확신도 0.001부터 다 남긴다"""
    rows = []
    for k in range(0, len(ids), BATCH):
        part = ids[k:k+BATCH]
        out = model.predict([str(folder / f"{i}.png") for i in part], imgsz=IMG, conf=0.001, max_det=300, device=dev, verbose=False)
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
    n = dict(hit=0, wrong_type=0, missed=0, false_alarm=0, duplicate=0, **{f"hit_{c}": 0 for c in NAMES}, **{f"fa_{c}": 0 for c in NAMES})
    def match(p, same):                                         # 아직 짝이 없는 정답 중 가장 많이 겹치는 것
        c = [(iou(gt[g][1:], p[2:]), g) for g in left if (gt[g][0] == p[0]) or not same]
        return max(c)[1] if c and max(c)[0] >= thr else None
    for p in preds:                                             # 1) 자리와 종류가 다 맞으면 '찾음'
        g = match(p, True)
        if g is None: rest.append(p)
        else: left.remove(g); n["hit"] += 1; n[f"hit_{NAMES[p[0]]}"] += 1
    for p in rest:                                              # 2) 남은 예측: 자리만 맞음 / 이미 찾은 불량에 또 / 아무것도 없는 곳
        g = match(p, False)
        if g is not None: left.remove(g); n["wrong_type"] += 1
        elif any(iou(t[1:], p[2:]) >= thr for t in gt): n["duplicate"] += 1
        else: n["false_alarm"] += 1; n[f"fa_{NAMES[p[0]]}"] += 1
    n["missed"] = len(left)                                     # 3) 끝까지 짝이 없는 정답은 '놓침'
    return n

def box_ratio(rows, ids):
    """예측 상자가 정답 상자의 몇 배인가. 확신도 0.3 이상이고 정답과 20%보다 많이 겹치는 예측에서, 너비 비율과 높이 비율의 중앙값을 곱해 제곱근을 낸다 (04의 6-2와 같다)"""
    o, ids = [], set(ids)
    for i, c, p, *x in rows:
        if i in ids and p >= 0.3 and GT[i]:
            v, g = max(((iou(g[1:], x), g) for g in GT[i]), key=lambda z: z[0])
            if v > 0.2: o.append(((x[2] - x[0]) / (g[3] - g[1]), (x[3] - x[1]) / (g[4] - g[2])))
    return round(float(np.sqrt(np.prod(np.median(o, axis=0)))), 4) if o else ""

def errors_at(rows, ids, gt, conf):
    """확신도가 conf 이상인 예측만 불량으로 치고 사진마다 센다"""
    by = {i: [] for i in ids}
    for i, c, p, *x in rows:
        if i in by and p >= conf: by[i].append((c, p, *x))
    return pd.DataFrame([count_errors(gt.get(i, []), by[i]) for i in ids])

def rates(e):
    """recall: 진짜 불량 중 찾은 비율(놓치면 내려간다). precision: 불량이라고 한 것 중 맞은 비율(배경 FP가 많으면 내려간다)"""
    s = e.sum(); real = s.hit + s.wrong_type + s.missed; said = s.hit + s.wrong_type + s.false_alarm + s.duplicate
    return s.hit / max(real, 1), s.hit / max(said, 1)

def pick_threshold(rows):
    """기준선: 떼어 둔 val 100장에서 F1(recall과 precision을 함께 보는 값)이 가장 높은 확신도. 시험 사진은 보지 않는다"""
    best = (-1, 0)
    for conf in np.arange(0.05, 0.96, 0.01):
        rec, pre = rates(errors_at(rows, val_ids, GT, conf)); f1 = 2 * rec * pre / max(rec + pre, 1e-9)
        if f1 > best[0]: best = (f1, round(float(conf), 2))    # 같으면 낮은 쪽 (덜 놓치는 쪽)
    return best[1]

# 세는 방법이 맞는지 작은 예로 확인: 찾음 1, 종류 틀림 1, 놓침 1, 배경 FP 1, 중복 1
_g = [(0, 0, 0, 10, 10), (1, 50, 50, 60, 60), (2, 90, 90, 99, 99)]
_p = [(0, .9, 0, 0, 10, 10), (0, .8, 1, 0, 10, 10), (3, .7, 50, 50, 60, 60), (4, .6, 200, 200, 210, 210)]
assert {k: v for k, v in count_errors(_g, _p).items() if "hit_" not in k and "fa_" not in k} == dict(hit=1, wrong_type=1, missed=1, false_alarm=1, duplicate=1)

# ── 6. 실행 ─────────────────────────────────────────────────────────────
def run(arm, frac, seed, rounds):
    t = time.time(); tag = f"{arm}_f{frac}_s{seed}"
    last, curve, n = train(arm, frac, seed, rounds)
    train_min = (time.time() - t) / 60
    model = YOLO(last)
    m_new, m_all = score(model, arm, "new", test_new), score(model, arm, "all", test_new + test_seen)
    test_ids = test_new + test_seen
    sets = dict(test=(IMGS, test_ids), test_temp=(TEMPS, test_ids), val=(IMGS, val_ids))   # test_temp: 불량이 없는 기판을 검사
    preds = {name: predict(model, folder, ids) for name, (folder, ids) in sets.items()}
    with gzip.open(LOG / f"preds_{tag}.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["set", "image", "cls", "conf", "x1", "y1", "x2", "y2"])
        for name, rows in preds.items(): w.writerows([name, *r] for r in rows)
    shutil.copy(last, WTS / f"yolov8s_{tag}.pt"); shutil.copy(curve, LOG / f"curve_{tag}.csv")
    thr = pick_threshold(preds["val"])
    e = errors_at(preds["test"], test_new, GT, thr); clean = errors_at(preds["test_temp"], test_new, {}, thr); s = e.sum()
    (rec, pre), (rec_all, pre_all) = rates(e), rates(errors_at(preds["test"], test_ids, GT, thr))
    real = pd.Series([b[0] for i in test_new for b in GT[i]]).value_counts()
    row = dict(arm=arm, frac=frac, seed=seed, n_train=n, epochs=EPOCHS, threshold=thr, recall_new=round(rec, 4), precision_new=round(pre, 4),
               recall_all=round(rec_all, 4), precision_all=round(pre_all, 4), map50_new=m_new[0], map50_95_new=m_new[1], map50_all=m_all[0], map50_95_all=m_all[1],
               defects_new=int(real.sum()), said_new=int(s.hit + s.wrong_type + s.false_alarm + s.duplicate),
               **{f"{c}_new": int(s[c]) for c in ("hit", "wrong_type", "missed", "false_alarm", "duplicate")},
               **{f"recall_{c}": round(float(s[f"hit_{c}"] / max(real.get(k, 0), 1)), 4) for k, c in enumerate(NAMES)},
               **{f"fa_{c}": int(s[f"fa_{c}"]) for c in NAMES},
               clean_images=len(test_new), clean_with_alarm=int((clean.false_alarm > 0).sum()), clean_alarms=int(clean.false_alarm.sum()),
               box_ratio=box_ratio(preds["test"], test_new),
               **m_new[2], train_min=round(train_min, 1), total_min=round((time.time() - t) / 60, 1),
               gpu=gpu, torch=torch.__version__, ultralytics=ultralytics.__version__)
    row_file = LOG / f"row_{tag}.csv"; pd.DataFrame([row]).to_csv(TMP / "row.csv", index=False)
    os.replace(shutil.copy(TMP / "row.csv", LOG / f".row_{tag}"), row_file); merge_rows()   # 이 파일까지 써져야 '끝난 실행'이 된다
    print(f"\n결과 | {KO[arm]} | 시드 {seed} | 기준선 {thr} | recall {rec:.4f} precision {pre:.4f} 배경 FP {int(s.false_alarm)} 상자 크기 {row['box_ratio']} | {row['total_min']}분")
    return time.time() - t

check_input()
longest = failed = 0
for k, (arm, frac, seed) in enumerate(TODO):
    if (time.time() - T0 + longest * 1.1) / 3600 > LIMIT_H: print("멈춤: 시간이 모자라 새 실행을 시작하지 않아요"); break
    try: (CLAIM / f"{arm}_f{frac}_s{seed}").mkdir()             # 폴더 만들기는 한쪽만 성공한다. 먼저 만든 쪽이 이 실행을 맡는다
    except FileExistsError: continue
    print(f"\n===== {k+1}/{len(TODO)} | {KO[arm]} | 시드 {seed} =====")
    try: longest = max(longest, run(arm, frac, seed, -(-(len(TODO) - k) // N_GPU)))
    except Exception:                                           # 한 실행이 실패해도 기록을 남기고 다음 실행으로 간다
        failed += 1; print(f"\n오류: {arm} {frac}% 시드 {seed} 실패"); traceback.print_exc()
        torch.cuda.empty_cache()
sys.exit(1 if failed else 0)
