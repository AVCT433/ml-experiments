"""06. 정상 사진만 보고 기판 불량을 찾을 수 있나 (VisA 기판 4종, PatchCore와 PaDiM)
노트북(visa_anomaly_kaggle.ipynb)이 이 파일을 써 놓고 실행한다. 하는 일은 다섯 가지다.
  python visa_anomaly_kaggle.py launch      데이터를 받아 줄여 두고, GPU마다 worker 를 하나씩 띄우고 지켜본다
  python visa_anomaly_kaggle.py worker 0    GPU 0번에서 남은 실행을 하나씩 가져와 맞추고(fit) 채점한다
  python visa_anomaly_kaggle.py speed       다른 일이 없는 GPU 하나에서 한 장당 걸리는 시간을 잰다
  python visa_anomaly_kaggle.py figures     놓친 불량과, 불량으로 잘못 부른 정상 사진을 그린다
  python visa_anomaly_kaggle.py summary     표와 판정을 찍는다
"""
# ── 1. 설정 ─────────────────────────────────────────────────────────────
import hashlib, os, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np, pandas as pd

TEST_RUN = os.environ.get("VISA_TEST") == "1"   # 노트북 첫 칸에서 정한다. 사진 몇 장으로 끝까지 가 본다
BOARDS  = ["pcb1"] if TEST_RUN else ["pcb1", "pcb2", "pcb3", "pcb4"]
METHODS = ["patchcore", "padim"]
SEEDS   = [42] if TEST_RUN else [42, 43, 44]
IMG     = 256                    # anomalib 기본값. 가운데 자르기는 하지 않는다 (기판 가장자리의 불량이 잘릴 수 있어서)
CORESET, NEIGHBORS = 0.1, 9      # PatchCore: 조각의 10%만 기억, 점수를 보정할 때 이웃 9개. 둘 다 anomalib 기본값
PC_LAYERS, PD_LAYERS = ["layer2", "layer3"], ["layer1", "layer2", "layer3"]   # 둘 다 anomalib 기본값이고 논문과 같다
PD_FEATURES = 550                # PaDiM: 특징 1,792개 중 무작위로 550개만 쓴다. 이 백본에서 논문이 쓴 값
MISS    = 0.01                   # 불량을 놓치는 비율(FNR = 1 - recall)의 한도. recall 99% 이상이 되게 기준선을 맞춘다
ANOMALIB = "2.9.1"
LIMIT_H = 11                     # Kaggle은 12시간에 끊긴다. 다음 실행이 이 시간을 넘길 것 같으면 시작하지 않고 끝낸다
VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"   # 공식 출처, CC BY 4.0
# ImageNet으로 미리 학습된 WideResNet50-2. anomalib이 기본으로 쓰는 timm 가중치(racm_in1k)의 공식 배포 파일. 이름 끝이 확인 번호다
WTS_SHA  = "8234f177589d8239cc335ec7f23d69c8c7a323f9a0ba0f9df830ccb66a6f83fa"
WTS_URL  = "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/wide_resnet50_racm-8234f177.pth"
COUNTS = {"pcb1": (904, 100, 100), "pcb2": (901, 100, 100), "pcb3": (905, 101, 100), "pcb4": (904, 101, 100)}   # 공식 1cls.csv: 학습 정상, 시험 정상, 시험 불량

WORK = Path(os.environ.get("VISA_WORK", "/kaggle/working")); LOG = WORK / ("logs_test" if TEST_RUN else "logs")
BASE = Path(os.environ.get("VISA_BASE", "/tmp/visa06")); RAW, CACHE, CLAIM, MODELS = (BASE / x for x in ("raw", "cache", "claims", "models"))   # Output에 남지 않는 곳
SUMMARY = LOG / "summary.csv"
for d in (LOG, RAW, CACHE, MODELS): d.mkdir(parents=True, exist_ok=True)
KO = {"patchcore": "PatchCore", "padim": "PaDiM"}
tag = lambda m, b, s: f"{m}_{b}_s{s}"

def merge_rows():
    """실행마다 따로 남긴 row_*.csv 를 모아 summary.csv 를 만든다. worker 둘이 한 파일에 같이 쓰지 않으려는 것"""
    files = sorted(LOG.glob("row_*.csv"))
    if not files: return
    tmp = LOG / f".summary{os.getpid()}"; pd.concat([pd.read_csv(f) for f in files]).to_csv(tmp, index=False); os.replace(tmp, SUMMARY)

def all_runs():
    """시드 하나를 통째로 끝내고 다음 시드로 간다. 메모리를 많이 쓰는 PaDiM을 먼저 돌려서, 문제가 있으면 일찍 드러난다. 끝난 실행은 뺀다"""
    return [(m, b, s) for s in SEEDS for m in ("padim", "patchcore") for b in BOARDS if not (LOG / f"row_{tag(m, b, s)}.csv").exists()]

# ── 2. 데이터: 받기, 나누기, 미리 줄여 두기 ──────────────────────────────────
def load_small(path):
    """사진 한 장을 읽어 256x256으로 줄인다. 비율은 유지하지 않는다 (anomalib 기본 전처리와 같다)"""
    import torch
    from PIL import Image
    from torchvision.transforms.v2 import functional as TF
    x = torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1)
    return TF.resize(x, [IMG, IMG], antialias=True).numpy()

def load_mask(path):
    from PIL import Image
    if not isinstance(path, str): return np.zeros((IMG, IMG), bool)      # 정상 사진에는 정답 그림이 없다
    m = (np.array(Image.open(path)) > 0).astype("uint8")                 # 0이 아니면 불량 (숫자는 불량 종류)
    return np.array(Image.fromarray(m).resize((IMG, IMG), Image.NEAREST)) > 0

def prepare():
    """시드마다 1,000장을 다시 읽으면 GPU가 CPU를 기다린다. 한 번만 줄여서 저장해 두고 모두 같이 쓴다"""
    from multiprocessing import get_context
    if not (RAW / "split_csv").exists():
        t = time.time(); tar = BASE / "VisA.tar"; print("VisA 받는 중 (1.9GB)", flush=True)
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(tar), VISA_URL], check=True)
        subprocess.run(["tar", "-xf", str(tar), "-C", str(RAW), *BOARDS, "split_csv"], check=True); tar.unlink()
        print(f"받기 끝: {time.time()-t:.0f}초", flush=True)
    split = pd.read_csv(RAW / "split_csv" / "1cls.csv")
    with get_context("spawn").Pool(os.cpu_count()) as pool:
        for b in BOARDS:
            if (CACHE / f"{b}.csv").exists(): continue
            d = split[split.object == b].sort_values(["split", "label", "image"]).reset_index(drop=True)
            kind = d.split + "_" + d.label
            got = tuple(int((kind == k).sum()) for k in ("train_normal", "test_normal", "test_anomaly"))
            if b in COUNTS and got != COUNTS[b]: raise SystemExit(f"오류: {b} 사진 수가 달라요 {got}")
            if TEST_RUN: d = pd.concat([d[kind == "train_normal"][:40], d[kind == "test_normal"][:10], d[kind == "test_anomaly"][:10]]).reset_index(drop=True)
            note = pd.read_csv(RAW / b / "image_anno.csv").set_index("image").label
            d["defect"] = d.image.map(note)                              # 불량 종류 (melt, bent, scratch, missing ...)
            np.save(CACHE / f"{b}_x.npy", np.stack(pool.map(load_small, [str(RAW / p) for p in d.image], chunksize=8)))
            masks = np.stack(pool.map(load_mask, [str(RAW / p) if isinstance(p, str) else None for p in d["mask"]], chunksize=8))
            bad = (d.label == "anomaly").values
            if not (masks.any((1, 2)) == bad).all(): raise SystemExit(f"오류: {b} 정답 그림과 라벨이 안 맞아요")
            np.save(CACHE / f"{b}_y.npy", masks); d.to_csv(CACHE / f"{b}.csv", index=False)
            print(f"나눈 수 | {b}: 학습 정상 {(d.split == 'train').sum()} / 시험 정상 {((d.split == 'test') & ~bad).sum()} / 시험 불량 {bad.sum()}", flush=True)

def load_board(b):
    d = pd.read_csv(CACHE / f"{b}.csv"); tr = (d.split == "train").values
    x, y = np.load(CACHE / f"{b}_x.npy", mmap_mode="r"), np.load(CACHE / f"{b}_y.npy")
    return x[tr], x[~tr], y[~tr], d[~tr].reset_index(drop=True)

def weights_file():
    f = BASE / WTS_URL.split("/")[-1]
    if not f.exists():
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", f"{f}.part", WTS_URL], check=True); os.replace(f"{f}.part", f)
    if hashlib.sha256(f.read_bytes()).hexdigest() != WTS_SHA: f.unlink(); raise SystemExit("오류: 가중치 파일이 공식 파일과 달라요. 다시 돌려 주세요")
    return f

# ── 3. launch: worker 를 띄우고 지켜보기 ─────────────────────────────────
KEEP = ("row_", "scores_", "maps_")

def take_old(root="/kaggle/input"):
    """Add Input 으로 붙인 예전 Output에서 끝난 실행을 가져온다. 폴더가 몇 겹이든, zip이든 찾는다. 시험(logs_test)과 다른 실험의 것은 뺀다"""
    def put(name, data):
        if not (LOG / name).exists(): (LOG / name).write_bytes(data)
    def want(path):                                                      # 이름이 이 실험의 실행 이름과 정확히 같은 것만
        n = path.replace("\\", "/").split("/"); stem = n[-1].rsplit(".", 1)[0]
        return n[-1].startswith(KEEP) and stem.split("_", 1)[1] in names and ("logs_test" in n[:-1]) == TEST_RUN
    names = {tag(m, b, s) for m in METHODS for b in BOARDS for s in SEEDS}; before = len(all_runs())
    for d, _, files in os.walk(root, followlinks=True):
        for f in files:
            q = Path(d) / f
            if f == "speed.csv" and any(want(f"{d}/{o}") for o in files): put(f, q.read_bytes())
            elif f.endswith(".zip"):
                try:
                    with zipfile.ZipFile(q) as z:
                        for n in z.namelist():
                            if want(n): put(Path(n).name, z.read(n))
                except zipfile.BadZipFile: pass
            elif want(str(q)): put(f, q.read_bytes())
    for f in LOG.glob("row_*.csv"):                                      # 채점까지 끝난 줄이 맞는지
        r = pd.read_csv(f)
        if not {"method", "board", "seed", "fpr", "aupro"} <= set(r.columns): f.unlink()
    print(f"이어받기 | 붙인 Input에서 끝난 실행 {before - len(all_runs())}번을 가져왔어요", flush=True)

def shout(text): print("\n" + "!" * 70 + f"\n{text}\n" + "!" * 70, flush=True)

def launch():
    import torch
    n = torch.cuda.device_count()
    if n == 0 and not TEST_RUN: raise SystemExit("GPU가 꺼져 있어요. 오른쪽 패널 Accelerator를 GPU T4 x2 로 바꿔 주세요")
    if n == 1: print("주의: GPU가 1개예요. T4 x2 로 바꾸면 두 배쯤 빨라요", flush=True)
    n = n or 1
    take_old(); todo = all_runs()
    total = len(METHODS) * len(BOARDS) * len(SEEDS)
    print(f"GPU {n}개 | 전체 {total}번 중 끝난 실행 {total - len(todo)}번, 남은 실행 {len(todo)}번", flush=True)
    if not todo: merge_rows(); print("모두 끝났어요"); prepare(); weights_file(); return
    prepare(); weights_file(); t0 = time.time()
    for g in range(n): (LOG / f"gpu{g}.log").write_text("")
    for turn in (1, 2):                                                  # 실패한 실행은 마지막에 한 번 더 해 본다
        todo = all_runs()
        if not todo: break
        if turn == 2: shout(f"실패한 실행 {len(todo)}번을 한 번 더 해 볼게요: {[tag(*x) for x in todo]}")
        if not one_turn(n, todo, t0): break
    merge_rows(); left = all_runs(); done = f"걸린 시간 {(time.time()-t0)/60:.1f}분"
    if left: shout(f"{done} | 못 끝낸 실행이 {len(left)}번 있어요: {[tag(*x) for x in left]}\n위의 '오류' 줄을 봐 주세요. 이 Output을 Add Input으로 붙이고 다시 돌리면 끝난 것은 건너뛰어요")
    else: print(f"\n{done} | 모두 끝났어요")

def one_turn(n, todo, t0):
    """GPU마다 worker 하나. 실행 하나가 실패하면 그 worker는 끝나고, 새 worker가 남은 실행을 이어서 한다.
    CUDA 오류가 나면 그 프로세스의 GPU는 다시 쓸 수 없어서, 프로세스를 새로 띄워야 한다"""
    shutil.rmtree(CLAIM, ignore_errors=True); CLAIM.mkdir()
    def start(g, first):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONUNBUFFERED": "1", "VISA_T0": str(t0), "VISA_TODO": str(todo), "VISA_FIRST": str(int(first)),
               **{k: str(max(1, os.cpu_count() // n)) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
        return subprocess.Popen([sys.executable, os.path.abspath(__file__), "worker", str(g)], env=env, stdout=open(LOG / f"gpu{g}.log", "a"), stderr=subprocess.STDOUT)
    ws = [dict(g=g, p=start(g, True), pos=len((LOG / f"gpu{g}.log").read_text(errors="replace")), over=False, claims=0) for g in range(min(n, len(todo)))]; checked = True
    try:
        while not all(w["over"] for w in ws):                            # 자세한 기록은 gpu0.log, gpu1.log 에 남기고 여기엔 중요한 줄만 옮긴다
            time.sleep(2)
            for w in ws:
                if w["over"]: continue
                g, code = w["g"], w["p"].poll()                          # 끝났는지 먼저 보고 읽어야 마지막 줄을 안 놓친다
                text = (LOG / f"gpu{g}.log").read_text(errors="replace"); new = text[w["pos"]:] if code is not None else text[w["pos"]:text.rfind("\n") + 1]
                w["pos"] += len(new)
                for l in new.split("\n"):
                    if l.startswith(("=====", "결과", "오류", "멈춤", "GPU:", "확인", "주의", "[진행]")): print(f"[GPU {g}] {l}", flush=True)
                if code is None: continue
                if code == 0: w["over"] = True; continue
                now = len(list(CLAIM.iterdir())); shout(f"[GPU {g}] 오류가 있었어요 (코드 {code})\n" + "\n".join(text[-6000:].split("\n")[-15:]))
                if code == 5: checked = False                            # 시작 확인에서 걸렸다. 돌려 봐야 모두 실패하니 멈춘다
                if code == 5 or now >= len(todo) or now == w["claims"]: w["over"] = True; continue
                w["claims"] = now; print(f"[GPU {g}] 새로 띄워서 남은 실행을 이어서 해요", flush=True); w["p"] = start(g, False)
    finally:
        for w in ws:
            if w["p"].poll() is None: w["p"].terminate()
    return checked

# ── 4. 모델: 특징 뽑기와 점수 계산은 anomalib, 맞추기(fit)만 GPU 메모리와 시간에 맞게 다시 썼다 ──────
def build(method, seed, dev):
    import torch
    from anomalib.models.image.padim.torch_model import PadimModel
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    torch.manual_seed(seed); np.random.seed(seed)                        # PatchCore: 처음 고르는 조각과 줄이는 행렬 / PaDiM: 고르는 특징 550개
    if method == "patchcore": m = PatchcoreModel(layers=PC_LAYERS, backbone="wide_resnet50_2", pre_trained=False, num_neighbors=NEIGHBORS)
    else: m = PadimModel(layers=PD_LAYERS, backbone="wide_resnet50_2", pre_trained=False, n_features=PD_FEATURES)
    miss, _ = m.feature_extractor.feature_extractor.load_state_dict(torch.load(weights_file(), map_location="cpu", weights_only=False), strict=False)   # 옛 형식이라 weights_only 로는 안 열린다. 그래서 파일의 확인 번호를 먼저 맞춰 본다
    assert not miss, miss                                                # 백본의 모든 층에 미리 학습된 값이 들어갔는지
    torch.manual_seed(seed); np.random.seed(seed)
    return m.eval().to(dev)

def to_input(x, dev):
    import torch
    mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))   # ImageNet 평균과 표준편차
    return (torch.from_numpy(np.ascontiguousarray(x)).to(dev).float() / 255 - mean) / std

def embed(m, x):
    """사진 → 조각마다의 특징. anomalib 모델의 forward 앞부분과 같다"""
    import torch
    with torch.no_grad():
        f = m.feature_extractor(x)
        if hasattr(m, "feature_pooler"): f = {k: m.feature_pooler(v) for k, v in f.items()}
        return m.generate_embedding(f)

def coreset(bank, ratio, log=False):
    """k-center greedy: 이미 고른 조각들에서 가장 먼 조각을 하나씩 더 고른다. anomalib과 같은 방법인데, 거리의 제곱을 행렬 곱 한 번으로 구해 빠르다"""
    import torch
    from anomalib.models.components.dimensionality_reduction import SparseRandomProjection
    n, k = len(bank), int(len(bank) * ratio)
    p = SparseRandomProjection(eps=0.9).fit(bank)
    F = torch.cat([p.transform(c) for c in bank.split(65536)])
    sq = (F * F).sum(1); best = torch.full_like(sq, torch.inf); buf = torch.empty_like(sq)
    i = torch.randint(n, (1,), device=F.device).squeeze(); picked = [i]; t = time.time()
    for j in range(k - 1):
        torch.mv(F, F[i], out=buf); buf.mul_(-2).add_(sq).add_(sq[i])
        torch.minimum(best, buf, out=best); best.index_fill_(0, i.view(1), -torch.inf)
        i = best.argmax(); picked.append(i)
        if log and j == k // 20: i.item(); print(f"[진행] 기억할 조각 {k:,}개 고르는 중, {(time.time()-t)*19/60:.0f}분쯤 남음")
    return torch.stack(picked)

def fit_patchcore(m, x, dev, batch=32, ratio=CORESET, log=False):
    import torch
    bank = None
    for a in range(0, len(x), batch):
        e = m.reshape_embedding(embed(m, to_input(x[a:a+batch], dev)))
        if bank is None: per = len(e) // len(x[a:a+batch]); bank = torch.empty(per * len(x), e.shape[1], device=dev)
        bank[a*per:a*per+len(e)] = e
    m.memory_bank = bank[coreset(bank, ratio, log)].clone()

def fit_padim(m, x, dev, batch=32, upto=None):
    """anomalib은 특징과 공분산을 한꺼번에 올려 T4 메모리(16GB)를 넘긴다. 사진을 두 번 훑으며 더하는 방식이라 결과는 같고 메모리는 덜 쓴다.
    역행렬은 CPU(numpy)에서 구한다. 550x550 여러 개를 GPU에서 한꺼번에 구하면 T4의 CUDA(MAGMA)가 오류로 죽는다. upto 는 시작 확인용으로, 앞의 몇 자리만 구한다"""
    import torch
    n = len(x); go = lambda: (embed(m, to_input(x[a:a+batch], dev)).flatten(2) for a in range(0, n, batch))   # B x 550 x 위치 수
    mean = sum(e.sum(0) for e in go()) / n                                # 위치마다의 평균
    C, L = mean.shape; cov = torch.zeros(L, C, C, device=dev)
    for e in go():
        d = (e - mean).permute(2, 0, 1); cov.baddbmm_(d.transpose(1, 2), d)
    cov /= n - 1; cov.diagonal(dim1=1, dim2=2).add_(0.01 + 1e-5)          # 대각선에 더하는 값도 anomalib과 같다
    eye = torch.eye(C, device=dev)
    for a in range(0, upto or L, 128):
        inv = torch.from_numpy(np.linalg.inv(cov[a:a+128].cpu().numpy())).to(dev)
        off = float((cov[a:a+128] @ inv - eye).abs().max())               # 원래 행렬과 곱하면 1이 나와야 한다
        if not off < 0.01: raise RuntimeError(f"역행렬이 틀렸어요 (자리 {a}부터, 어긋난 정도 {off})")
        cov[a:a+128] = inv
    m.gaussian.mean, m.gaussian.inv_covariance = mean, cov

FIT = {"patchcore": fit_patchcore, "padim": fit_padim}

def check_size(dev):
    """진짜 크기(특징 550개, 자리 4,096개)로 PaDiM을 한 번 거쳐 본다. 메모리가 모자라거나 GPU 계산이 죽으면 여기서 바로 드러난다"""
    import torch
    t = time.time(); x, xte, _, _ = load_board(BOARDS[0]); m = build("padim", SEEDS[0], dev); fit_padim(m, x[:32], dev, upto=128); s, a = predict(m, xte[:8], dev)
    if dev == "cuda": torch.cuda.synchronize()
    ok = bool(np.isfinite(s).all() and np.isfinite(a).all()); L, C, _ = m.gaussian.inv_covariance.shape
    print(f"확인 | 진짜 크기({C}x{C}, 자리 {L}개)로 PaDiM이 끝까지 됨: {ok} | {time.time()-t:.0f}초" + (f" | GPU 메모리 최대 {torch.cuda.max_memory_allocated()/1e9:.1f}GB" if dev == "cuda" else ""))
    if not ok: raise RuntimeError("PaDiM 점수가 숫자가 아니에요")

def predict(m, x, dev, batch=8):
    import torch
    S, M = [], []
    for a in range(0, len(x), batch):
        with torch.no_grad(): o = m(to_input(x[a:a+batch], dev))
        S.append(o.pred_score.flatten().cpu()); M.append(o.anomaly_map[:, 0].cpu())
    return torch.cat(S).numpy(), torch.cat(M).numpy()

def check_fit(dev):
    """다시 쓴 두 부분이 anomalib 원래 코드와 같은 답을 내는지, 지어낸 작은 숫자로 확인한다"""
    import torch
    from anomalib.models.components import KCenterGreedy, MultiVariateGaussian
    torch.manual_seed(0); np.random.seed(0); z = torch.randn(3000, 64, device=dev) * torch.linspace(.1, 2, 64, device=dev)
    torch.manual_seed(1); np.random.seed(1); a = KCenterGreedy(z, 0.1).select_coreset_idxs()
    torch.manual_seed(1); np.random.seed(1); b = coreset(z, 0.1).tolist()
    e = torch.randn(50, 8, 4, 4, device=dev); mean, inv = MultiVariateGaussian().fit(e)
    f = e.flatten(2); mu = f.mean(0); d = (f - mu).permute(2, 0, 1); cov = d.transpose(1, 2) @ d / 49; cov.diagonal(dim1=1, dim2=2).add_(0.01 + 1e-5)
    ok1, ok2 = a == b, torch.allclose(torch.linalg.inv(cov), inv, rtol=1e-3, atol=1e-3)
    print(f"확인 | 조각 고르기가 anomalib과 같음: {ok1} | 공분산이 anomalib과 같음: {ok2}")
    if not (ok1 and ok2): raise SystemExit("오류: 다시 쓴 코드가 anomalib과 달라요. 돌리지 않고 멈춰요")

# ── 5. 채점 ─────────────────────────────────────────────────────────────
def cut_line(bad_scores, miss=MISS):
    """FNR(불량을 놓친 비율)이 miss 이하인 기준선 중 가장 높은 것. 점수가 이 값 이상이면 불량이라고 한다"""
    return np.sort(bad_scores)[int(np.floor(miss * len(bad_scores) + 1e-9))]

def cross_check(good, bad, times=1000):
    """기준선을 시험 사진으로 정하면 숫자가 좋게 나온다. 불량 절반으로 정하고 나머지 절반에 대 보기를 1,000번 되풀이한 평균"""
    rng = np.random.default_rng(0); fnr, fpr = [], []
    for _ in range(times):
        p = rng.permutation(len(bad)); h = len(bad) // 2; t = cut_line(bad[p[:h]])
        fnr.append((bad[p[h:]] < t).mean()); fpr.append((good >= t).mean())
    return float(np.mean(fnr)), float(np.mean(fpr))

def aupro(maps, masks, limit=0.3):
    """불량 덩어리마다 몇 %를 덮었는지의 평균(PRO)을, 정상 픽셀을 잘못 칠한 비율 0~30%에서 평균 낸 값"""
    from scipy.ndimage import label
    good = np.sort(maps[~masks])[::-1]; fpr = np.linspace(0, limit, 301)
    t = good[np.minimum((fpr * len(good)).astype(int), len(good) - 1)]    # 정상 픽셀을 잘못 칠한 비율이 fpr 이 되는 기준선
    pro = np.zeros(len(t)); n = 0
    for m, y in zip(maps, masks):
        if not y.any(): continue
        lab, k = label(y, np.ones((3, 3)))
        for r in range(1, k + 1):
            v = np.sort(m[lab == r]); pro += 1 - np.searchsorted(v, t, side="right") / len(v); n += 1
    pro /= n
    return float(((pro[1:] + pro[:-1]) / 2).mean())

def grade(scores, maps, masks):
    from scipy.ndimage import binary_dilation
    from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
    y = masks.any((1, 2)); good, bad = scores[~y], scores[y]; t = cut_line(bad); fnr2, fpr2 = cross_check(good, bad)
    tp, fp = int((bad >= t).sum()), int((good >= t).sum())
    peak = np.array([binary_dilation(m, iterations=8)[np.unravel_index(a.argmax(), a.shape)] if m.any() else False for a, m in zip(maps, masks)])   # 8픽셀 = 조각 하나
    return dict(image_auroc=auc(y, scores), image_ap=ap(y, scores), threshold=float(t), tp=tp, fn=len(bad) - tp, fp=fp, tn=len(good) - fp,
                recall=tp / len(bad), fpr=fp / len(good), precision=tp / (tp + fp), cross_fnr=fnr2, cross_fpr=fpr2, peak_hit=peak[y].mean(),
                pixel_auroc=auc(masks.ravel(), maps.ravel()), pixel_ap=ap(masks.ravel(), maps.ravel()), aupro=aupro(maps, masks)), peak

# 세는 방법이 맞는지 작은 예로 확인: 불량 100장이면 1장까지 놓칠 수 있다. 완벽한 지도의 AUPRO는 1이다
assert cut_line(np.arange(100.)) == 1 and cut_line(np.arange(50.)) == 0
_y = np.zeros((2, 32, 32), bool); _y[0, 4:9, 4:9] = True
assert aupro(_y + np.random.default_rng(0).random(_y.shape) * .1, _y) > 0.999

# ── 6. worker ───────────────────────────────────────────────────────────
def worker(g):
    import anomalib, torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"; T0, todo = float(os.environ["VISA_T0"]), eval(os.environ["VISA_TODO"])
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print("GPU:", gpu, "| torch", torch.__version__, "| anomalib", anomalib.__version__)
    if anomalib.__version__ != ANOMALIB: print(f"주의: anomalib 버전이 {ANOMALIB}이 아니에요")
    if os.environ.get("VISA_FIRST") == "1":
        try:
            check_fit(dev); check_size(dev)
        except BaseException as e: print(f"\n오류: 시작 확인에서 멈췄어요. {type(e).__name__}: {e}"); traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(5)
        if dev == "cuda": torch.cuda.empty_cache()
    longest = 0
    for k, (method, b, seed) in enumerate(todo):
        if (time.time() - T0 + longest * 1.1) / 3600 > LIMIT_H: print("멈춤: 시간이 모자라 새 실행을 시작하지 않아요"); break
        try: (CLAIM / tag(method, b, seed)).mkdir()                      # 폴더 만들기는 한쪽만 성공한다. 먼저 만든 쪽이 이 실행을 맡는다
        except FileExistsError: continue
        print(f"\n===== {k+1}/{len(todo)} | {KO[method]} | {b} | 시드 {seed} =====")
        try:
            t = time.time(); xtr, xte, masks, meta = load_board(b)
            m = build(method, seed, dev); FIT[method](m, xtr, dev, **({"log": True} if method == "patchcore" else {}))
            if dev == "cuda": torch.cuda.synchronize()
            fit_min = (time.time() - t) / 60
            if b == BOARDS[0] and not (MODELS / f"{method}.pt").exists(): save_state(method, m)   # 속도를 잴 때 다시 쓴다. 속도는 크기에만 달려 있어 시드는 상관없다
            scores, maps = predict(m, xte, dev); res, peak = grade(scores, maps, masks)
            meta.assign(score=scores, peak_hit=peak)[["image", "label", "defect", "score", "peak_hit"]].to_csv(LOG / f"scores_{tag(method, b, seed)}.csv", index=False)
            np.savez_compressed(LOG / f"maps_{tag(method, b, seed)}.npz", maps=maps.reshape(len(maps), 64, 4, 64, 4).mean((2, 4)).astype("float16"))   # 나중에 그림을 다시 그릴 때 쓴다
            row = dict(method=method, board=b, seed=seed, n_train=len(xtr), **{a: round(float(v), 5) if not isinstance(v, int) else v for a, v in res.items()},
                       fit_min=round(fit_min, 2), total_min=round((time.time() - t) / 60, 2), gpu=gpu, torch=torch.__version__, anomalib=anomalib.__version__)
            tmp = LOG / f".row_{tag(method, b, seed)}"; pd.DataFrame([row]).to_csv(tmp, index=False); os.replace(tmp, LOG / f"row_{tag(method, b, seed)}.csv"); merge_rows()   # 이 파일까지 써져야 '끝난 실행'이 된다
            longest = max(longest, time.time() - t)
            print(f"결과 | {KO[method]} | {b} | 시드 {seed} | 이미지 AUROC {res['image_auroc']*100:.1f} | recall {res['recall']*100:.0f}에서 FPR {res['fpr']*100:.1f}, precision {res['precision']*100:.1f} | AUPRO {res['aupro']*100:.1f} | {row['total_min']}분")
        except Exception:                                                # CUDA 오류 뒤에는 이 프로세스에서 GPU를 못 쓴다. 바로 끝내면 launch 가 새로 띄운다
            print(f"\n오류: {method} {b} 시드 {seed} 실패"); traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(3)
        m = None
        if dev == "cuda": torch.cuda.empty_cache()

def save_state(method, m):
    import torch
    keep = {"memory_bank": m.memory_bank} if method == "patchcore" else {"mean": m.gaussian.mean, "inv_covariance": m.gaussian.inv_covariance}
    f = MODELS / f"{method}.pt"; part = f"{f}.{os.getpid()}"; torch.save(keep, part); os.replace(part, f)

# ── 7. speed: 한 장씩 넣어 걸리는 시간 ─────────────────────────────────────
def speed():
    """GPU 두 개를 같이 돌리면 CPU를 나눠 써서 값이 흔들린다. 그래서 모든 실행이 끝난 뒤 GPU 하나로만, 한 방법씩 잰다"""
    import torch
    out = LOG / "speed.csv"
    if out.exists() or not SUMMARY.exists(): print("이미 쟀거나 끝난 실행이 없어서 건너뛰어요"); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"; sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    b, seed = BOARDS[0], SEEDS[0]; xtr, xte, _, meta = load_board(b); n, warm = (5, 2) if TEST_RUN else (200, 30); xte = xte[:n]
    files = [str(RAW / p) for p in meta.image[:n]]; ms = lambda v: dict(median_ms=round(float(np.median(v)), 2), p95_ms=round(float(np.quantile(v, .95)), 2))
    def clock(f, items):
        for z in items[:warm]: f(z)                                      # 처음 몇 장은 준비 시간이 섞여서 버린다
        T = []
        for z in items: sync(); t = time.perf_counter(); f(z); sync(); T.append((time.perf_counter() - t) * 1000)
        return ms(T)
    rows = [dict(method="공통", part="사진 읽고 줄이기 (CPU)", **clock(load_small, files))]
    for method in METHODS:
        f = MODELS / f"{method}.pt"; m = build(method, seed, dev)
        if f.exists():
            for k, v in torch.load(f, map_location=dev, weights_only=True).items(): setattr(m if k == "memory_bank" else m.gaussian, k, v)
        else: FIT[method](m, xtr, dev)                                   # 이어 돌려서 저장해 둔 것이 없으면 다시 맞춘다
        if dev == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        one = [xte[i:i+1] for i in range(len(xte))]; keep = m.memory_bank if method == "patchcore" else m.gaussian.inv_covariance
        def whole(z):
            with torch.no_grad(): o = m(to_input(z, dev))
            return o.pred_score.cpu(), o.anomaly_map.cpu()
        size = dict(stored_mb=round(keep.numel() * 4 / 1e6), peak_mb=round(torch.cuda.max_memory_allocated() / 1e6) if dev == "cuda" else 0)
        rows.append(dict(method=KO[method], part="특징 뽑기까지", **clock(lambda z: embed(m, to_input(z, dev)), one)))
        r = dict(method=KO[method], part="점수와 지도까지 (전체)", **clock(whole, one))
        if dev == "cuda": size["peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6)
        rows.append({**r, **size}); m = keep = None
        if dev == "cuda": torch.cuda.empty_cache()
    d = pd.DataFrame(rows); d["images"], d["gpu"] = n, torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    d.to_csv(out, index=False); print(d.to_string(index=False))

# ── 8. figures: 점수가 가장 낮은 불량과 가장 높은 정상 ────────────────────────────
def figures():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (LOG / "figures").mkdir(exist_ok=True)
    for method in METHODS:
        have = [z for z in SEEDS if all((LOG / f"maps_{tag(method, b, z)}.npz").exists() for b in BOARDS)]; s = have[0] if have else SEEDS[0]   # 지도가 다 있는 시드
        bs = [b for b in BOARDS if all((LOG / f"{k}_{tag(method, b, s)}.{e}").exists() for k, e in (("scores", "csv"), ("maps", "npz"))) and (CACHE / f"{b}.csv").exists()]
        if not bs: continue
        fig, ax = plt.subplots(len(bs), 8, figsize=(20, 2.7 * len(bs)), squeeze=False)
        for r, b in enumerate(bs):
            _, x, y, _ = load_board(b); d = pd.read_csv(LOG / f"scores_{tag(method, b, s)}.csv"); maps = np.load(LOG / f"maps_{tag(method, b, s)}.npz")["maps"].astype("float32")
            bad = (d.label == "anomaly"); t = cut_line(d.score[bad].values); lo, hi = np.quantile(maps, [.5, .999])
            for c, i in enumerate([*d[bad].score.nsmallest(2).index, *d[~bad].score.nlargest(2).index]):
                a, h = ax[r, 2*c], ax[r, 2*c+1]; im = x[i].transpose(1, 2, 0); a.imshow(im); h.imshow(im); h.imshow(maps[i], cmap="inferno", alpha=.6, vmin=lo, vmax=hi, extent=(0, IMG, IMG, 0))
                if bad[i]: a.contour(y[i], [.5], colors="cyan", linewidths=1.2)
                said = d.score[i] >= t
                a.set_title(f"{b} {'DEFECT ' + str(d.defect[i]) if bad[i] else 'NORMAL'}", fontsize=8)
                h.set_title(f"score {d.score[i]:.2f} / line {t:.2f}: " + (("found" if said else "MISSED (false negative)") if bad[i] else ("FALSE POSITIVE" if said else "ok")), fontsize=8)
        for a in ax.ravel(): a.axis("off")
        fig.suptitle(f"{KO[method]} (seed {s}): 2 lowest-scored defects (left, cyan = true area) and 2 highest-scored normals (right)", fontsize=11)
        fig.tight_layout(); fig.savefig(LOG / "figures" / f"examples_{method}.png", dpi=90); plt.close(fig)
    print("그림:", *[f.name for f in sorted((LOG / "figures").glob("*.png"))])

# ── 9. summary: 보고서에 그대로 붙이는 표와 판정 ─────────────────────────────
# 견줄 공개 결과. 같은 라이브러리(anomalib)지만 백본이 ResNet18이다: Rolih 외, CVPR 2024 VAND 워크숍 부록 표 9, 10의 'Single model 256' 열 (이미지 AUROC, AUPRO)
PAPER = {"patchcore": {"pcb1": (94.9, 92.8), "pcb2": (92.4, 88.4), "pcb3": (99.0, 86.6), "pcb4": (99.0, 86.6)},
         "padim": {"pcb1": (88.6, 88.5), "pcb2": (81.7, 83.9), "pcb3": (72.5, 80.5), "pcb4": (96.4, 81.7)}}
RULES = [("fpr", "FPR (recall 99% 이상에서)", 10.0, 5.0, -1), ("aupro", "AUPRO (위치)", 2.0, None, +1)]   # 지표, 이름, '낫다' 기준(%p), '나은 경향' 기준(%p), 좋은 방향. README 4번

def verdict(by_seed, by_board, need, weak, sign):
    """차이(PatchCore - PaDiM)를 README 4번 기준에 댄다. 시드 3개 모두, 기판 4종 중 3종 이상이 같은 방향일 때만 어느 쪽이 낫다고 한다"""
    avg = round(float(by_seed.mean()), 6)                                # 10이 9.9999…로 계산되는 일을 막는다
    for name, w in (("PatchCore가", sign), ("PaDiM이", -sign)):
        if not ((w * by_seed > 0).all() and (w * by_board > 0).sum() >= 3): continue
        if w * avg >= need: return f"{name} 낫다"
        if weak and w * avg >= weak: return f"{name} 나은 경향이 있지만 확실하지 않다"
    return "차이를 가릴 수 없다"

def summary():
    merge_rows()
    if not SUMMARY.exists(): print("끝난 실행이 없어요. 위 칸의 오류를 봐 주세요"); return
    d = pd.read_csv(SUMMARY); line = lambda *c: print("| " + " | ".join(map(str, c)) + " |")
    pct = ["image_auroc", "image_ap", "recall", "fpr", "precision", "cross_fnr", "cross_fpr", "peak_hit", "pixel_auroc", "pixel_ap", "aupro"]; d[pct] *= 100
    if all_runs(): shout(f"아직 못 끝낸 실행이 {len(all_runs())}번 있어요: {[tag(*x) for x in all_runs()]}\n표에는 끝난 것만 나와요")
    if TEST_RUN: print("시험이라 점수는 아무 뜻이 없어요. 표가 끝까지 나오면 정상이에요")
    bs = [b for b in BOARDS if b in set(d.board)]
    for col, name in (("fpr", "FPR (%, recall 99% 이상에서. 정상 사진을 불량이라고 부른 비율, 낮을수록 좋다)"), ("precision", "precision (%, 같은 기준선에서. 불량이라고 부른 것 중 진짜 불량)"), ("image_auroc", "이미지 AUROC (%)"), ("image_ap", "이미지 AP (%)"), ("aupro", "AUPRO (%)"), ("pixel_auroc", "픽셀 AUROC (%)"),
                      ("pixel_ap", "픽셀 AP (%)"), ("peak_hit", "가장 의심한 곳이 진짜 불량 위인 비율 (%)")):
        print(f"\n### 5. {name}\n"); line("방법", *[f"{b} (시드 {' / '.join(map(str, SEEDS))})" for b in bs], "기판 평균"); line(*["---"] * (len(bs) + 2))
        for m in METHODS:
            p = d[d.method == m].pivot(index="seed", columns="board", values=col)
            if len(p): line(KO[m], *[f"**{p[b].mean():.1f}** ({' / '.join(f'{v:.1f}' for v in p[b].dropna())})" if b in p else "" for b in bs], f"**{p.mean().mean():.1f}**")
    print("\n### 5. 기준선을 다른 불량으로 정했을 때 (불량 절반으로 정하고 나머지 절반에 대 보기를 1,000번)\n"); line("방법", *[f"{b} FNR / FPR (%)" for b in bs]); line(*["---"] * (len(bs) + 1))
    for m in METHODS:
        q = d[d.method == m].groupby("board")[["cross_fnr", "cross_fpr"]].mean(); line(KO[m], *[f"{q.cross_fnr[b]:.1f} / {q.cross_fpr[b]:.1f}" if b in q.index else "" for b in bs])
    if (LOG / "speed.csv").exists():
        print("\n### 5. 한 장당 걸리는 시간 (배치 1)\n"); v = pd.read_csv(LOG / "speed.csv"); line("방법", "어디까지", "중앙값 (ms)", "느린 5% 경계 (ms)", "기억해 둔 것의 크기 (MB)", "GPU 메모리 최대 (MB)"); line(*["---"] * 6)
        for r in v.itertuples(): line(r.method, r.part, r.median_ms, r.p95_ms, *["" if pd.isna(z) else int(z) for z in (r.stored_mb, r.peak_mb)])
    print("\n### 7-1. 공개 결과와 비교 (이미지 AUROC / AUPRO, %)\n"); line("방법", "", *bs); line(*["---"] * (len(bs) + 2))
    for m in METHODS:
        q = d[d.method == m].groupby("board")[["image_auroc", "aupro"]].mean()
        line(KO[m], "이 실험", *[f"{q.image_auroc[b]:.1f} / {q.aupro[b]:.1f}" if b in q.index else "" for b in bs]); line("", "Rolih 외 (ResNet18)", *["{} / {}".format(*PAPER[m][b]) if b in PAPER[m] else "" for b in bs])
    print("\n### 7. 판정: PatchCore − PaDiM\n"); line("지표", *[f"시드 {s}" for s in SEEDS], "평균 차이 (%p)", "PatchCore가 나은 기판", "판정"); line(*["---"] * (len(SEEDS) + 4))
    done = not TEST_RUN and len(d) == len(BOARDS) * len(SEEDS) * len(METHODS)
    for col, name, need, weak, sign in RULES:
        if not done: line(name, *[""] * len(SEEDS), "", "", "시험이라 판정하지 않는다" if TEST_RUN else "실행이 다 끝나지 않아 판정하지 않는다"); continue
        p = d.pivot_table(index="seed", columns=["method", "board"], values=col); diff = p["patchcore"] - p["padim"]; by_seed, by_board = diff.mean(axis=1), diff.mean(axis=0)
        line(name, *[f"{by_seed[s]:+.1f}" for s in SEEDS], f"{by_seed.mean():+.1f}", f"{int((sign * by_board > 0).sum())} / 4", verdict(by_seed, by_board, need, weak, sign))

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "worker": worker(int(sys.argv[2]))
    else: {"launch": launch, "speed": speed, "figures": figures, "summary": summary}[a]()
