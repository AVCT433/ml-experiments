# Kaggle 노트북(GPU T4 x2 중 1개) 셀 하나에 붙여 실행하는 코드. 2026-12-20 Colab용에서 갈라짐.
# Colab에서 돌릴 때는 lora_placement_colab.py 를 쓴다. 학습 부분(아래 '여기부터' 줄 밑)은 두 파일이 똑같다.
# 바뀐 곳은 이 위쪽뿐이다: 구글 드라이브를 붙이지 않고, 기록을 /kaggle/working/logs 에 쓰고,
# 시작할 때 /kaggle/input 아래에 올려 둔 이전 기록(summary.csv, steps_*.csv)을 거기로 가져온다.
# 그래서 Colab에서 끝난 시드는 건너뛴다.
# 실행: 오른쪽 위 Save Version → Save & Run All (Commit). 브라우저를 닫아도 끝까지 돈다 (한 번에 최대 12시간).
# 끝나면 그 버전의 Output 탭에 logs/ 폴더가 남는다. 내려받아 드라이브 logs 폴더에 덮어쓴다.
# 그래프는 같은 노트북 다음 칸에 plot_results.py 를 붙이면 같이 그려진다 (/kaggle/working/figures).
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # GPU 2개 중 1개만 쓴다 (Colab T4 1개와 같은 조건). torch보다 먼저 와야 한다
!pip -q install -U datasets
import torch, transformers, time, random, gc, os, csv, shutil, glob, numpy as np
from torch import nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

# ── 여기만 바꿔요 ──────────────────────────────────────────
RUNS  = [("attn", 8)]    # Colab에서 qv r=8 다음이 attn r=8 이었다 (끝난 시드는 summary.csv 를 보고 건너뛴다).
                         # 그다음 [("all", 8)], [("attn", 4)], [("all", 2)]. 한 번에 2개까지는 12시간 안에 들어가요
                         # 선택: [("full", 0)] 은 전체 파인튜닝 (질문 4 비교용, 학습률 LR_FULL)
SEEDS = [42, 43, 44]     # 시간을 아끼려면 [42] 로 다섯 설정을 먼저 한 번씩
TRAIN_N = None
MAX_LEN, BS, EPOCHS, LR = 128, 16, 20, 5e-4
LR_FULL = 2e-5           # ("full", 0) 일 때만 쓰는 학습률 (01 전체 학습과 같음)
LOG_EVERY = 50           # 학습 손실·학습률을 몇 스텝마다 기록할지
EVAL_EARLY = 200         # 1에폭 안에서는 200스텝마다 검증 (곡선이 가장 크게 움직이는 구간)
EVAL_LATER = 0           # 2에폭부터: 0 이면 에폭 끝에만 검증. 1000 으로 하면 에폭 중간도 재지만 실행 1번에 약 4분 늘어요
PREV_DIR = "/kaggle/input"   # 이전 기록을 찾을 곳. 이 아래 폴더를 모두 뒤져서 summary.csv, steps_*.csv 를 가져온다
dev = "cuda" if torch.cuda.is_available() else "cpu"
# ──────────────────────────────────────────────────────────

# 기록 폴더: /kaggle/working 에 쓴 파일만 실행이 끝난 뒤 Output 탭에 남는다
LOG_DIR = "/kaggle/working/logs"
os.makedirs(LOG_DIR, exist_ok=True)
if dev != "cuda":
    print("GPU가 안 켜져 있어요. 오른쪽 패널 Session options → Accelerator 를 GPU T4 x2 로 바꿔요")

# 이전 기록 가져오기. summary.csv 는 찾은 것을 모두 합친다 (같은 실행은 한 줄만).
# steps_*.csv 는 아직 없는 것만 복사한다 (그래프용. 학습에는 안 쓴다)
_SUM = os.path.join(LOG_DIR, "summary.csv")
_found = sorted(glob.glob(os.path.join(PREV_DIR, "**", "summary.csv"), recursive=True))
if os.path.exists(_SUM): _found.insert(0, _SUM)   # 같은 세션에서 다시 실행한 경우 지금 기록이 먼저
_rows, _seen, _cols = [], set(), None
for p in _found:
    with open(p, newline="") as fh:
        rd = csv.DictReader(fh)
        _cols = _cols or rd.fieldnames
        for x in rd:
            k = (x["config"], x["r"], x["seed"], x["epochs"], x["train_n"])
            if k not in _seen:
                _seen.add(k); _rows.append(x)
if _rows:
    with open(_SUM, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=_cols); wr.writeheader(); wr.writerows(_rows)
_steps = 0
for p in glob.glob(os.path.join(PREV_DIR, "**", "steps_*.csv"), recursive=True):
    dst = os.path.join(LOG_DIR, os.path.basename(p))
    if not os.path.exists(dst):
        shutil.copy(p, dst); _steps += 1
print(f"이전 기록: summary.csv {len(_found)}개에서 끝난 실행 {len(_rows)}개, steps 파일 {_steps}개 가져옴")
if not _found:
    print("이전 summary.csv 를 못 찾았어요. Add Input 으로 데이터셋을 붙였는지 확인해요 (안 붙이면 처음부터 다 돌아요)")

# ===== 여기부터 끝까지는 lora_placement_colab.py 와 글자 하나까지 같다 (결과를 비교할 수 있게) =====
print("GPU:", torch.cuda.get_device_name(0) if dev == "cuda" else "없음",
      "| torch", torch.__version__, "| transformers", transformers.__version__)

# 위치별로 LoRA를 붙일 선형층 (각 층 안에서의 이름)
TARGETS = {
    "qv":   ["attention.self.query", "attention.self.value"],
    "attn": ["attention.self.query", "attention.self.key", "attention.self.value",
             "attention.output.dense"],
    "all":  ["attention.self.query", "attention.self.key", "attention.self.value",
             "attention.output.dense", "intermediate.dense", "output.dense"],
    "full": ["attention.self.query", "attention.self.value"],   # 전체 학습은 가중치 변화량만 이 층들로 잰다
}
# 손으로 계산한 기대값: 12층 × Σ r×(입력+출력). 768→768은 1536r, 768↔3072은 3840r
EXPECTED = {("qv", 8): 294912, ("attn", 8): 589824, ("all", 8): 1327104,
            ("attn", 4): 294912, ("all", 2): 331776}
HEAD = 592130

os.makedirs(LOG_DIR, exist_ok=True)
SUMMARY = os.path.join(LOG_DIR, "summary.csv")
STEP_COLS = ["config", "r", "seed", "step", "epoch", "lr", "train_loss", "train_acc",
             "val_acc", "val_loss", "update_rel", "epoch_end", "elapsed_sec"]
SUM_COLS = ["config", "r", "seed", "epochs", "lr", "train_n", "trainable", "acc_step0",
            "acc_final", "acc_best_epoch", "best_epoch", "minutes", "eval_sec"]
print("기록 폴더:", LOG_DIR)

tok = AutoTokenizer.from_pretrained("roberta-base")
ds = load_dataset("nyu-mll/glue", "sst2")
train = ds["train"].shuffle(seed=42)
if TRAIN_N: train = train.select(range(TRAIN_N))
enc = lambda b: tok(b["sentence"], truncation=True, max_length=MAX_LEN)
train = train.map(enc, batched=True, remove_columns=["sentence", "idx"])
val = ds["validation"].map(enc, batched=True, remove_columns=["sentence", "idx"])
coll = DataCollatorWithPadding(tok)
vl = DataLoader(val, batch_size=64, collate_fn=coll)
b0 = {k: v.to(dev) for k, v in next(iter(vl)).items()}
amp = dict(device_type=dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16)

class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.02)   # 가우시안
        self.B = nn.Parameter(torch.zeros(base.out_features, r))         # 0에서 시작
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

def attach(layer, path, r):
    parent_path, name = path.rsplit(".", 1)
    parent = layer.get_submodule(parent_path)
    old = getattr(parent, name)
    assert isinstance(old, nn.Linear), f"{path}는 선형층이 아니에요"
    new = LoRALinear(old, r, alpha=r).to(dev)    # α = r, 배율 1로 고정
    setattr(parent, name, new)
    return new

count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)

def evaluate(model):
    """검증 정확도와 평균 손실. 랜덤을 쓰지 않아서 학습 결과에는 영향이 없다."""
    model.eval(); c = n = 0; loss_sum = 0.0
    with torch.no_grad():
        for b in vl:
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(**amp):
                out = model(**b)
            pred = out.logits.argmax(-1)
            c += (pred == b["labels"]).sum().item(); n += len(pred)
            loss_sum += out.loss.float().item() * len(pred)
    model.train(); return c / n, loss_sum / n

def update_rel(watch):
    """원래 가중치에서 얼마나 움직였나: 층마다 ‖ΔW‖/‖W0‖ 를 구해 평균.
    LoRA는 ΔW = 배율·B·A, 전체 학습은 ΔW = W − W0."""
    vals = []
    with torch.no_grad():
        for m, w0 in watch:
            if isinstance(m, LoRALinear):
                # ‖BA‖² = trace((BᵀB)(AAᵀ)). r×r 행렬이라 계산이 거의 안 든다
                d = torch.trace((m.B.T @ m.B) @ (m.A @ m.A.T)).clamp(min=0).sqrt() * m.scale
                vals.append(d.item() / w0)
            else:
                vals.append(((m.weight - w0).norm() / w0.norm()).item())
    return float(np.mean(vals))

def done_runs():
    if not os.path.exists(SUMMARY): return set()
    with open(SUMMARY) as fh:
        return {(x["config"], int(x["r"]), int(x["seed"]), int(x["epochs"]), x["train_n"])
                for x in csv.DictReader(fh)}

def run(target, r, seed):
    print(f"\n===== {target} r={r} 시드 {seed} | {EPOCHS}에폭 =====")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2).to(dev)
    layers = model.roberta.encoder.layer
    lr = LR_FULL if target == "full" else LR

    if target == "full":
        print("전체 파인튜닝이라 검증 1~5(LoRA 확인용)는 건너뛰어요")
        watch = [(m, m.weight.detach().clone())
                 for m in (layer.get_submodule(p) for layer in layers for p in TARGETS[target])]
        first = None
    else:
        model.eval()
        with torch.no_grad(): before = model(**b0).logits
        for p in model.parameters(): p.requires_grad = False
        wrapped = [attach(layer, path, r) for layer in layers for path in TARGETS[target]]
        with torch.no_grad(): after = model(**b0).logits
        print("검증1 붙이기 전후 출력 같음:", torch.allclose(before, after, atol=1e-5))
        lora_n = sum(p.numel() for n, p in model.named_parameters() if n.endswith((".A", ".B")))
        print(f"검증2 LoRA 파라미터: {lora_n} (기대값 {EXPECTED[(target, r)]})")
        for p in model.classifier.parameters(): p.requires_grad = True
        print(f"검증3 헤드 포함: {count(model)} (기대값 {EXPECTED[(target, r)] + HEAD})")
        print(f"검증5 붙인 층 수: {len(wrapped)} (기대값 {12 * len(TARGETS[target])})")
        first, last = wrapped[0], wrapped[-1]
        W0, W1, B0 = first.base.weight.detach().clone(), last.base.weight.detach().clone(), first.B.detach().clone()
        watch = [(m, m.base.weight.norm().item()) for m in wrapped]

    # 위치가 달라도 데이터 순서와 드롭아웃은 시드마다 똑같게
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tl = DataLoader(train, batch_size=BS, shuffle=True, collate_fn=coll,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    per_ep = len(tl)
    total = per_ep * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    # 스텝 기록 파일. 같은 실행을 다시 하면 처음부터 새로 쓴다
    f = open(os.path.join(LOG_DIR, f"steps_{target}_r{r}_s{seed}.csv"), "w", newline="")
    w = csv.DictWriter(f, fieldnames=STEP_COLS); w.writeheader()
    win = {"loss": torch.zeros((), device=dev), "hit": torch.zeros((), device=dev), "n": 0}
    eval_sec = []; t0 = time.time()

    def log(step, val=None, epoch_end=0):
        row = dict(config=target, r=r, seed=seed, step=step, epoch=round(step / per_ep, 4),
                   lr=f"{sched.get_last_lr()[0]:.3e}", update_rel=f"{update_rel(watch):.5f}",
                   epoch_end=epoch_end, elapsed_sec=round(time.time() - t0, 1))
        if win["n"]:   # 지난 기록 이후 학습 배치들의 평균 손실·정확도
            row["train_loss"] = round(win["loss"].item() / win["n"], 5)
            row["train_acc"] = round(win["hit"].item() / win["n"], 5)
            win["loss"].zero_(); win["hit"].zero_(); win["n"] = 0
        if val:
            row["val_acc"], row["val_loss"] = round(val[0], 5), round(val[1], 5)
        w.writerow(row); f.flush()

    def timed_eval():
        s = time.time(); v = evaluate(model); eval_sec.append(time.time() - s); return v

    # 0스텝: 학습하기 전 정확도 (질문 1)
    acc0, vloss0 = timed_eval()
    print(f"학습 전(0스텝) 검증 정확도: {acc0 * 100:.2f}% | 검증 1번에 {eval_sec[0]:.1f}초")
    log(0, (acc0, vloss0))

    model.train(); step = 0; epoch_accs = []
    for ep in range(EPOCHS):
        for b in tl:
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(**amp):
                out = model(**b)
            loss = out.loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            step += 1
            # 매 스텝 .item() 은 GPU를 기다리게 해서 느리다. GPU에 모아 두고 기록할 때만 꺼낸다
            nb = len(b["labels"])
            win["loss"] += loss.detach().float() * nb
            win["hit"] += (out.logits.detach().argmax(-1) == b["labels"]).sum()
            win["n"] += nb
            if step == 20 and first is not None:
                same = torch.equal(first.base.weight, W0) and torch.equal(last.base.weight, W1)
                print("검증4 원래 가중치 그대로:", same, "| B 바뀜:", not torch.equal(first.B, B0))
            if step == 100:
                m1 = (time.time() - t0 - sum(eval_sec)) / 100 * per_ep / 60
                print(f"1에폭 예상 {m1:.1f}분 | 이 실행 전체 약 {m1 * EPOCHS:.0f}분 + 검증 시간")
            ep_end = step == (ep + 1) * per_ep
            every = EVAL_EARLY if step <= per_ep else EVAL_LATER
            if ep_end or (every and step % every == 0):
                acc, vloss = timed_eval()
                log(step, (acc, vloss), epoch_end=int(ep_end))
            elif step % LOG_EVERY == 0:
                log(step)
        epoch_accs.append(acc)   # 마지막 스텝이 에폭 끝이라 acc 는 에폭 끝 값
        print(f"에폭 {ep + 1} 검증 정확도: {acc * 100:.2f}%")
    f.close()
    mins = (time.time() - t0) / 60
    best = int(np.argmax(epoch_accs))
    print(f"결과 | {target} r={r} 시드 {seed} | 학습 전 {acc0 * 100:.2f}% | 최종 {acc * 100:.2f}% "
          f"| 가장 높았던 에폭 {best + 1} ({epoch_accs[best] * 100:.2f}%) | 학습 파라미터 {count(model)} "
          f"| {mins:.1f}분 (그중 검증 {sum(eval_sec) / 60:.1f}분)")

    # 끝난 실행 한 줄 요약. 이 줄이 있으면 다음에 같은 설정·시드는 건너뛴다
    new = not os.path.exists(SUMMARY)
    with open(SUMMARY, "a", newline="") as sf:
        sw = csv.DictWriter(sf, fieldnames=SUM_COLS)
        if new: sw.writeheader()
        sw.writerow(dict(config=target, r=r, seed=seed, epochs=EPOCHS, lr=lr, train_n=TRAIN_N or "",
                         trainable=count(model), acc_step0=round(acc0, 5), acc_final=round(acc, 5),
                         acc_best_epoch=round(epoch_accs[best], 5), best_epoch=best + 1,
                         minutes=round(mins, 1), eval_sec=round(sum(eval_sec), 1)))
    del model, opt, scaler, watch, first; gc.collect(); torch.cuda.empty_cache()
    return acc

finished = done_runs()
for target, r in RUNS:
    for seed in SEEDS:
        if (target, r, seed, EPOCHS, str(TRAIN_N or "")) in finished:
            print(f"건너뜀: {target} r={r} 시드 {seed} ({EPOCHS}에폭)는 이미 끝났어요")
            continue
        run(target, r, seed)

# 요약: 지금까지 끝난 모든 실행 (같은 EPOCHS·TRAIN_N 만)
print(f"\n===== 요약 ({EPOCHS}에폭, 최종 에폭 기준) =====")
if os.path.exists(SUMMARY):
    with open(SUMMARY) as fh:
        rows = [x for x in csv.DictReader(fh)
                if int(x["epochs"]) == EPOCHS and x["train_n"] == str(TRAIN_N or "")]
    for key in dict.fromkeys((x["config"], x["r"]) for x in rows):
        g = [x for x in rows if (x["config"], x["r"]) == key]
        a = np.array([float(x["acc_final"]) for x in g]) * 100
        z = np.array([float(x["acc_step0"]) for x in g]) * 100
        print(f"{key[0]:>4} r={key[1]} | 시드 {', '.join(x['seed'] for x in g)} "
              f"| 최종 {', '.join(f'{v:.2f}' for v in a)} | 평균 {a.mean():.2f}% "
              f"| 범위 {a.min():.2f}~{a.max():.2f} | 학습 전 평균 {z.mean():.2f}%")
