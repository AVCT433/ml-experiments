# Colab(T4 GPU) 셀 하나에 붙여 실행하는 코드. 2026-12-19 설계 그대로.
# 런타임 → 세션 다시 시작 후 새 칸에 붙여 실행한다.
# 1차는 아래 RUNS 그대로, 2차는 RUNS 를 [("attn", 4), ("all", 2)] 로 바꿔 다시 실행한다.
# 마지막에 찍히는 요약을 README 결과표에 옮긴다.
!pip -q install -U datasets
import torch, time, random, gc, numpy as np
from torch import nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

# ── 여기만 바꿔요 ──────────────────────────────────────────
RUNS  = [("qv", 8), ("attn", 8), ("all", 8)]   # 1차. 2차는 [("attn", 4), ("all", 2)]
SEEDS = [42, 43, 44]
TRAIN_N = None
MAX_LEN, BS, EPOCHS, LR = 128, 16, 2, 5e-4
dev = "cuda"
# ──────────────────────────────────────────────────────────

# 위치별로 LoRA를 붙일 선형층 (각 층 안에서의 이름)
TARGETS = {
    "qv":   ["attention.self.query", "attention.self.value"],
    "attn": ["attention.self.query", "attention.self.key", "attention.self.value",
             "attention.output.dense"],
    "all":  ["attention.self.query", "attention.self.key", "attention.self.value",
             "attention.output.dense", "intermediate.dense", "output.dense"],
}
# 손으로 계산한 기대값: 12층 × Σ r×(입력+출력). 768→768은 1536r, 768↔3072은 3840r
EXPECTED = {("qv", 8): 294912, ("attn", 8): 589824, ("all", 8): 1327104,
            ("attn", 4): 294912, ("all", 2): 331776}
HEAD = 592130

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
    model.eval(); c = n = 0
    with torch.no_grad():
        for b in vl:
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(**b).logits.argmax(-1)
            c += (pred == b["labels"]).sum().item(); n += len(pred)
    model.train(); return c / n

def run(target, r, seed):
    print(f"\n===== {target} r={r} 시드 {seed} =====")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2).to(dev)

    model.eval()
    with torch.no_grad(): before = model(**b0).logits
    for p in model.parameters(): p.requires_grad = False
    wrapped = [attach(layer, path, r)
               for layer in model.roberta.encoder.layer for path in TARGETS[target]]
    with torch.no_grad(): after = model(**b0).logits
    print("검증1 붙이기 전후 출력 같음:", torch.allclose(before, after, atol=1e-5))
    lora_n = sum(p.numel() for n, p in model.named_parameters() if n.endswith((".A", ".B")))
    print(f"검증2 LoRA 파라미터: {lora_n} (기대값 {EXPECTED[(target, r)]})")
    for p in model.classifier.parameters(): p.requires_grad = True
    print(f"검증3 헤드 포함: {count(model)} (기대값 {EXPECTED[(target, r)] + HEAD})")
    print(f"검증5 붙인 층 수: {len(wrapped)} (기대값 {12 * len(TARGETS[target])})")
    first, last = wrapped[0], wrapped[-1]
    W0, W1, B0 = first.base.weight.detach().clone(), last.base.weight.detach().clone(), first.B.detach().clone()

    # 위치가 달라도 데이터 순서와 드롭아웃은 시드마다 똑같게
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tl = DataLoader(train, batch_size=BS, shuffle=True, collate_fn=coll,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    total = len(tl) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda")

    model.train(); t0 = time.time(); step = 0
    for ep in range(EPOCHS):
        for b in tl:
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**b).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if step == 20:
                same = torch.equal(first.base.weight, W0) and torch.equal(last.base.weight, W1)
                print("검증4 원래 가중치 그대로:", same, "| B 바뀜:", not torch.equal(first.B, B0))
            if step == 100:
                print(f"1에폭 예상 {(time.time() - t0) / 100 * len(tl) / 60:.1f}분")
        acc = evaluate(model)
        print(f"에폭 {ep + 1} 검증 정확도: {acc * 100:.2f}%")
    mins = (time.time() - t0) / 60
    print(f"결과 | {target} r={r} 시드 {seed} | 최종 {acc * 100:.2f}% | 학습 파라미터 {count(model)} | {mins:.1f}분")
    del model, opt, scaler, wrapped, first, last; gc.collect(); torch.cuda.empty_cache()
    return acc

results = {}
for target, r in RUNS:
    for seed in SEEDS:
        results.setdefault((target, r), []).append(run(target, r, seed))

print("\n===== 요약 (최종 에폭 기준) =====")
for (target, r), accs in results.items():
    a = np.array(accs) * 100
    print(f"{target:>4} r={r} | 시드별 {', '.join(f'{x:.2f}' for x in a)} | 평균 {a.mean():.2f}% | 범위 {a.min():.2f}~{a.max():.2f}")
