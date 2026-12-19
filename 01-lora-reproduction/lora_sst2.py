# Colab(T4 GPU) 셀 하나에 붙여 실행하는 코드. 2026-12-18 실험에 쓴 그대로.
# 전체 학습: MODE = "full" / LoRA: 런타임 → 세션 다시 시작 후 MODE = "lora"
# 20에폭 추가 실험은 EPOCHS만 20으로 바꿔 LoRA로 실행했다.
!pip -q install -U datasets
import torch, time, random, numpy as np
from torch import nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

MODE = "full"      # "full" 또는 "lora"
TRAIN_N = None     # 1에폭이 10분 넘으면 20000
SEED, MAX_LEN, BS, EPOCHS = 42, 128, 16, 2
LR = 2e-5 if MODE == "full" else 5e-4
dev = "cuda"

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
tok = AutoTokenizer.from_pretrained("roberta-base")
ds = load_dataset("nyu-mll/glue", "sst2")
train = ds["train"].shuffle(seed=SEED)
if TRAIN_N: train = train.select(range(TRAIN_N))
enc = lambda b: tok(b["sentence"], truncation=True, max_length=MAX_LEN)
train = train.map(enc, batched=True, remove_columns=["sentence", "idx"])
val = ds["validation"].map(enc, batched=True, remove_columns=["sentence", "idx"])
coll = DataCollatorWithPadding(tok)
tl = DataLoader(train, batch_size=BS, shuffle=True, collate_fn=coll)
vl = DataLoader(val, batch_size=64, collate_fn=coll)

class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.02)   # 가우시안
        self.B = nn.Parameter(torch.zeros(base.out_features, r))         # 0에서 시작
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
model = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2).to(dev)

if MODE == "lora":
    model.eval()
    b0 = {k: v.to(dev) for k, v in next(iter(vl)).items()}
    with torch.no_grad(): before = model(**b0).logits
    for p in model.parameters(): p.requires_grad = False
    for layer in model.roberta.encoder.layer:
        att = layer.attention.self
        att.query = LoRALinear(att.query).to(dev)
        att.value = LoRALinear(att.value).to(dev)
    with torch.no_grad(): after = model(**b0).logits
    print("검증1 붙이기 전후 출력 같음:", torch.allclose(before, after, atol=1e-5))
    lora_n = sum(p.numel() for n, p in model.named_parameters() if n.endswith((".A", ".B")))
    print("검증2 LoRA 파라미터:", lora_n, "(기대값 294912)")
    for p in model.classifier.parameters(): p.requires_grad = True
    print("검증3 헤드 포함:", count(model), "(기대값 887042)")
    q0 = model.roberta.encoder.layer[0].attention.self.query
    W0, B0 = q0.base.weight.detach().clone(), q0.B.detach().clone()
    model.train()
print("학습 파라미터 수:", count(model))

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
total = len(tl) * EPOCHS
sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
scaler = torch.amp.GradScaler("cuda")

def evaluate():
    model.eval(); c = n = 0
    with torch.no_grad():
        for b in vl:
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(**b).logits.argmax(-1)
            c += (pred == b["labels"]).sum().item(); n += len(pred)
    model.train(); return c / n

model.train(); t0 = time.time(); step = 0
for ep in range(EPOCHS):
    for b in tl:
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**b).loss
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        step += 1
        if step == 20 and MODE == "lora":
            q = model.roberta.encoder.layer[0].attention.self.query
            print("검증4 원래 가중치 그대로:", torch.equal(q.base.weight, W0), "| B 바뀜:", not torch.equal(q.B, B0))
        if step == 100:
            s = (time.time() - t0) / 100
            print(f"1에폭 예상 {s * len(tl) / 60:.1f}분")
        if step % 500 == 0: print(f"스텝 {step}, loss {loss.item():.4f}")
    print(f"에폭 {ep + 1} 검증 정확도: {evaluate() * 100:.2f}%")
print(f"총 {(time.time() - t0) / 60:.1f}분")
