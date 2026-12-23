"""03 결과를 불량 종류별로 나눠 보는 코드. 학습이 끝난 뒤 따로 돌린다 (GPU 필요 없음, 학습과 채점은 건드리지 않는다)

  git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git
  python analyze_types.py logs DeepPCB        # logs 는 Kaggle Output 에서 받은 폴더

처음 보는 기판 332장에서 두 가지를 만든다.
  type_recall.csv     종류별 recall(자리와 종류가 모두 맞음)과 놓친 비율(그 자리에 예측이 없음)
  confusion_f*.csv    혼동표. 줄은 진짜 종류, 칸은 모델이 부른 종류 (시드 3개를 더한 횟수)
"""
import sys
from pathlib import Path
import pandas as pd

LOG, PCB = Path(sys.argv[1]), Path(sys.argv[2]) / "PCBData"
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]

# 정답 상자: 사진 이름 → [(종류, x1, y1, x2, y2), ...]
GT = {}
for line in open(PCB / "test.txt"):
    if line.strip():
        img, lab = line.split()
        rows = [list(map(int, l.replace(",", " ").split())) for l in open(PCB / lab) if l.strip()]
        GT[Path(img).stem] = [(r[4] - 1, *r[:4]) for r in rows]
splits = pd.read_csv(LOG / "splits.csv", dtype=str)            # 이름 앞의 0이 사라지지 않게 글자로 읽는다
new = splits[splits.part == "test_new"].image.tolist()

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    return w * h / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w * h)

def pairs(gt, preds, thr=0.33):
    """학습 코드의 count_errors 와 같은 순서로 짝짓고, 세는 대신 (진짜 종류, 부른 종류) 짝을 돌려준다"""
    preds = sorted(preds, key=lambda p: -p[1]); left = list(range(len(gt))); rest, out = [], []
    def match(p, same):
        c = [(iou(gt[g][1:], p[2:]), g) for g in left if gt[g][0] == p[0] or not same]
        return max(c)[1] if c and max(c)[0] >= thr else None
    for p in preds:
        g = match(p, True)
        if g is None: rest.append(p)
        else: left.remove(g); out.append((NAMES[gt[g][0]], NAMES[p[0]]))           # 찾음
    for p in rest:
        g = match(p, False)
        if g is not None: left.remove(g); out.append((NAMES[gt[g][0]], NAMES[p[0]]))   # 종류 틀림
        elif any(iou(t[1:], p[2:]) >= thr for t in gt): out.append(("(중복)", NAMES[p[0]]))
        else: out.append(("(불량 없음)", NAMES[p[0]]))                              # 배경 FP
    return out + [(NAMES[gt[g][0]], "(놓침)") for g in left]

runs, table = pd.read_csv(LOG / "summary.csv"), []
for r in runs.itertuples():
    p = pd.read_csv(LOG / f"preds_f{r.frac}_s{r.seed}.csv.gz", dtype={"image": str})
    p = p[(p["set"] == "test") & (p.conf >= r.threshold)]      # 기준선은 학습 코드가 val 로 정해 둔 값을 그대로 쓴다
    by = {i: list(g[["cls", "conf", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None)) for i, g in p.groupby("image")}
    out = pd.DataFrame([x for i in new for x in pairs(GT[i], by.get(i, []))], columns=["real", "said"])
    # 확인: 학습 코드가 센 숫자와 같아야 한다
    real = out.real.isin(NAMES)
    mine = [(out.real == out.said).sum(), (real & out.said.isin(NAMES) & (out.real != out.said)).sum(), (out.said == "(놓침)").sum(),
            (out.real == "(불량 없음)").sum(), (out.real == "(중복)").sum()]
    theirs = [r.hit_new, r.wrong_type_new, r.missed_new, r.false_alarm_new, r.duplicate_new]
    assert mine == theirs, f"{r.frac}% 시드 {r.seed}: 학습 코드가 센 {theirs} 와 다르다 {mine}"
    table.append(out.assign(frac=r.frac, seed=r.seed))
t = pd.concat(table, ignore_index=True)

d = t[t.real.isin(NAMES)]
g = d.assign(recall=d.real == d.said, missed=d.said == "(놓침)").groupby(["frac", "seed", "real"])[["recall", "missed"]].mean() * 100
rec = g.reset_index(); rec.round(2).to_csv(LOG / "type_recall.csv", index=False)
for m, title in (("recall", "종류별 recall"), ("missed", "종류별 놓친 비율")):
    print(f"\n{title} (%, 시드 평균)"); print(rec.pivot_table(index="frac", columns="real", values=m)[NAMES].sort_index(ascending=False).round(2).to_string())

for f, x in t.groupby("frac"):
    c = pd.crosstab(x.real, x.said).reindex(index=NAMES + ["(불량 없음)", "(중복)"], columns=NAMES + ["(놓침)"], fill_value=0)
    c.to_csv(LOG / f"confusion_f{f}.csv")
    print(f"\n혼동표 {f}% (줄 = 진짜, 칸 = 모델이 부른 종류, 시드 {x.seed.nunique()}개를 더함)"); print(c.to_string())
    both = sorted(((c.loc[a, b] + c.loc[b, a], a, b) for i, a in enumerate(NAMES) for b in NAMES[i+1:]), reverse=True)
    print("서로 헷갈린 횟수(두 방향을 더함), 많은 순:", ", ".join(f"{a}·{b} {n}" for n, a, b in both[:5]))
