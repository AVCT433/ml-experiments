"""04 의 기록으로 6-1~6-4, 8 의 숫자를 다시 세고 그림을 그린다. 학습이 끝난 뒤 따로 돌린다 (GPU 필요 없음)

  git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git
  python analyze_template.py logs DeepPCB ../03-pcb-detection/logs      # 마지막은 견줘 볼 03 의 기록

모두 처음 보는 기판 332장, 기준선은 학습 코드가 val 로 정한 값. 결과를 본 뒤에 한 분석이라 판정에는 쓰지 않는다.
배경 FP(그림에서는 background FP, 기록의 false_alarm)는 불량이 없는 곳을 짚은 것, 놓침(기록의 missed)은 아무것도 짚지 않은 불량이다.
FN = 놓침 + 종류 틀림, FP = 배경 FP + 종류 틀림 + 중복. precision 과 recall 은 이 FP, FN 으로 계산한다.
그래프 글자는 영어다 (Kaggle 기본 글꼴에 한글이 없어서).
"""
import sys
from pathlib import Path
import cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

LOG, PCB, LOG3 = Path(sys.argv[1]), Path(sys.argv[2]) / "PCBData", Path(sys.argv[3]); FIG = LOG.resolve().parent / "figures"; FIG.mkdir(exist_ok=True)
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]; SEEDS, FRACS = (42, 43, 44), (100, 10); ARMS = ("without", "with")
GT, PATH = {}, {}
for name in ("trainval.txt", "test.txt"):
    for l in open(PCB / name):
        if l.strip():
            i, b = l.split(); k = Path(i).stem; PATH[k] = str(PCB / i[:-4])
            GT[k] = [(q[4] - 1, *q[:4]) for q in (list(map(int, r.replace(",", " ").split())) for r in open(PCB / b) if r.strip())]
sp = pd.read_csv(LOG / "splits.csv", dtype=str); new = sp[sp.part == "test_new"].image.tolist(); val = sp[sp.part == "val"].image.tolist(); GRP = dict(zip(sp.image, sp.group))
photo = lambda i, normal=False: cv2.imread(PATH[i] + ("_temp.jpg" if normal else "_test.jpg"), 0)
show = lambda t, x: print(f"\n{t}\n{x.to_string()}")

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w * h)
def inside(p, g):                                              # 예측 상자 p 의 몇 %가 정답 상자 g 안에 있나
    w = min(p[2], g[2]) - max(p[0], g[0]); h = min(p[3], g[3]) - max(p[1], g[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / ((p[2]-p[0])*(p[3]-p[1]))
def match(gt, preds, thr=.33):
    """학습 코드의 count_errors 와 같은 순서로 짝짓는다. 정답마다의 상태와, 배경 FP와 중복을 돌려준다"""
    preds = sorted(preds, key=lambda p: -p[1]); left = list(range(len(gt))); state, rest, fa, dup = {}, [], [], 0
    def best(p, same):
        c = [(iou(gt[g][1:], p[2:]), g) for g in left if gt[g][0] == p[0] or not same]; return max(c)[1] if c and max(c)[0] >= thr else None
    for p in preds:
        g = best(p, True)
        if g is None: rest.append(p)
        else: left.remove(g); state[g] = "hit"
    for p in rest:
        g = best(p, False)
        if g is not None: left.remove(g); state[g] = "wrong"
        elif any(iou(t[1:], p[2:]) >= thr for t in gt): dup += 1
        else: fa.append(p)
    return [state.get(g, "miss") for g in range(len(gt))], fa, dup

def load(log, tag):                                            # {묶음: {사진: [(종류, 확신도, 상자)]}}
    d = pd.read_csv(log / f"preds_{tag}.csv.gz", dtype={"image": str}); d = d[(d.conf >= .05) & d["set"].isin(["test", "val"])]
    return {s: {i: list(g[["cls", "conf", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None)) for i, g in x.groupby("image")} for s, x in d.groupby("set")}
R, R3 = pd.read_csv(LOG / "summary.csv"), pd.read_csv(LOG3 / "summary.csv"); R3 = R3[R3.frac != 30]
THR = {**{(r.arm, r.frac, r.seed): r.threshold for r in R.itertuples()}, **{("03", r.frac, r.seed): r.threshold for r in R3.itertuples()}}
P = {k: load(LOG3, f"f{k[1]}_s{k[2]}") if k[0] == "03" else load(LOG, f"{k[0]}_f{k[1]}_s{k[2]}") for k in THR}
over = lambda k, i, s="test": [p for p in P[k][s].get(i, []) if p[1] >= THR[k]]

# ---------- 1. 불량 하나하나, 배경 FP 하나하나 ----------
G, F = [], []
for k in P:
    n = [0, 0, 0, 0, 0]
    for i in new:
        st, fa, dup = match(GT[i], over(k, i)); G += [(*k, i, g, NAMES[GT[i][g][0]], s) for g, s in enumerate(st)]; F += [(*k, i, NAMES[p[0]], *p[1:]) for p in fa]
        n = [a + b for a, b in zip(n, (st.count("hit"), st.count("wrong"), st.count("miss"), len(fa), dup))]
    r = (R3[(R3.frac == k[1]) & (R3.seed == k[2])] if k[0] == "03" else R[(R.arm == k[0]) & (R.frac == k[1]) & (R.seed == k[2])]).iloc[0]
    assert n == [r.hit_new, r.wrong_type_new, r.missed_new, r.false_alarm_new, r.duplicate_new], k   # 학습 코드가 센 숫자와 같아야 한다
G = pd.DataFrame(G, columns="arm frac seed image k type state".split()); F = pd.DataFrame(F, columns="arm frac seed image type conf x1 y1 x2 y2".split()); G["hit"] = G.state == "hit"; G["group"] = G.image.map(GRP); F["group"] = F.image.map(GRP)
print("12번 모두, 여기서 다시 센 숫자가 학습 코드가 센 숫자와 같다")
pct = lambda v: f"{v.mean() * 100:.1f}"
S = G[G.type == "short"]
show("묶음별 short recall (%)", S.groupby(["frac", "arm", "group"]).hit.agg(pct).unstack())
def gap(i, b):                                                 # 03 의 analyze_errors.py 와 같은 방법: 정상 사진의 정답 상자 안에서 떨어진 두 조각 사이의 가장 좁은 틈
    c = (photo(i, True) < 128)[max(0, b[1]):b[3], max(0, b[0]):b[2]].astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(c, connectivity=8); ids = [k for k in range(1, n) if st[k, 4] >= 20]; o = []
    for k in ids: d = cv2.distanceTransform((lab != k).astype(np.uint8), cv2.DIST_L2, 5); o += [d[lab == j].min() - 1 for j in ids if j > k]
    return min(o) if o else np.nan
u = S[S.group == "group90100"].drop_duplicates(["image", "k"])[["image", "k"]]; u["gap"] = [gap(a.image, GT[a.image][a.k][1:]) for a in u.itertuples()]
x = S.merge(u, on=["image", "k"]); x["narrow"] = np.where(x.gap <= 4, "틈 4픽셀 이하", "그보다 넓음"); show("90100 의 short recall: 틈의 너비별 (%, 괄호는 short 수)", x.groupby(["frac", "arm", "narrow"]).hit.agg(lambda v: f"{pct(v)} ({len(v) // 3})").unstack())
old = S[(S.arm == "03") & (S.frac == 100)].groupby(["image", "k"]).state.agg(lambda v: (v == "miss").all()); old = list(old[old].index)
f = S[S.arm != "03"].set_index(["image", "k"]).loc[old].reset_index().groupby(["frac", "arm", "image", "k"]).hit.sum()
show(f"03 의 900장 모델 셋이 모두 놓친 short {len(old)}개를, 시드 3개 중 몇 개가 찾았나", f.reset_index().groupby(["frac", "arm", "hit"]).size().unstack(fill_value=0))

# 배경 FP 가 나온 자리에서 두 사진이 실제로 다른가: 상자 안에서 값이 다른 부분의 가장 두꺼운 곳 (픽셀). 3픽셀이 안 되면 '거의 같다'고 본다 (가장자리가 1~2픽셀 어긋난 정도)
D = {}
def thick(r):
    if r.image not in D: D[r.image] = (photo(r.image) > 127) != (photo(r.image, True) > 127)
    return 2 * cv2.distanceTransform(np.pad(D[r.image][max(0, int(r.y1)):int(r.y2) + 1, max(0, int(r.x1)):int(r.x2) + 1], 1).astype(np.uint8), cv2.DIST_L2, 5).max()
F["part"] = [any(inside((r.x1, r.y1, r.x2, r.y2), g[1:]) >= .7 for g in GT[r.image]) for r in F.itertuples()]; F["thick"] = [thick(r) for r in F.itertuples()]
F["what"] = np.where(F.part, "정답 상자 안쪽의 일부", np.where(F.thick >= 3, "두 사진이 3픽셀 이상 다름", "두 사진이 거의 같음"))
show("배경 FP 가 나온 자리 (한 번에 평균 개수)", (F.groupby(["frac", "arm", "what"]).size().unstack(fill_value=0) / 3).round(1))
show("배경 FP 의 묶음 (한 번에 평균 개수)", (F.groupby(["frac", "arm", "group"]).size().unstack(fill_value=0) / 3).round(1))

# 기준선을 바꿔 가며
def bigger(p, g): x, y, w, h = (p[2] + p[4]) / 2, (p[3] + p[5]) / 2, (p[4] - p[2]) / 2 * g, (p[5] - p[3]) / 2 * g; return (p[0], p[1], x - w, y - h, x + w, y + h)
def sweep(k, g=1):                                             # g: 상자를 키우는 비율 (6-4)
    o = []
    for t in [round(.05 * n, 2) for n in range(1, 19)]:
        a = [match(GT[i], [bigger(p, g) if g != 1 else p for p in P[k]["test"].get(i, []) if p[1] >= t]) for i in new]; hit = sum(s.count("hit") for s, _, _ in a); said = sum(len([s for s in st if s != "miss"]) + len(fa) + d for st, fa, d in a)
        o.append((*k, t, hit / sum(len(GT[i]) for i in new) * 100, hit / max(said, 1) * 100, sum(len(fa) for _, fa, _ in a)))
    return o
ZC = "arm frac seed threshold recall precision false_alarms".split(); Z = pd.DataFrame([z for k in P for z in sweep(k)], columns=ZC); Z[Z.arm != "03"].round(3).to_csv(LOG / "threshold_sweep.csv", index=False)
def at(a, f, v, Z=Z, col="false_alarms"): return [float(np.interp(v, q.recall, q[col])) if q.recall.min() <= v <= q.recall.max() else np.nan for s in SEEDS for q in [Z[(Z.arm == a) & (Z.frac == f) & (Z.seed == s)].sort_values("recall")]]
print("\n기준선을 옮겨 recall 을 똑같이 맞췄을 때의 배경 FP (시드 42 / 43 / 44). 재 둔 점 사이는 곧은 선으로 잇는다")
for fr, v in ((100, 94), (100, 90), (10, 92), (10, 90)): print(f"  {fr * 9}장, recall {v}%:", {a: [round(z) for z in at(a, fr, v)] + [f"평균 {np.mean(at(a, fr, v)):.1f}"] for a in ARMS}, "precision", {a: [round(z, 1) for z in at(a, fr, v, col="precision")] + [f"평균 {np.mean(at(a, fr, v, col='precision')):.1f}"] for a in ARMS})

# ---------- 2. 상자 크기 ----------
def boxes(k, s):                                               # 확신도 0.3 이상이고 정답과 20% 이상 겹치는 예측: (겹침, 너비 비율, 높이 비율)
    o = []
    for i in (new if s == "test" else val):
        for p in P[k][s].get(i, []):
            if p[1] >= .3:
                v, g = max(((iou(g[1:], p[2:]), g) for g in GT[i]), key=lambda z: z[0])
                if v > .2: o.append((v, (p[4] - p[2]) / (g[3] - g[1]), (p[5] - p[3]) / (g[4] - g[2])))
    return np.array(o)
B = []
for k in P:
    b = boxes(k, "test"); v = boxes(k, "val"); grow = 1 / np.median(np.sqrt(v[:, 1] * v[:, 2])); hit = fa = 0
    for i in new:                                              # 상자를 val 에서 잰 비율만큼 키우고 다시 센다
        q = [(p[0], p[1], *[c + s * h * grow for c, s, h in (((p[2]+p[4])/2, -1, (p[4]-p[2])/2), ((p[3]+p[5])/2, -1, (p[5]-p[3])/2), ((p[2]+p[4])/2, 1, (p[4]-p[2])/2), ((p[3]+p[5])/2, 1, (p[5]-p[3])/2))]) for p in over(k, i)]
        st, a, _ = match(GT[i], q); hit += st.count("hit"); fa += len(a)
    B.append((*k, np.median(b[:, 0]), np.median(b[:, 1]), np.median(b[:, 2]), hit / sum(len(GT[i]) for i in new) * 100, fa))
    if k[1] == 100 and k[0] != "with": ZB = globals().get("ZB", []) + sweep(k, grow)
B = pd.DataFrame(B, columns="arm frac seed 겹침 너비비율 높이비율 키운뒤recall 키운뒤배경FP".split()); show("상자 크기 (1이면 정답과 같은 크기)와, 상자를 키운 뒤 다시 센 값", B.sort_values(["frac", "arm", "seed"]).round(2)); show("시드 평균", B.groupby(["frac", "arm"]).mean(numeric_only=True).drop(columns="seed").round(2))

ZB = pd.DataFrame(ZB, columns=ZC); print("\n색 변형을 켠 03 과 끈 뺌 (6-4): recall 을 똑같이 맞췄을 때의 배경 FP (시드 42 / 43 / 44)")
for t, fr, vs, z in (("900장", 100, (92, 94, 95, 96), Z), ("90장", 10, (88, 90, 91), Z), ("900장, 상자를 val 에서 잰 비율만큼 키움", 100, (92, 94, 95, 96), ZB)):
    for v in vs: print(f"  {t}, recall {v}%:", {a: [round(q) for q in at(a, fr, v, z)] + [f"평균 {np.mean(at(a, fr, v, z)):.1f}"] for a in ("03", "without")})

# ---------- 3. 그림 ----------
TEXT, MUTED, LINE, ORANGE, BLUE, GREEN, RED = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0", "#008a17", "#d92b2b"; COL, LAB = {"without": ORANGE, "with": BLUE}, {"without": "Without normal photo", "with": "With normal photo"}
plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})
def clean(ax):
    ax.tick_params(length=0); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
def save(fig, name): fig.savefig(FIG / name, dpi=130); plt.close(fig); print("저장: figures/" + name)
SIZE = {100: "900 training images", 10: "90 training images"}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, col, mul, title, lim in ((axes[0], "recall_new", 100, "Recall, % (higher is better)", (86, 100.4)), (axes[1], "precision_new", 100, "Precision, % (higher is better)", (86, 100.4)), (axes[2], "false_alarm_new", 1, "Background FP per run (used for the verdict)", (0, 160))):
    for n, fr in enumerate(FRACS):
        for j, a in enumerate(ARMS):
            v = R[(R.arm == a) & (R.frac == fr)].sort_values("seed")[col].to_numpy() * mul; c = n * 2.4 + j
            ax.plot(c + np.array([-.18, 0, .18]), v, "o", ms=8, color=COL[a], mec="white", mew=1.2, zorder=3, label=f"{LAB[a]} (one dot = one seed)" if n == 0 else None); ax.plot([c - .32, c + .32], [v.mean()] * 2, color=TEXT, lw=2, zorder=2)
            ax.text(c + .37, v.mean(), f"{v.mean():.1f}", va="center", fontsize=11)
        if mul == 100: ax.plot([n * 2.4 + 1], [{100: 99, 10: 97.5}[fr] if col == "recall_new" else 99], "D", ms=8, mfc="none", mec=TEXT, mew=1.4, zorder=4, label="Expected before running" if n == 0 else None)
    ax.set_xticks([.5, 2.9], [SIZE[f] for f in FRACS]); ax.set_xlim(-.6, 4.2); ax.set_ylim(*lim); ax.set_title(title, loc="left", fontsize=12.5); ax.grid(axis="y", color=LINE); clean(ax)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=3, frameon=False, fontsize=10); fig.tight_layout(rect=(0, .07, 1, 1)); save(fig, "1_recall_precision.png")

t = (G[G.arm != "03"].groupby(["frac", "arm", "type"]).hit.mean() * 100).unstack(); order = t.loc[(10, "without")].sort_values().index; fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, fr in zip(axes, FRACS):
    for y, c in enumerate(order):
        o, w = t.loc[(fr, "without"), c], t.loc[(fr, "with"), c]; ax.plot([o, w], [y, y], color="#c9c9c9", lw=3, zorder=1)
        ax.plot(o, y, "o", ms=10, color=ORANGE, mec="white", zorder=3, label=LAB["without"] if y == 0 else None); ax.plot(w, y, "o", ms=10, color=BLUE, mec="white", zorder=3, label=LAB["with"] if y == 0 else None)
        ax.text(o - 1, y, f"{o:.1f}", ha="right", va="center", fontsize=10); ax.text(w + 1, y, f"{w:.1f}", ha="left", va="center", fontsize=10)
    ax.set_yticks(range(6), order, fontsize=12, color=TEXT); ax.set_xlim(62, 105); ax.set_xticks(range(70, 101, 10)); ax.set_xlabel("Recall, %"); ax.set_title(SIZE[fr], loc="left", fontsize=12.5); ax.grid(axis="x", color=LINE); clean(ax)
axes[0].invert_yaxis(); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=2, frameon=False, fontsize=10); fig.text(.99, .02, "Mean of 3 seeds. The axis starts at 62%", ha="right", color=MUTED, fontsize=10); fig.tight_layout(rect=(0, .07, 1, 1)); save(fig, "2_recall_by_type.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
for ax, fr in zip(axes, FRACS):
    for a in ARMS:
        m = Z[(Z.arm == a) & (Z.frac == fr) & (Z.threshold <= .8)].groupby("threshold")[["precision", "recall"]].mean(); ax.plot(m.recall, m.precision, color=COL[a], lw=2.2, label=LAB[a] + " (mean of 3 seeds)")
        q = R[(R.arm == a) & (R.frac == fr)]; ax.plot(q.recall_new * 100, q.precision_new * 100, "o", ms=8, color=COL[a], mec="white", mew=1.2, zorder=3, label="Threshold actually used (one dot = one seed)" if a == "with" else None)
    ax.set_xlim(80, 100.3); ax.set_ylim(80, 100.3); ax.set_xticks(range(80, 101, 5)); ax.set_yticks(range(80, 101, 5)); ax.set_xlabel("Recall, %"); ax.set_title(SIZE[fr], loc="left", fontsize=12.5); ax.grid(color=LINE); clean(ax)
axes[0].set_ylabel("Precision, %"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=3, frameon=False, fontsize=10); fig.tight_layout(rect=(0, .07, 1, 1)); save(fig, "3_precision_recall.png")

def crop(ax, i, b, normal=False, title="", green=(), red=(), h=52):
    cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2); c = cv2.copyMakeBorder(photo(i, normal), h, h, h, h, cv2.BORDER_CONSTANT, value=150)[cy:cy + 2 * h, cx:cx + 2 * h]
    ax.imshow(c, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_xlim(-.5, 2 * h - .5); ax.set_ylim(2 * h - .5, -.5); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10, loc="left")
    for bs, col, ls in ((green, GREEN, "-"), (red, RED, (0, (4, 2)))):
        for q in bs: ax.add_patch(plt.Rectangle((q[0] - cx + h, q[1] - cy + h), q[2] - q[0], q[3] - q[1], fill=False, ec=col, ls=ls, lw=2.2))
    for s in ax.spines.values(): s.set_color("#b8b8b8")
real = lambda i: [g[1:] for g in GT[i]]
pick = lambda c, n=3: [c[int((j + .5) * len(c) / n)] for j in range(n)]                                   # 골라 담지 않으려고, 이름순으로 늘어놓고 고르게 뽑는다
w9 = S[(S.arm == "with") & (S.frac == 100)].groupby(["image", "k"]).agg(hit=("hit", "sum"), miss=("state", lambda v: (v == "miss").all()))
A = [z for z in old if w9.hit[z] == 3]; M = sorted(w9[w9.miss].index)
W = F[(F.arm == "with") & (F.frac == 100)].sort_values(["image", "x1"]); kinds = [("정답 상자 안쪽의 일부", "Part of one big answer box"), ("두 사진이 3픽셀 이상 다름", "The two photos differ here"), ("두 사진이 거의 같음", "Almost no difference here")]
fig, axes = plt.subplots(3, 6, figsize=(14.5, 9.4))
for r, Q in enumerate((A, M)):
    for n, (i, g) in enumerate(pick(Q)):
        b = GT[i][g][1:]; crop(axes[r, 2 * n], i, b, False, "Inspected photo", real(i), [p[2:] for p in over(("with", 100, 42), i)]); crop(axes[r, 2 * n + 1], i, b, True, "Normal photo, same place")
for n, (k, t) in enumerate(kinds):
    q = W[W.what == k]; q = q.iloc[len(q) // 2]; b = (q.x1, q.y1, q.x2, q.y2); print("그림 4 C:", k, q.image, q.seed, q.type, round(q.conf, 2)); crop(axes[2, 2 * n], q.image, b, False, t, real(q.image), [b]); crop(axes[2, 2 * n + 1], q.image, b, True, "Normal photo, same place")
fig.tight_layout(rect=(0, .02, 1, .93), h_pad=4.2)
for r, t in enumerate((f"A. Shorts that all 3 models of experiment 03 missed, now found by all 3 seeds ({len(A)} of {len(old)}; 3 shown)", f"B. Shorts that all 3 seeds still miss with the normal photo ({len(M)}; 3 shown)", "C. What the remaining background FP look like")): fig.text(.008, axes[r, 0].get_position().y1 + .032, t, fontsize=12, weight="bold")
fig.text(.008, .985, "900 training images, with the normal photo. Green = answer. Red dashed = what the model said (rows A and B: seed 42)", fontsize=10, color=MUTED, va="top"); fig.text(.99, .008, "Images: DeepPCB (Tang et al.)", ha="right", fontsize=9, color=MUTED); save(fig, "4_examples.png")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), width_ratios=(1.7, 1, 1)); ax = axes[0]; name = {"03": "Experiment 03\n(color changes on)", "without": "Without\nnormal photo", "with": "With\nnormal photo"}
for n, a in enumerate(name):
    for j, (fr, mk) in enumerate(((100, "o"), (10, "s"))):
        v = B[(B.arm == a) & (B.frac == fr)].sort_values("seed"); v = np.sqrt(v["너비비율"] * v["높이비율"]).to_numpy() * 100; c = n * 2 + j * .8; col = MUTED if a == "03" else COL[a]
        ax.plot(c + np.array([-.12, 0, .12]), v, mk, ms=8, mfc=col if fr == 100 else "white", mec=col, mew=1.6, label=SIZE[fr] if n == 0 else None); ax.text(c, v.min() - 1.4, f"{v.mean():.0f}%", ha="center", va="top", fontsize=10.5)
ax.axhline(100, color=TEXT, lw=1); ax.text(5.1, 100.4, "same size as the answer", ha="right", fontsize=9.5, color=MUTED); ax.set_xticks([.4, 2.4, 4.4], name.values(), color=TEXT); ax.set_ylim(70, 103); ax.set_xlim(-.5, 5.2); ax.set_title("Size of the predicted box, % of the answer box", loc="left", fontsize=12); ax.grid(axis="y", color=LINE); clean(ax); ax.legend(frameon=False, loc="lower right", fontsize=10)
i, g = pick([(i, g) for i in new for g, t in enumerate(GT[i]) if 60 < t[1] and t[3] < 580 and 60 < t[2] and t[4] < 580 and all(any(p[0] == t[0] and iou(t[1:], p[2:]) >= .33 for p in over(("without", f, 42), i)) for f in FRACS)], 1)[0]
for ax, fr in zip(axes[1:], FRACS): crop(ax, i, GT[i][g][1:], False, f"Without, {SIZE[fr]}", real(i), [p[2:] for p in over(("without", fr, 42), i)], h=40)
fig.text(.99, .01, "Green = answer, red dashed = model (seed 42). Image: DeepPCB (Tang et al.)", ha="right", fontsize=9, color=MUTED); fig.tight_layout(rect=(0, .03, 1, 1)); save(fig, "5_box_size.png")

# ---------- 4. 오류를 더 나눠 세기 (6-3) ----------
C = []                                                         # 종류 틀림(진짜, 부른 종류)과 중복(부른 종류)
for k in P:
    for i in new:
        left = list(range(len(GT[i]))); rest = []
        def best(p, same): c = [(iou(GT[i][g][1:], p[2:]), g) for g in left if GT[i][g][0] == p[0] or not same]; return max(c)[1] if c and max(c)[0] >= .33 else None
        for p in sorted(over(k, i), key=lambda p: -p[1]):
            g = best(p, True); left.remove(g) if g is not None else rest.append(p)
        for p in rest:
            g = best(p, False)
            if g is not None: left.remove(g); C.append((*k, "종류 틀림", NAMES[GT[i][g][0]], NAMES[p[0]]))
            elif any(iou(t[1:], p[2:]) >= .33 for t in GT[i]): C.append((*k, "중복", NAMES[max(GT[i], key=lambda t: iou(t[1:], p[2:]))[0]], NAMES[p[0]]))
C = pd.DataFrame(C, columns="arm frac seed kind real said".split()); three = lambda x: (x / 3).round(1)
for kind, x, by in (("놓침 (진짜 종류)", G[G.state == "miss"], "type"), ("종류 틀림 (진짜 종류)", C[C.kind == "종류 틀림"], "real"), ("배경 FP (부른 종류)", F, "type"), ("중복 (부른 종류)", C[C.kind == "중복"], "said")):
    t = x.groupby(["frac", "arm", by]).size().unstack(fill_value=0).reindex(columns=NAMES, fill_value=0) / 3; t["합"] = t.sum(axis=1); show(kind + ": 한 번에 평균 개수", t.round(1))
for (fr, a), x in C[(C.arm != "03") & (C.kind == "종류 틀림")].groupby(["frac", "arm"]): show(f"종류 혼동 {fr * 9}장 {a} (줄 = 진짜, 칸 = 부른 종류, 시드 3개 합)", pd.crosstab(x.real, x.said).reindex(index=NAMES, columns=NAMES, fill_value=0))

n_img, n_def = pd.Series(new).map(GRP).value_counts().sort_index(), G[(G.arm == "with") & (G.frac == 100) & (G.seed == 42)].groupby("group").size(); print("\n묶음별 사진 수", n_img.to_dict(), "불량 수", n_def.to_dict())
bad = G[~G.hit].groupby(["frac", "arm", "group"]).size().unstack(fill_value=0) / 3; al = F.groupby(["frac", "arm", "group"]).size().unstack(fill_value=0).reindex(columns=n_img.index, fill_value=0) / 3
for t, x, n in (("FN (놓침 + 종류 틀림)", bad, n_def), ("배경 FP", al, n_img)): show(t + ": 한 번에 평균 개수", x.round(1)); show(t + ": 전체에서 차지하는 몫 (%)", (x.div(x.sum(axis=1), axis=0) * 100).round(0)); show(t + (": 불량 100개당" if n is n_def else ": 사진 100장당"), (x / n * 100).round(1))
show("FN: short 를 뺀 불량 100개당", (lambda x: (100 - x.hit.mean() * 100).unstack().round(1))(G[G.type != "short"].groupby(["frac", "arm", "group"])))
q = F[F.group == "group90100"]; show("90100 묶음의 배경 FP: 시드별 개수", q.groupby(["frac", "arm", "seed"]).size().unstack(fill_value=0)); show("90100 묶음의 배경 FP: 두 사진이 다른 정도로 나눈 시드별 개수", q.groupby(["frac", "arm", "what", "seed"]).size().unstack(fill_value=0).assign(평균=lambda x: x.mean(axis=1).round(1)))
g = G.groupby(["arm", "frac", "group", "type"]).hit.agg(defects_x3seeds="size", found="sum").reset_index(); g = g.merge(F.groupby(["arm", "frac", "group", "type"]).size().rename("false_alarms").reset_index(), how="left").fillna({"false_alarms": 0}); g.false_alarms = g.false_alarms.astype(int); g.to_csv(LOG / "errors_by_group.csv", index=False)
print("\n사진 몇 장에 몰려 있나")
for t, x in (("FN", G[~G.hit]), ("배경 FP", F)):
    for (fr, a), q in x[x.arm != "03"].groupby(["frac", "arm"]): v = q.groupby("image").size().sort_values(ascending=False); print(f"  {t} {fr * 9}장 {a}: 332장 중 {len(v)}장에서 나옴, 절반이 {int((v.cumsum() < v.sum() / 2).sum() + 1)}장에 몰림. 가장 많은 사진 {(v.head(3) / 3).round(1).to_dict()}")

one = G[(G.arm == "with") & (G.frac == 100) & (G.seed == 42)][["image", "k"]]; box = [GT[i][k][1:] for i, k in zip(one.image, one.k)]
def pieces(i, b, m=30): c = (photo(i, True) < 128)[max(0, b[1] - m):b[3] + m, max(0, b[0] - m):b[2] + m].astype(np.uint8); return int((cv2.connectedComponentsWithStats(c, connectivity=8)[2][1:, 4] >= 20).sum())
class Box: pass
def change(i, b): r = Box(); r.image = i; r.x1, r.y1, r.x2, r.y2 = b; return thick(r)
mid = lambda t: np.array([(t[1] + t[3]) / 2, (t[2] + t[4]) / 2])
one = one.assign(side=[max(b[2] - b[0], b[3] - b[1]) for b in box], thickness=[change(i, b) for i, b in zip(one.image, box)], pieces=[pieces(i, b) for i, b in zip(one.image, box)], near=[min([np.hypot(*(mid(GT[i][k]) - mid(t))) for j, t in enumerate(GT[i]) if j != k], default=999) for i, k in zip(one.image, one.k)])
H = G.merge(one, on=["image", "k"])
for c, t, edges in (("side", "상자의 긴 변 (픽셀)", [0, 33, 39, 45, 999]), ("thickness", "정상 사진과 실제로 달라진 부분의 두께 (픽셀)", [-1, 6, 10, 13, 99]), ("pieces", "둘레 30픽셀 안의 배선, 패드 조각 수", [-1, 2, 3, 5, 99]), ("near", "가장 가까운 다른 불량까지의 거리 (픽셀)", [0, 60, 100, 999])):
    for w, x in (("모든 종류", H), ("short 를 뺀 다섯 종류", H[H.type != "short"])): show(f"recall: {t}, {w} (%, 괄호는 불량 수)", x.assign(b=pd.cut(x[c], edges)).groupby(["frac", "arm", "b"], observed=True).hit.agg(lambda v: f"{pct(v)} ({len(v) // 3})").unstack())

print("\n정상 사진을 넣어 고쳐진 것과 새로 생긴 것")
def places(D):                                                 # 겹치는 배경 FP를 한 자리로 묶는다: [사진, 상자, 배경 FP 를 낸 시드들, 종류]
    o = []
    for r in D.sort_values(["image", "seed"]).itertuples():
        b = (r.x1, r.y1, r.x2, r.y2); q = next((q for q in o if q[0] == r.image and iou(q[1], b) > .2), None)
        if q: q[2].add(r.seed)
        else: o.append([r.image, b, {r.seed}, r.type])
    return o
for fr in FRACS:
    x = G[G.frac == fr].pivot_table(index=["image", "k", "seed"], columns="arm", values="hit", aggfunc="first").astype(bool).reset_index(); c = x.groupby(["image", "k"])[["without", "with"]].sum()
    print(f"  {fr * 9}장 불량: 같은 시드끼리 고쳐짐 {(~x['without'] & x['with']).groupby(x.seed).sum().tolist()}, 새로 못 찾음 {(x['without'] & ~x['with']).groupby(x.seed).sum().tolist()} | 시드 3개 모두에서 고쳐짐 {((c['without'] == 0) & (c['with'] == 3)).sum()}개, 모두에서 새로 못 찾음 {((c['without'] == 3) & (c['with'] == 0)).sum()}개, 어느 쪽도 한 번도 못 찾음 {((c['without'] == 0) & (c['with'] == 0)).sum()}개")
    s = {a: places(F[(F.arm == a) & (F.frac == fr)]) for a in ARMS}; also = lambda q, L: any(q[0] == z[0] and iou(q[1], z[1]) > .2 for z in L); gone, born = [q for q in s["without"] if not also(q, s["with"])], [q for q in s["with"] if not also(q, s["without"])]
    cnt = lambda L: pd.Series([len(q[2]) for q in L]).value_counts().reindex([1, 2, 3], fill_value=0).tolist(); print(f"  {fr * 9}장 배경 FP 자리: 뺌 {len(s['without'])}곳, 넣음 {len(s['with'])}곳 | 없어짐 {len(gone)}곳 (배경 FP 를 낸 시드 수 1/2/3: {cnt(gone)}), 남음 {len(s['with']) - len(born)}곳, 새로 생김 {len(born)}곳 ({cnt(born)})")
    if fr == 100: again = [q for q in s["with"] if len(q[2]) == 3]

fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2)); wrong = C[C.kind == "종류 틀림"].groupby(["frac", "arm", "real"]).size().unstack(fill_value=0).reindex(columns=NAMES, fill_value=0) / 3
nf = G[~G.hit].groupby(["frac", "arm", "type"]).size().unstack(fill_value=0).reindex(columns=NAMES, fill_value=0) / 3; fa = F.groupby(["frac", "arm", "type"]).size().unstack(fill_value=0).reindex(columns=NAMES, fill_value=0) / 3; order = nf.loc[(10, "without")].sort_values(ascending=False).index
def bars(ax, t, cols, arms, title, top, names=LAB):
    w = .8 / len(arms)
    for j, a in enumerate(arms):
        for n, c in enumerate(cols): v = t.loc[a, c]; ax.bar(n + (j - (len(arms) - 1) / 2) * w, v, w * .92, color="#9a9a9a" if a == "03" else COL[a], label=names[a] if n == 0 else None); ax.text(n + (j - (len(arms) - 1) / 2) * w, v + top * .012, f"{v:.0f}" if v >= 9.95 else f"{v:.1f}", ha="center", fontsize=9)
    ax.set_ylim(0, top); ax.set_title(title, loc="left", fontsize=11.5); ax.grid(axis="y", color=LINE); clean(ax)
for r, fr in enumerate(FRACS):
    bars(axes[r, 0], nf.loc[fr], order, ARMS, f"Defects not found (FN), {SIZE[fr]}", 112); bars(axes[r, 1], fa.loc[fr], order, ARMS, f"Background FP, {SIZE[fr]}", 56)
    for ax in axes[r]: ax.set_xticks(range(6), order, color=TEXT)
h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=2, frameon=False, fontsize=10); fig.text(.99, .015, "Average count per run (3 seeds). Left and right use different scales", ha="right", color=MUTED, fontsize=9); fig.tight_layout(rect=(0, .04, 1, 1), h_pad=2); save(fig, "6_errors_by_type.png")

fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2)); three_arms = ("03", *ARMS); LAB3 = {"03": "03: no normal photo, color changes ON", "without": "04: no normal photo, color changes OFF", "with": "04: WITH normal photo, color changes OFF"}
for r, fr in enumerate(FRACS):
    bars(axes[r, 0], (bad / n_def * 100).loc[fr], n_def.index, three_arms, f"FN per 100 defects, {SIZE[fr]}", 24, LAB3); bars(axes[r, 1], al.loc[fr], n_def.index, three_arms, f"Background FP per run, {SIZE[fr]}", 84, LAB3)
    for ax in axes[r]: ax.set_xticks(range(4), [f"{g[5:]}\n{n_img[g]} photos\n{n_def[g]} defects" for g in n_def.index], color=TEXT, fontsize=9.5)
h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=3, frameon=False, fontsize=10); fig.tight_layout(rect=(0, .04, 1, 1), h_pad=2); save(fig, "7_errors_by_group.png")

# 되풀이되는 오류는 수가 적어 하나씩 눈으로 보고 나눴다 (넣음, 900장, 시드 3개 모두). 이름은 사진 번호와 정답 순서 / 사진 번호와 상자 왼쪽 위
WHY = {("12100003", 0): "Whole line missing", ("12100003", 1): "Whole line missing", ("12100003", 2): "Whole line missing", ("90100026", 0): "Whole line missing", ("90100009", 6): "Several shorts in one box", ("90100012", 7): "Several shorts in one box",
       ("12100157", 1): "Found, wrong type", ("90100004", 5): "Found, wrong type", ("12100147", 2): "Looks like a cut (open)", ("90100001", 3): "NEW miss: thin tail"}
c = G[(G.arm == "with") & (G.frac == 100)].groupby(["image", "k"]).hit.sum(); never = list(c[c == 0].index); rank = ["Whole line missing", "Joined in a tight place", "Several shorts in one box", "Found, wrong type", "Looks like a cut (open)", "NEW miss: thin tail"]
print("\n시드 3개 모두 못 찾음:", [(i, k, NAMES[GT[i][k][0]]) for i, k in never]); never = sorted(never, key=lambda z: (rank.index(WHY.get(z, rank[1])), z)); print(pd.Series([WHY.get(z, rank[1]) for z in never]).value_counts().to_dict())
FAWHY = {("12100164", 196): "Looks real, no answer", ("90100011", 280): "Looks real, no answer", ("90100026", 325): "Looks real, no answer", ("90100046", 154): "Dot on the NORMAL photo"}
kind = lambda q: FAWHY.get((q[0], round(q[1][0])), "Several shorts in one box" if any(inside(q[1], t[1:]) >= .7 for t in GT[q[0]]) else "Edges do not line up"); fr_ = ["Several shorts in one box", "Looks real, no answer", "Dot on the NORMAL photo", "Edges do not line up"]
again = sorted(again, key=lambda q: (fr_.index(kind(q)), q[0], q[1])); print(f"900장 넣음 배경 FP {len(F[(F.arm == 'with') & (F.frac == 100)])}개(시드 3개 합) 중 되풀이된 자리에서 나온 것 {sum(any(z.image == q[0] and iou((z.x1, z.y1, z.x2, z.y2), q[1]) > .2 for q in again) for z in F[(F.arm == 'with') & (F.frac == 100)].itertuples())}개"); print("시드 3개 모두 낸 배경 FP 자리:", len(again), pd.Series([kind(q) for q in again]).value_counts().to_dict())
def sheet(items, name, head):
    rows = -(-len(items) // 4); fig, axes = plt.subplots(rows, 8, figsize=(17, 2.7 * rows + .7)); [a.axis("off") for a in axes.flat]
    for n, (i, b, t, red, bold) in enumerate(items):
        a = axes[n // 4, 2 * (n % 4):2 * (n % 4) + 2]; [x.axis("on") for x in a]; crop(a[0], i, b, False, t, real(i), red, h=46); crop(a[1], i, b, True, "Normal photo", h=46); a[0].title.set_fontweight("bold" if bold else "normal")
    fig.text(.006, .985, head + " Left = inspected, right = normal photo of the same place. Green = answer, red dashed = model. Images: DeepPCB (Tang et al.)", fontsize=11, color=MUTED, va="top"); fig.tight_layout(rect=(0, 0, 1, .965)); save(fig, name)
sheet([(i, GT[i][k][1:], f"{NAMES[GT[i][k][0]]}\n{WHY.get((i, k), rank[1])}", [p[2:] for p in over(("with", 100, 42), i)], "NEW" in WHY.get((i, k), "")) for i, k in never], "8_always_missed.png", f"All {len(never)} defects that no seed found (900 images, with normal photo; red = seed 42).")
sheet([(q[0], q[1], f'"{q[3]}"\n{kind(q)}', [q[1]], False) for q in again], "9_repeated_fp.png", f"All {len(again)} places where every seed gave a background FP (900 images, with normal photo).")

# ---------- 5. 색 변형과 학습 손실 (2, 6-4), 배경 FP 세 가지 (8) ----------
CV = {(a, f, s): pd.read_csv(LOG / f"curve_{a}_f{f}_s{s}.csv") for a in ARMS for f in FRACS for s in SEEDS}
print("\n마지막 에폭의 상자 손실 (시드 42 / 43 / 44): 학습, val"); [print(f"  {f * 9}장 {a}:", [round(float(CV[a, f, s]["train/box_loss"].iloc[-1]), 2) for s in SEEDS], [round(float(CV[a, f, s]["val/box_loss"].iloc[-1]), 2) for s in SEEDS]) for f in FRACS for a in ARMS]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), width_ratios=(1.5, 1), sharey=True)
for f in FRACS:
    for a in ARMS:
        t = pd.concat([CV[a, f, s]["train/box_loss"] for s in SEEDS], axis=1).mean(axis=1); e = [t.iloc[-1], np.mean([CV[a, f, s]["val/box_loss"].iloc[-1] for s in SEEDS])]; ls = "-" if f == 100 else (0, (4, 2))
        axes[0].plot(range(1, 51), t, color=COL[a], ls=ls, lw=2, label=f"{LAB[a]}, {f * 9} images"); axes[1].plot([0, 1], e, color=COL[a], ls=ls, lw=2, marker="o", ms=8, mec="white"); axes[1].text(1.06, e[1], f"{e[1]:.2f}", va="center", fontsize=10)
        if a == "without": axes[1].text(-.06, e[0], f"{e[0]:.2f}", ha="right", va="center", fontsize=10)
axes[0].axvline(40.5, color="#b8b8b8", lw=1); axes[0].text(40, 2.35, "4-photo mosaic off from epoch 41", ha="right", color=MUTED, fontsize=9.5)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Box loss (lower is better)"); axes[0].set_title("Training photos, every epoch", loc="left", fontsize=12); axes[1].set_title("Last epoch only", loc="left", fontsize=12); axes[1].set_xticks([0, 1], ["Training photos", "Val photos"], color=TEXT); axes[1].set_xlim(-.35, 1.35); axes[0].set_ylim(0, 2.6)
for ax in axes: ax.grid(axis="y", color=LINE); clean(ax)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=4, frameon=False, fontsize=9.5); fig.tight_layout(rect=(0, .07, 1, 1)); save(fig, "10_loss.png")

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9)); c = photo("90100022", False)[300:480, 460:640]
for ax, v in zip(axes, (1, .8, .6)): ax.imshow((c * v).astype(np.uint8), cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("Original" if v == 1 else f"Brightness x{v}", loc="left", fontsize=11)
fig.text(.99, .015, "Image: DeepPCB (Tang et al.)", ha="right", color=MUTED, fontsize=9); fig.tight_layout(rect=(0, .04, 1, 1)); save(fig, "0d_brightness.png")

fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.5))        # 셋 다 900장 모델이 실제로 낸 배경 FP: 03 시드 44, 넣음 시드 42, 넣음 시드 44
def alarm(a, s, i, x): q = F[(F.arm == a) & (F.frac == 100) & (F.seed == s) & (F.image == i)]; z = q.iloc[(q.x1 - x).abs().argmin()]; return (z.x1, z.y1, z.x2, z.y2)
for n, (i, b, t) in enumerate((("90100022", alarm("03", 44, "90100022", 509), "1. Same as normal"), ("90100026", alarm("with", 42, "90100026", 325), "2. Really different"), ("90100026", alarm("with", 44, "90100026", 14), "3. Only shifted a little"))):
    crop(axes[0, n], i, b, True, t, red=[b], h=45); crop(axes[1, n], i, b, False, "", real(i), [b], h=45)
axes[0, 0].set_ylabel("Normal photo", fontsize=11); axes[1, 0].set_ylabel("Inspected photo", fontsize=11); fig.text(.99, .012, "Red dashed = background FP. Images: DeepPCB (Tang et al.)", ha="right", color=MUTED, fontsize=9.5); fig.tight_layout(rect=(0, .03, 1, 1)); save(fig, "11_three_kinds.png")
print("\n정답이 없는데 불량처럼 보이는 세 자리를 같은 종류로 부른 모델 수 (모델 3개씩)")
for i, x, t in (("90100026", 325, "open"), ("12100164", 196, "short"), ("90100011", 280, "spur")):
    b = alarm("with", 42, i, x); q = F[(F.image == i) & (F.type == t)]; q = q[[iou((z.x1, z.y1, z.x2, z.y2), b) > .2 for z in q.itertuples()]]; print(f"  {i} {t}:", {f"{f * 9}장 {a}": int(q[(q.arm == a) & (q.frac == f)].seed.nunique()) for f in FRACS for a in ("03", *ARMS)})

# ---------- 6. 상자가 작은 것은 불량만 정밀하게 잡아서인가 (6-2) ----------
side = lambda b: np.sqrt((b[2] - b[0]) * (b[3] - b[1]))
def near(k):                                                   # 정답과 가운데가 8픽셀 안으로 맞는 예측 상자: {(사진, 정답 순서): 상자}
    o = {}
    for i in new:
        q = over(k, i)
        for n, g in enumerate(GT[i] if q else []):
            d = [max(abs((p[2] + p[4] - g[1] - g[3]) / 2), abs((p[3] + p[5] - g[2] - g[4]) / 2)) for p in q]; j = int(np.argmin(d))
            if d[j] <= 8: o[i, n] = np.array(q[j][2:], float)
    return o
def lump(i, n):                                                # 정답 상자 안에서 두 사진이 다른 가장 큰 덩어리. 얇은 선 가장자리는 먼저 지운다
    x1, y1, x2, y2 = map(int, GT[i][n][1:]); m = ((photo(i) > 127) != (photo(i, True) > 127)).astype(np.uint8)
    c, l, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))[y1:y2, x1:x2])
    if c < 2 or st[1:, 4].max() < 20: return None
    ys, xs = np.nonzero(l == 1 + st[1:, 4].argmax()); return ys + y1, xs + x1
keys = [(a, 100, s) for a in ("03", "without", "with") for s in SEEDS]; O = {k: near(k) for k in keys}; both = sorted(set.intersection(*[set(o) for o in O.values()])); L = {c: lump(*c) for c in both}; use = [c for c in both if L[c] is not None]
gt = np.array([GT[i][n][1:] for i, n in use], float); gs = np.array([side(b) for b in gt]); ls = np.array([side((L[c][1].min(), L[c][0].min(), L[c][1].max() + 1, L[c][0].max() + 1)) for c in use])
print(f"\n상자와 불량 덩어리 (900장): 9개 모델이 모두 찾은 불량 {len(both)}개 중 덩어리를 잴 수 있던 {len(use)}개. 덩어리는 정답 상자의 {np.median(ls / gs) * 100:.0f}% (한 변)")
bins = pd.qcut(gs, 12, labels=False, duplicates="drop"); small, large = np.zeros(len(gs), bool), np.zeros(len(gs), bool)
for b in np.unique(bins): q = np.quantile(ls[bins == b], [1 / 3, 2 / 3]); small |= (bins == b) & (ls <= q[0]); large |= (bins == b) & (ls > q[1])
print(f"  정답 상자 크기가 비슷한 것끼리 모아 불량이 작은 3분의 1과 큰 3분의 1: 덩어리 {ls[small].mean():.1f} / {ls[large].mean():.1f} 픽셀, 정답 상자 {gs[small].mean():.1f} / {gs[large].mean():.1f} 픽셀")
def line(name, bx):
    ps = np.array([side(b) for b in bx]); y = [((L[c][0] >= b[1] - .5) & (L[c][0] < b[3] + .5) & (L[c][1] >= b[0] - .5) & (L[c][1] < b[2] + .5)).mean() for b, c in zip(bx, use)]
    return {"": name, "상자/정답": np.median(ps / gs), "상자/덩어리": np.median(ps / ls), "크기 상관": np.corrcoef(ps / gs, ls / gs)[0, 1], "불량 작을 때 상자": ps[small].mean(), "불량 클 때 상자": ps[large].mean(), "10% 넘게 잘림": sum(v < .9 for v in y), "한쪽에서 줄어든 픽셀": np.median((bx - gt) * [1, 1, -1, -1])}
rows = [line(f"{a} {s}", np.array([O[a, f, s][c] for c in use])) for a, f, s in keys]
for s in SEEDS:                                                # 견줘 볼 것: 03 의 상자를 불량을 보지 않고 네 쪽에서 똑같은 픽셀만큼 줄여 뺌과 같은 크기로 만든다
    b, w = np.array([O["03", 100, s][c] for c in use]), np.array([O["without", 100, s][c] for c in use]); d = np.median([(side(x) - side(z)) / 2 for x, z in zip(b, w)]); rows.append(line(f"03 {s} 네 쪽을 {d:.1f}픽셀씩 줄임", b + np.array([d, d, -d, -d])))
print(pd.DataFrame(rows).round(2).to_string(index=False))
