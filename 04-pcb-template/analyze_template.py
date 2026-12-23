"""04 의 기록으로 6-1, 6-2 의 숫자를 다시 세고 그림을 그린다. 학습이 끝난 뒤 따로 돌린다 (GPU 필요 없음)

  git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git
  python analyze_template.py logs DeepPCB ../03-pcb-detection/logs      # 마지막은 견줘 볼 03 의 기록

모두 처음 보는 기판 332장, 기준선은 학습 코드가 val 로 정한 값. 결과를 본 뒤에 한 분석이라 판정에는 쓰지 않는다.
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
    """학습 코드의 count_errors 와 같은 순서로 짝짓는다. 정답마다의 상태와, 헛경보와 중복을 돌려준다"""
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

# ---------- 1. 불량 하나하나, 헛경보 하나하나 ----------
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

# 헛경보가 울린 자리에서 두 사진이 실제로 다른가: 상자 안에서 값이 다른 부분의 가장 두꺼운 곳 (픽셀). 3픽셀이 안 되면 '거의 같다'고 본다 (가장자리가 1~2픽셀 어긋난 정도)
D = {}
def thick(r):
    if r.image not in D: D[r.image] = (photo(r.image) > 127) != (photo(r.image, True) > 127)
    return 2 * cv2.distanceTransform(np.pad(D[r.image][max(0, int(r.y1)):int(r.y2) + 1, max(0, int(r.x1)):int(r.x2) + 1], 1).astype(np.uint8), cv2.DIST_L2, 5).max()
F["part"] = [any(inside((r.x1, r.y1, r.x2, r.y2), g[1:]) >= .7 for g in GT[r.image]) for r in F.itertuples()]; F["thick"] = [thick(r) for r in F.itertuples()]
F["what"] = np.where(F.part, "정답 상자 안쪽의 일부", np.where(F.thick >= 3, "두 사진이 3픽셀 이상 다름", "두 사진이 거의 같음"))
show("헛경보가 울린 자리 (한 번에 평균 개수)", (F.groupby(["frac", "arm", "what"]).size().unstack(fill_value=0) / 3).round(1))
show("헛경보의 묶음 (한 번에 평균 개수)", (F.groupby(["frac", "arm", "group"]).size().unstack(fill_value=0) / 3).round(1))

# 기준선을 바꿔 가며
rows = []
for k in [k for k in P if k[0] != "03"]:
    for t in [round(.05 * n, 2) for n in range(1, 19)]:
        a = [match(GT[i], [p for p in P[k]["test"].get(i, []) if p[1] >= t]) for i in new]; hit = sum(s.count("hit") for s, _, _ in a); said = sum(len([s for s in st if s != "miss"]) + len(fa) + d for st, fa, d in a)
        rows.append((*k, t, hit / sum(len(GT[i]) for i in new) * 100, hit / max(said, 1) * 100, sum(len(fa) for _, fa, _ in a)))
Z = pd.DataFrame(rows, columns="arm frac seed threshold recall precision false_alarms".split()); Z.round(3).to_csv(LOG / "threshold_sweep.csv", index=False)
def at(a, f, v): return [float(np.interp(v, q.recall, q.false_alarms)) if q.recall.min() <= v <= q.recall.max() else np.nan for s in SEEDS for q in [Z[(Z.arm == a) & (Z.frac == f) & (Z.seed == s)].sort_values("recall")]]
print("\n기준선을 옮겨 recall 을 똑같이 맞췄을 때의 헛경보 (시드 42 / 43 / 44). 재 둔 점 사이는 곧은 선으로 잇는다")
for fr, v in ((100, 94), (100, 90), (10, 92), (10, 90)): print(f"  {fr * 9}장, recall {v}%:", {a: [round(z) for z in at(a, fr, v)] + [f"평균 {np.mean(at(a, fr, v)):.1f}"] for a in ARMS})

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
B = pd.DataFrame(B, columns="arm frac seed 겹침 너비비율 높이비율 키운뒤recall 키운뒤헛경보".split()); show("상자 크기 (1이면 정답과 같은 크기)와, 상자를 키운 뒤 다시 센 값", B.sort_values(["frac", "arm", "seed"]).round(2)); show("시드 평균", B.groupby(["frac", "arm"]).mean(numeric_only=True).drop(columns="seed").round(2))

# ---------- 3. 그림 ----------
TEXT, MUTED, LINE, ORANGE, BLUE, GREEN, RED = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0", "#008a17", "#d92b2b"; COL, LAB = {"without": ORANGE, "with": BLUE}, {"without": "Without normal photo", "with": "With normal photo"}
plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})
def clean(ax):
    ax.tick_params(length=0); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
def save(fig, name): fig.savefig(FIG / name, dpi=130); plt.close(fig); print("저장: figures/" + name)
SIZE = {100: "900 training images", 10: "90 training images"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, col, mul, title, lim in ((axes[0], "recall_new", 100, "Recall, % (higher is better)", (86, 100.4)), (axes[1], "false_alarm_new", 1, "False alarms per run (lower is better)", (0, 160))):
    for n, fr in enumerate(FRACS):
        for j, a in enumerate(ARMS):
            v = R[(R.arm == a) & (R.frac == fr)].sort_values("seed")[col].to_numpy() * mul; c = n * 2.4 + j
            ax.plot(c + np.array([-.18, 0, .18]), v, "o", ms=8, color=COL[a], mec="white", mew=1.2, zorder=3, label=f"{LAB[a]} (one dot = one seed)" if n == 0 else None); ax.plot([c - .32, c + .32], [v.mean()] * 2, color=TEXT, lw=2, zorder=2)
            ax.text(c + .37, v.mean(), f"{v.mean():.1f}", va="center", fontsize=11)
        if col == "recall_new": ax.plot([n * 2.4 + 1], [{100: 99, 10: 97.5}[fr]], "D", ms=8, mfc="none", mec=TEXT, mew=1.4, zorder=4, label="Expected before running" if n == 0 else None)
    ax.set_xticks([.5, 2.9], [SIZE[f] for f in FRACS]); ax.set_xlim(-.6, 4.2); ax.set_ylim(*lim); ax.set_title(title, loc="left", fontsize=12.5); ax.grid(axis="y", color=LINE); clean(ax)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=3, frameon=False, fontsize=10); fig.tight_layout(rect=(0, .07, 1, 1)); save(fig, "1_recall_false_alarms.png")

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
        m = Z[(Z.arm == a) & (Z.frac == fr) & (Z.threshold <= .8)].groupby("threshold")[["false_alarms", "recall"]].mean(); ax.plot(m.false_alarms, m.recall, color=COL[a], lw=2.2, label=LAB[a] + " (mean of 3 seeds)")
        q = R[(R.arm == a) & (R.frac == fr)]; ax.plot(q.false_alarm_new, q.recall_new * 100, "o", ms=8, color=COL[a], mec="white", mew=1.2, zorder=3, label="Threshold actually used (one dot = one seed)" if a == "with" else None)
    ax.set_xlim(0, 200); ax.set_ylim(80, 100.3); ax.set_xlabel("False alarms per run"); ax.set_title(SIZE[fr], loc="left", fontsize=12.5); ax.grid(color=LINE); clean(ax)
axes[0].set_ylabel("Recall, %"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=3, frameon=False, fontsize=10); fig.tight_layout(rect=(0, .07, 1, 1)); save(fig, "3_same_recall.png")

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
for r, t in enumerate((f"A. Shorts that all 3 models of experiment 03 missed, now found by all 3 seeds ({len(A)} of {len(old)}; 3 shown)", f"B. Shorts that all 3 seeds still miss with the normal photo ({len(M)}; 3 shown)", "C. What the remaining false alarms look like")): fig.text(.008, axes[r, 0].get_position().y1 + .032, t, fontsize=12, weight="bold")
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
