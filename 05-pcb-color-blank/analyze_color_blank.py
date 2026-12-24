"""05 의 기록으로 6번의 숫자를 다시 세고 그림을 그린다. 학습이 끝난 뒤 따로 돌린다 (GPU 필요 없음)

  git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git
  python analyze_color_blank.py logs DeepPCB ../04-pcb-template/logs ../03-pcb-detection/logs

모두 900장 모델, 처음 보는 기판 332장, 기준선은 학습 코드가 val 로 정한 값. 세는 법은 04 의 analyze_template.py 와 같다.
배경 FP: 불량이 없는 곳을 짚은 예측 (학습 코드의 false_alarm). 전체 FP 는 여기에 종류 틀림과 중복을 더한 것이다.
그래프 글자는 영어다 (Kaggle 기본 글꼴에 한글이 없어서).
"""
import sys
from pathlib import Path
import cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

LOG, PCB, LOG4, LOG3 = Path(sys.argv[1]), Path(sys.argv[2]) / "PCBData", Path(sys.argv[3]), Path(sys.argv[4]); FIG = LOG.resolve().parent / "figures"; FIG.mkdir(exist_ok=True)
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]; SEEDS = (42, 43, 44)
ARMS = {"03": "03 (정상 뺌, 색 켬)", "without": "04 뺌", "with": "04 넣음", "color": "05 색 켬", "blank": "05 빈 채널"}
GT, PATH = {}, {}
for l in open(PCB / "test.txt"):
    if l.strip():
        i, b = l.split(); k = Path(i).stem; PATH[k] = str(PCB / i[:-4])
        GT[k] = [(q[4] - 1, *q[:4]) for q in (list(map(int, r.replace(",", " ").split())) for r in open(PCB / b) if r.strip())]
sp = pd.read_csv(LOG / "splits.csv", dtype=str); new = sp[sp.part == "test_new"].image.tolist(); GRP = dict(zip(sp.image, sp.group))
assert (LOG / "splits.csv").read_bytes() == (LOG4 / "splits.csv").read_bytes(), "04 와 다르게 나눴다"
photo = lambda i, normal=False: cv2.imread(PATH[i] + ("_temp.jpg" if normal else "_test.jpg"), 0)
def show(t, x):
    x = x.reindex([a for a in ARMS if a in x.index]) if x.index.name == "arm" else x; print(f"\n{t}\n{x.rename(index=ARMS).to_string()}")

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

SRC = {"03": (LOG3, ""), "without": (LOG4, "without_"), "with": (LOG4, "with_"), "color": (LOG, "color_"), "blank": (LOG, "blank_")}
def load(k):                                                   # {사진: [(종류, 확신도, 상자)]}
    d = pd.read_csv(SRC[k[0]][0] / f"preds_{SRC[k[0]][1]}f100_s{k[1]}.csv.gz", dtype={"image": str}); d = d[(d.conf >= .05) & (d["set"] == "test")]
    return {i: list(g[["cls", "conf", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None)) for i, g in d.groupby("image")}
def row(a, s):
    d = pd.read_csv(SRC[a][0] / "summary.csv"); d = d[(d.frac == 100) & (d.seed == s)]; return (d if a == "03" else d[d.arm == a]).iloc[0]
R = {(a, s): row(a, s) for a in ARMS for s in SEEDS}; P = {k: load(k) for k in R}
over = lambda k, i: [p for p in P[k].get(i, []) if p[1] >= R[k].threshold]

# ---------- 1. 불량 하나하나, 배경 FP 하나하나 ----------
G, F, N = [], [], []
for k, r in R.items():
    n = [0] * 5
    for i in new:
        st, fa, dup = match(GT[i], over(k, i)); G += [(*k, i, g, NAMES[GT[i][g][0]], s) for g, s in enumerate(st)]; F += [(*k, i, NAMES[p[0]], *p[1:]) for p in fa]
        n = [a + b for a, b in zip(n, (st.count("hit"), st.count("wrong"), st.count("miss"), len(fa), dup))]
    assert n == [r.hit_new, r.wrong_type_new, r.missed_new, r.false_alarm_new, r.duplicate_new], (k, n)   # 학습 코드가 센 숫자와 같아야 한다
    N.append((*k, n[0] / sum(n[:3]) * 100, n[2], n[1], n[3], n[4]))
print("15번 모두, 여기서 다시 센 숫자가 학습 코드가 센 숫자와 같다")
G = pd.DataFrame(G, columns="arm seed image k type state".split()); F = pd.DataFrame(F, columns="arm seed image type conf x1 y1 x2 y2".split()); G["hit"] = G.state == "hit"; G["group"] = G.image.map(GRP); F["group"] = F.image.map(GRP)
N = pd.DataFrame(N, columns="arm seed recall 놓침 종류틀림 배경FP 중복".split())
show("시드 평균", N.groupby("arm").mean().drop(columns="seed").round(2)); show("표준편차", N.groupby("arm").std().drop(columns="seed").round(2)); show("종류별 recall (%)", (G.groupby(["arm", "type"]).hit.mean() * 100).unstack()[NAMES].round(1))
show("묶음별 못 찾은 불량 (한 번에 평균 개수)", ((~G.hit).groupby([G.arm, G.group]).sum().unstack() / 3).round(1)); show("묶음별 배경 FP (한 번에 평균 개수)", (F.groupby(["arm", "group"]).size().unstack(fill_value=0) / 3).round(1)); show("종류별 배경 FP (한 번에 평균 개수)", (F.groupby(["arm", "type"]).size().unstack(fill_value=0) / 3).round(1))
D = {}
def thick(r):                                                  # 상자 안에서 두 사진의 값이 다른 부분의 가장 두꺼운 곳 (픽셀)
    if r.image not in D: D[r.image] = (photo(r.image) > 127) != (photo(r.image, True) > 127)
    return 2 * cv2.distanceTransform(np.pad(D[r.image][max(0, int(r.y1)):int(r.y2) + 1, max(0, int(r.x1)):int(r.x2) + 1], 1).astype(np.uint8), cv2.DIST_L2, 5).max()
F["part"] = [any(inside((r.x1, r.y1, r.x2, r.y2), g[1:]) >= .7 for g in GT[r.image]) for r in F.itertuples()]; F["thick"] = [thick(r) for r in F.itertuples()]
F["what"] = np.where(F.part, "정답 상자 안쪽의 일부", np.where(F.thick >= 3, "두 사진이 3픽셀 이상 다름", "두 사진이 거의 같음"))
show("배경 FP가 울린 자리 (한 번에 평균 개수)", (F.groupby(["arm", "what"]).size().unstack(fill_value=0) / 3).round(1)); show("같은 것, 시드별", F.groupby(["arm", "what", "seed"]).size().unstack([1, 2], fill_value=0))
H = G.groupby(["arm", "image", "k"]).hit.sum().unstack(0)
for a in ("color", "blank"): print(f"\n불량 2,095개를 시드 3개 중 몇 개가 찾았나: 줄이 04 넣음, 칸이 {ARMS[a]}\n{pd.crosstab(H['with'], H[a]).to_string()}")

# ---------- 2. 기준선을 옮겨 recall 을 똑같이 맞췄을 때의 배경 FP ----------
Z = []
for k in P:
    for t in [round(.05 * n, 2) for n in range(1, 19)]:
        a = [match(GT[i], [p for p in P[k].get(i, []) if p[1] >= t]) for i in new]; Z.append((*k, t, sum(s.count("hit") for s, _, _ in a) / sum(len(GT[i]) for i in new) * 100, sum(len(fa) for _, fa, _ in a)))
Z = pd.DataFrame(Z, columns="arm seed threshold recall false_alarms".split()); Z[Z.arm.isin(["color", "blank"])].round(3).to_csv(LOG / "threshold_sweep.csv", index=False)
print("\n기준선을 옮겨 recall 을 맞췄을 때의 배경 FP (시드 42 / 43 / 44)")
for v in (94, 96, 98):
    for a in ARMS:
        w = [float(np.interp(v, q.recall, q.false_alarms)) if q.recall.min() <= v <= q.recall.max() else np.nan for s in SEEDS for q in [Z[(Z.arm == a) & (Z.seed == s)].sort_values("recall")]]; print(f"  recall {v}% | {ARMS[a]}: {[round(x, 1) for x in w]} 평균 {np.mean(w):.1f}")

# ---------- 3. 상자 크기, 학습 손실 ----------
def boxes(k):                                                  # 확신도 0.3 이상이고 정답과 20%보다 많이 겹치는 예측: (겹침, 너비 비율, 높이 비율)
    o = []
    for i in new:
        for p in P[k].get(i, []):
            if p[1] >= .3:
                v, g = max(((iou(g[1:], p[2:]), g) for g in GT[i]), key=lambda z: z[0])
                if v > .2: o.append((v, (p[4] - p[2]) / (g[3] - g[1]), (p[5] - p[3]) / (g[4] - g[2])))
    return np.median(np.array(o), axis=0)
B = pd.DataFrame([(*k, b[0] * 100, np.sqrt(b[1] * b[2]) * 100) for k in P for b in [boxes(k)]], columns="arm seed 정답과겹침 상자크기".split())
show("상자 크기 (정답의 몇 %), 정답과 겹친 정도 (중앙값, %)", B.set_index(["arm", "seed"]).unstack().round(1)); show("시드 평균", B.groupby("arm").mean().drop(columns="seed").round(1))
L = {k: pd.read_csv(f).rename(columns=str.strip) for k in P for f in [SRC[k[0]][0] / f"curve_{SRC[k[0]][1]}f100_s{k[1]}.csv"] if f.exists()}
show("마지막 에폭의 학습 손실 (시드 평균)", pd.DataFrame([(k[0], *d.filter(like="train/").iloc[-1]) for k, d in L.items()], columns=["arm", *next(iter(L.values())).filter(like="train/").columns]).groupby("arm").mean().round(3))

# ---------- 4. 그림 ----------
TEXT, MUTED, LINE = "#191919", "#666666", "#e6e6e6"; COL = {"03": "#8a8a8a", "without": "#f47230", "with": "#257de0", "color": "#0c8f7b", "blank": "#8450d4"}
LAB = {"03": "03\nno normal photo\ncolor changes on", "without": "04\nno normal photo\ncolor changes off", "with": "04\nwith normal photo\ncolor changes off", "color": "05\nwith normal photo\ncolor changes ON", "blank": "05\nwith normal photo\nlast channel = 0"}
plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": MUTED})
def clean(ax):
    ax.tick_params(length=0); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
def save(fig, name): fig.savefig(FIG / name, dpi=130); plt.close(fig); print("저장: figures/" + name)
def dots(ax, get, title, lim, fmt="{:.1f}", expect=None):
    for n, a in enumerate(ARMS):
        v = np.array([get(a, s) for s in SEEDS], float); ax.plot(n + np.array([-.15, 0, .15]), v, "o", ms=8, color=COL[a], mec="white", mew=1.2, zorder=3); ax.plot([n - .28, n + .28], [v.mean()] * 2, color=TEXT, lw=2, zorder=2); ax.text(n + .32, v.mean(), fmt.format(v.mean()), va="center", fontsize=11)
    if expect: ax.plot(*expect, "D", ms=8, mfc="none", mec=TEXT, mew=1.4, zorder=4)
    ax.set_xticks(range(5), LAB.values(), fontsize=8.6); ax.set_xlim(-.5, 4.75); ax.set_ylim(*lim); ax.set_title(title, loc="left", fontsize=12); ax.grid(axis="y", color=LINE); clean(ax)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.9))
dots(axes[0], lambda a, s: R[a, s].recall_new * 100, "Recall, % (higher is better)", (92, 100.2), expect=(3, 99)); dots(axes[1], lambda a, s: R[a, s].precision_new * 100, "Precision, % (higher is better)", (92, 100.2))
fig.text(.01, .015, "One dot = one seed (42, 43, 44 from left). Black line = mean. Diamond = expected before seeing the result. Both axes start at 92%", color=MUTED, fontsize=9.5); fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, "1_recall_precision.png")
fig, ax = plt.subplots(figsize=(8, 4.6)); b = B.set_index(["arm", "seed"])["상자크기"]; dots(ax, lambda a, s: b[a, s], "Size of the predicted box, % of the answer box", (70, 103), "{:.0f}%"); ax.axhline(100, color=TEXT, lw=1); ax.axhline(90, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(4.72, 90.4, "rule: 90%", ha="right", fontsize=9, color=MUTED); fig.tight_layout(); save(fig, "2_box_size.png")
t = (G.groupby(["arm", "type"]).hit.mean() * 100).unstack(); order = t.loc["with"].sort_values().index; fig, ax = plt.subplots(figsize=(8.5, 4.6))
for a, dy in zip(("with", "color", "blank"), (-.22, 0, .22)):
    ax.plot(t.loc[a, order], np.arange(6) + dy, "o", ms=9, color=COL[a], mec="white", label=LAB[a].replace("\n", ", "))
    for y, c in enumerate(order): ax.text(t.loc[a, c] - .25, y + dy, f"{t.loc[a, c]:.1f}", ha="right", va="center", fontsize=9)
ax.set_yticks(range(6), order, fontsize=12, color=TEXT); ax.invert_yaxis(); ax.set_xlim(np.floor(t.loc[["with", "color", "blank"]].min().min()) - 2, 100.5); ax.set_title("Recall by defect type, % (mean of 3 seeds)", loc="left", fontsize=12); ax.grid(axis="x", color=LINE); clean(ax); ax.legend(frameon=False, fontsize=9, loc="lower left"); fig.tight_layout(); save(fig, "3_recall_by_type.png")
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for a in ARMS:
    m = Z[(Z.arm == a) & (Z.threshold <= .8)].groupby("threshold")[["false_alarms", "recall"]].mean(); ax.plot(m.false_alarms, m.recall, color=COL[a], lw=2.2, label=LAB[a].replace("\n", ", ")); ax.plot([R[a, s].false_alarm_new for s in SEEDS], [R[a, s].recall_new * 100 for s in SEEDS], "o", ms=7, color=COL[a], mec="white", zorder=3)
ax.set_xlim(0, 200); ax.set_ylim(88, 100.2); ax.set_xlabel("Background false positives (FP) per run"); ax.set_ylabel("Recall, %"); ax.set_title("Moving the threshold (lines: mean of 3 seeds; dots: threshold actually used)", loc="left", fontsize=11); ax.grid(color=LINE); clean(ax); ax.legend(frameon=False, fontsize=9, loc="lower right"); fig.tight_layout(); save(fig, "4_threshold.png")

# ---------- 5. 정상 사진 없이 색 변형을 켰을 때 새로 생긴 배경 FP (04 뺌 -> 03, 같은 시드끼리) ----------
said = lambda a, r: any(iou((r.x1, r.y1, r.x2, r.y2), p[2:]) >= .1 for p in over((a, r.seed), r.image))   # 그 설정도 같은 자리를 짚었나 (종류는 안 봄)
W = F[F.arm == "03"].copy(); W = W[[not said("without", r) for r in W.itertuples()]]; W["same"] = W.what == "두 사진이 거의 같음"; W["color"] = [said("color", r) for r in W.itertuples()]; S = W[W.same]
print(f"\n04 뺌에는 없던 03 의 배경 FP: {len(W)}개 (시드별 {W.groupby('seed').size().tolist()}), 그중 두 사진이 거의 같은 자리 {len(S)}개 (시드별 {S.groupby('seed').size().tolist()}, 사진 {S.image.nunique()}장)")
print(f"  부른 종류 {S.type.value_counts().to_dict()}\n  묶음 {S.group.value_counts().to_dict()}, group12000 을 빼면 {(W.group != 'group12000').sum()}개 중 {(S.group != 'group12000').sum()}개\n  05 색 켬이 같은 자리를 짚은 것 {S.color.sum()}개")
g = G[G.arm.isin(["without", "03"])].pivot_table(index=["seed", "image", "k"], columns="arm", values="hit", aggfunc="first").astype(bool)
print(f"  불량 쪽: 찾던 것을 못 찾게 됨 {(g['without'] & ~g['03']).sum()}개, 못 찾던 것을 찾게 됨 {(~g['without'] & g['03']).sum()}개")
def crop(i, b, normal=False, r=36):                            # 상자 가운데를 중심으로 72x72. 사진 밖은 회색
    x, y = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2); return cv2.copyMakeBorder(photo(i, normal), r, r, r, r, cv2.BORDER_CONSTANT, value=150)[y:y + 2 * r, x:x + 2 * r]
A = [(r.image, (r.x1, r.y1, r.x2, r.y2), f'called "{r.type}"') for r in S.sample(frac=1, random_state=0).drop_duplicates("image").head(8).itertuples()]
C = pd.DataFrame([(i, *q[1:]) for i in new for q in GT[i] if q[0] == 5], columns="image x1 y1 x2 y2".split()).sample(frac=1, random_state=0).drop_duplicates("image").head(8)
C = [(r.image, (r.x1, r.y1, r.x2, r.y2), "real pin-hole") for r in C.itertuples()]; fig = plt.figure(figsize=(13, 7.9))
for q, (rows, title, top) in enumerate(((A, "A. Normal spots newly called defects when color changes were turned on (no normal photo given to the model)", .905), (C, "B. Real pin-hole defects, for comparison", .425))):
    fig.text(.045, top + .045, title, fontsize=12.5, weight="bold")
    for c, (i, b, name) in enumerate(rows):
        for j in range(2):
            ax = fig.add_axes([.045 + c * .119, top - .19 * (j + 1) - .008 * j, .112, .184]); ax.imshow(crop(i, b, j == 1), cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_color("#f47230" if j == 0 else "#0c8f7b"); s.set_linewidth(2)
            if c == 0: ax.set_ylabel(("inspected", "normal photo")[j], fontsize=11)
            if j == 0: ax.set_title(name, fontsize=10.5, pad=4)
fig.text(.045, .008, "Picked at random, one per photo. Gray = outside the photo. Photos: DeepPCB (Tang et al.)", fontsize=9.5, color=MUTED); save(fig, "6_new_fp.png")
