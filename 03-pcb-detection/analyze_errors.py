"""03 의 틀린 사진을 원인별로 세고 그림을 그린다. 학습이 끝난 뒤 따로 돌린다 (GPU 필요 없음)

  python analyze_errors.py logs DeepPCB        # analyze_types.py 와 같은 폴더에서, 같은 인자로

만드는 것 (모두 처음 보는 기판 332장, 기준선은 학습 코드가 val 로 정한 값)
  logs/threshold_sweep.csv          기준선을 0.05~0.90 으로 바꿔 가며 잰 recall, precision. 살펴보는 용도이고 판정에는 쓰지 않는다
  logs/errors_by_group.csv          묶음과 종류마다 불량 수, 찾은 수
  figures/2_errors_by_type.png, 3_confusion.png, 4_threshold.png
그래프 글자는 영어다 (Kaggle 기본 글꼴에 한글이 없어서).
"""
import matplotlib; matplotlib.use("Agg")
import cv2, matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from analyze_types import LOG, PCB, NAMES, GT, runs, splits, new, iou, pairs, rec   # 종류별 표를 먼저 만들고, 학습 코드가 센 숫자와 같은지도 거기서 확인한다

FIG = LOG.resolve().parent / "figures"; FIG.mkdir(exist_ok=True)
FRACS, SIZE = [100, 30, 10], {100: "900 images", 30: "270 images", 10: "90 images"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})
part, group = splits.set_index("image").part, splits.set_index("image").group
tests = [i for i in part.index if part[i].startswith("test")]

P = {}                                                          # (비율, 시드) → {묶음 이름: {사진: 예측 상자들}}
for r in runs.itertuples():
    d = pd.read_csv(LOG / f"preds_f{r.frac}_s{r.seed}.csv.gz", dtype={"image": str}); d = d[d["set"].isin(["test", "test_temp"])]
    P[r.frac, r.seed] = {s: {i: list(g[["cls", "conf", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None)) for i, g in x.groupby("image")} for s, x in d.groupby("set")}
thr = {(r.frac, r.seed): r.threshold for r in runs.itertuples()}

# ---------- 1. 기준선을 바꿔 보기 ----------
rows = []
for k, p in P.items():
    for t in [round(.05 * n, 2) for n in range(1, 19)] + [thr[k]]:
        hit = said = 0
        for i in new:
            c = [q for q in p["test"].get(i, []) if q[1] >= t]; said += len(c)
            left = list(GT[i])
            for q in sorted(c, key=lambda q: -q[1]):            # 확신도 높은 것부터, 종류까지 맞는 짝만 센다
                m = [(iou(g[1:], q[2:]), g) for g in left if g[0] == q[0]]
                if m and max(m)[0] >= .33: left.remove(max(m)[1]); hit += 1
        n = sum(len(GT[i]) for i in new)
        rows.append(dict(frac=k[0], seed=k[1], threshold=t, chosen=t == thr[k], recall=hit / n * 100, precision=hit / said * 100))
sw = pd.DataFrame(rows).drop_duplicates(["frac", "seed", "threshold"], keep="last"); sw.round(3).to_csv(LOG / "threshold_sweep.csv", index=False)
grid = sw[(sw.threshold * 20).round(6) % 1 == 0]
m = grid.groupby(["threshold", "frac"])[["recall", "precision"]].mean().unstack(); print("\n기준선별 recall, precision (시드 평균)"); print(m.round(1).to_string())
def at(f, by, v, get):                                         # by 가 v 일 때의 get. 재 둔 점 사이는 곧은 선으로 잇는다
    o = []
    for _, q in grid[grid.frac == f].groupby("seed"): q = q.sort_values(by); o.append(np.interp(v, q[by], q[get]))
    return f"{np.mean(o):.1f} ({min(o):.1f}~{max(o):.1f})"
print("precision 95%일 때 recall:", {f: at(f, "precision", 95, "recall") for f in FRACS}); print("recall 90%일 때 precision:", {f: at(f, "recall", 90, "precision") for f in FRACS})

# ---------- 2. 불량 하나하나, 배경 FP 하나하나 ----------
G, F = [], []
for (f, s), p in P.items():
    for i in tests:
        al = p["test"].get(i, []); hi = [q for q in al if q[1] >= thr[f, s]]; left = list(range(len(GT[i]))); rest = []; st = {}
        def best(q, same):
            c = [(iou(GT[i][g][1:], q[2:]), g) for g in left if GT[i][g][0] == q[0] or not same]; return max(c)[1] if c and max(c)[0] >= .33 else None
        for same, qs in ((True, sorted(hi, key=lambda q: -q[1])), (False, rest)):
            for q in list(qs):
                g = best(q, same)
                if g is not None: left.remove(g); st[g] = "hit" if same else "wrong"
                elif same: rest.append(q)
                elif all(iou(t[1:], q[2:]) < .33 for t in GT[i]): F.append((f, s, i, "defect", NAMES[q[0]], *q[1:]))
        for g, t in enumerate(GT[i]):
            low = max([q[1] for q in al if q[0] == t[0] and iou(t[1:], q[2:]) >= .33], default=0)
            G.append((f, s, i, g, NAMES[t[0]], max(t[3] - t[1], t[4] - t[2]), st.get(g, "miss"), low))
        F += [(f, s, i, "normal", NAMES[q[0]], *q[1:]) for q in p["test_temp"].get(i, []) if q[1] >= thr[f, s]]
G = pd.DataFrame(G, columns="frac seed image k cls side state low".split()); F = pd.DataFrame(F, columns="frac seed image photo cls conf x1 y1 x2 y2".split())
for x in (G, F): x["part"], x["group"] = x.image.map(part), x.image.map(group)
G["hit"] = G.state == "hit"
g = G.groupby(["frac", "part", "group", "cls"]).hit.agg(defects_x3seeds="size", found="sum").reset_index(); g.to_csv(LOG / "errors_by_group.csv", index=False)
show = lambda t, x: print(f"\n{t}\n{x.to_string()}")
show("묶음별 recall (%)", (G.groupby(["part", "group", "frac"]).hit.mean() * 100).unstack().round(1)[FRACS])
show("묶음별 short recall (%)", (G[G.cls == "short"].groupby(["part", "group", "frac"]).hit.mean() * 100).unstack().round(1)[FRACS])
for nm, x in (("처음 보는 기판에서 90100 을 뺀 recall", G[(G.part == "test_new") & (G.group != "group90100")]), ("학습에 나온 기판에서 44000 을 뺀 recall", G[(G.part == "test_seen") & (G.group != "group44000")])):
    print(nm, (x.groupby("frac").hit.mean() * 100).round(2).to_dict())
N = G[G.part == "test_new"]; S = N[(N.cls == "short") & (N.state == "miss")]
show("놓친 short: 같은 종류 예측이 있었지만 기준선 아래 / 아예 없음 (시드 3개 합)", S.assign(why=np.where(S.low > 0, "기준선 아래", "예측 없음")).groupby(["frac", "why"]).size().unstack())
show("긴 변의 중앙값 (픽셀)", N[(N.frac == 100) & (N.seed == 42)].groupby("cls").side.median().to_frame().T)
FA = F[F.part == "test_new"]; show("배경 FP (시드 3개 합)", FA.groupby(["photo", "frac", "cls"]).size().unstack(fill_value=0)[NAMES]); show("short 배경 FP의 묶음", FA[FA.cls == "short"].groupby(["photo", "frac", "group"]).size().unstack(fill_value=0))

# 짝이 되는 정상 사진과 실제로 얼마나 다른지 (상자 안에서 값이 달라진 부분의 가장 두꺼운 곳, 픽셀)
PATH = {l.split()[0].split("/")[-1][:-4]: str(PCB / l.split()[0][:-4]) for l in open(PCB / "test.txt") if l.strip()}; IMG = {}
def thick(i, b, extra):                                         # extra: 구리가 더 생긴 곳(True), 없어진 곳(False)
    if i not in IMG: IMG[i] = [cv2.imread(PATH[i] + s, 0) > 127 for s in ("_test.jpg", "_temp.jpg")]
    t, n = IMG[i]; m = ((n & ~t) if extra else (t & ~n))[max(0, int(b[1])):int(np.ceil(b[3])) + 1, max(0, int(b[0])):int(np.ceil(b[2])) + 1]
    return 2 * cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5).max()
S = N[N.cls == "short"]; S = S.assign(bridge=[thick(a.image, GT[a.image][a.k][1:], True) for a in S.itertuples()], where=np.where(S.group == "group90100", "90100", "나머지 세 묶음"))
show("short recall: 이어 붙은 부분의 두께별 (%, 불량 수는 시드 3개 합)", S.groupby(["where", pd.cut(S.bridge, [-1, 5, 7, 9, 99], labels=["5 이하", "5~7", "7~9", "9 초과"]), "frac"], observed=True).hit.agg(lambda v: f"{v.mean() * 100:.1f} ({len(v)})").unstack()[FRACS])

# short 둘레가 얼마나 복잡한지: 정상 사진에서 상자 둘레 30픽셀까지 잘랐을 때 서로 떨어진 검은 조각(배선, 패드)의 수. 20픽셀보다 작은 점은 뺀다
def pieces(i, b, m=30):
    c = (cv2.imread(PATH[i] + "_temp.jpg", 0) < 128)[max(0, b[1] - m):b[3] + m, max(0, b[0] - m):b[2] + m].astype(np.uint8)
    return int((cv2.connectedComponentsWithStats(c, connectivity=8)[2][1:, 4] >= 20).sum())
one = S[(S.frac == 100) & (S.seed == 42)]; S = S.merge(one[["image", "k"]].assign(pieces=[pieces(a.image, GT[a.image][a.k][1:]) for a in one.itertuples()]), on=["image", "k"])
print("\nshort 둘레 조각 수 평균:", S[S.seed == 42].drop_duplicates(["image", "k"]).groupby("group").pieces.mean().round(1).to_dict())
S["few"] = pd.cut(S.pieces, [-1, 3, 5, 99], labels=["3개 이하", "4~5개", "6개 이상"])
show("short recall: 둘레 조각 수별 (%, 괄호는 short 수)", S.groupby(["where", "few", "frac"], observed=True).hit.agg(lambda v: f"{v.mean() * 100:.1f} ({len(v) // 3})").unstack()[FRACS])

# short 가 메운 틈의 너비: 정상 사진의 정답 상자 안에서, 서로 떨어진 두 조각 사이의 가장 좁은 흰 부분 (픽셀). 조각이 하나뿐이면 재지 못한다
def gap(path, b):
    c = (cv2.imread(path + "_temp.jpg", 0) < 128)[max(0, b[1]):b[3], max(0, b[0]):b[2]].astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(c, connectivity=8); ids = [k for k in range(1, n) if st[k, 4] >= 20]; o = []
    for k in ids:
        d = cv2.distanceTransform((lab != k).astype(np.uint8), cv2.DIST_L2, 5); o += [d[lab == j].min() - 1 for j in ids if j > k]
    return min(o) if o else np.nan
one = one.assign(gap=[gap(PATH[a.image], GT[a.image][a.k][1:]) for a in one.itertuples()]); S = S.merge(one[["image", "k", "gap"]], on=["image", "k"])
print("\n틈을 재지 못한 short:", one[one.gap.isna()].groupby("group").size().to_dict(), "| 틈 4픽셀 이하:", one[one.gap <= 4].groupby("group").size().to_dict())
S["narrow"] = np.where(S.gap <= 4, "틈 4 이하", "그보다 넓음"); pct = lambda v: f"{v.mean() * 100:.1f} ({len(v) // 3})"
show("short recall: 틈의 너비별 (%, 괄호는 short 수)", S.groupby(["where", "narrow", "frac"]).hit.agg(pct).unstack()[FRACS])
show("90100 의 short recall: 틈과 둘레 조각 수를 함께 (900장)", S[(S.frac == 100) & (S["where"] == "90100")].groupby(["narrow", "few"], observed=True).hit.agg(pct).unstack())
b9 = S[(S.frac == 100) & (S.seed == 42) & (S["where"] == "90100")]; print("90100 에서 메운 두께 5 이하:", (b9.bridge <= 5).sum(), "| 그중 틈 4 이하:", ((b9.bridge <= 5) & (b9.gap <= 4)).sum())
tr, n4 = 0, 0                                                   # 학습 900장의 short 에는 좁은 틈이 얼마나 있나
for l in open(PCB / "trainval.txt"):
    if l.strip() and part.get(l.split()[0].split("/")[-1][:-4]) == "train":
        i, b = l.split()
        for q in open(PCB / b):
            q = list(map(int, q.replace(",", " ").split()))
            if q and q[4] == 2: tr += 1; n4 += gap(str(PCB / i[:-4]), q) <= 4
print(f"학습 900장의 short {tr}개 중 틈 4픽셀 이하 {n4}개")

# 불량 사진의 배경 FP마다, 짝이 되는 정상 사진의 같은 자리에도 같은 종류의 예측이 있는지 (900장)
def twin(a):
    c = max([q[1] for q in P[a.frac, a.seed]["test_temp"].get(a.image, []) if NAMES[q[0]] == a.cls and iou((a.x1, a.y1, a.x2, a.y2), q[2:]) >= .33], default=0)
    return "정상에서도 배경 FP" if c >= thr[a.frac, a.seed] else "기준선 아래 예측만" if c > 0 else "예측 없음"
D = FA[(FA.photo == "defect") & (FA.frac == 100)]; D = D.assign(normal=[twin(a) for a in D.itertuples()])
show("불량 사진의 배경 FP와 짝 정상 사진 비교 (900장, 시드 3개 합)", D.groupby(["cls", "normal"]).size().unstack(fill_value=0).reindex(NAMES)); print("합", D.normal.value_counts().to_dict())

# ---------- 3. 그림 ----------
def clean(ax, sides=("top", "right", "left", "bottom")):
    ax.tick_params(length=0)
    for s in sides: ax.spines[s].set_visible(False)

e = N.groupby(["cls", "frac", "state"]).size().unstack(fill_value=0); n = N[(N.frac == 100) & (N.seed == 42)].groupby("cls").size(); e = e.div(e.sum(axis=1), axis=0) * 100
order = e.hit.unstack()[10].sort_values().index                  # 많이 틀린 종류부터
fig, ax = plt.subplots(figsize=(9.6, 7)); y, tick = 0, []
for c in order:
    ax.text(-4.6, y + 1, f"{c}\nn = {n[c]}", ha="right", va="center", color=TEXT, fontsize=12, linespacing=1.5)
    for f in FRACS:
        a, b = e.loc[(c, f), "miss"], e.loc[(c, f), "wrong"]
        ax.barh(y, a, .78, color=BLUE, label="Missed (nothing called there)" if y == 0 else None); ax.barh(y, b, .78, left=a, color=ORANGE, edgecolor="white", linewidth=1.2, label="Found, but called another type" if y == 0 else None)
        ax.text(a + b + .4, y, f"{a + b:.1f}%", va="center", color=TEXT, fontsize=10.5, bbox=dict(fc="white", ec="none", pad=1)); tick.append((y, SIZE[f].split()[0])); y += 1
    y += .7
ax.set_yticks(*zip(*tick)); ax.invert_yaxis(); ax.set_xlim(0, 32); ax.set_xticks(range(0, 31, 5), [f"{v}%" for v in range(0, 31, 5)]); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); clean(ax)
ax.set_xlabel("Share of real defects NOT found correctly (the rest up to 100% were found)"); ax.legend(frameon=False, loc="lower right", fontsize=11)
fig.suptitle("Which defects does the model get wrong? By number of training images (900 / 270 / 90)", x=.02, ha="left", fontsize=13)
fig.text(.02, .925, "332 test images from unseen board groups, mean of 3 seeds. n = number of real defects", color=MUTED, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(FIG / "2_errors_by_type.png", dpi=150)

cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
for ax, f in zip(axes, (100, 10)):
    c = pd.read_csv(LOG / f"confusion_f{f}.csv", index_col=0).drop("(중복)") / 3; a = c.to_numpy(float); ok = np.eye(*a.shape, dtype=bool); ok[6] = False; void = np.zeros_like(ok); void[6, 6] = True
    ax.imshow(np.ma.array(a, mask=ok | void), cmap=cmap, norm=PowerNorm(.5, 0, 75), aspect="auto")
    for (i, j), v in np.ndenumerate(a):
        if void[i, j]: continue
        if ok[i, j]: ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#ededed", lw=0))
        ax.text(j, i, f"{v:.0f}" if ok[i, j] else "·" if v == 0 else f"{v:.1f}", ha="center", va="center", color=MUTED if ok[i, j] or v == 0 else "white" if v > 25 else TEXT, fontsize=12)
    ax.set_xticks(range(7), NAMES + ["(missed)"]); ax.set_yticks(range(7), NAMES + ["(background\nFP)"]); ax.tick_params(colors=TEXT); ax.xaxis.tick_top(); clean(ax)
    ax.set_xticks(np.arange(-.5, 7), minor=True); ax.set_yticks(np.arange(-.5, 7), minor=True); ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    ax.axhline(5.5, color=MUTED, lw=1); ax.axvline(5.5, color=MUTED, lw=1); ax.set_title(f"Trained on {SIZE[f]}", loc="left", fontsize=13, pad=30); ax.set_ylabel("Real type"); ax.set_xlabel("What the model said (top labels)")
fig.suptitle("Confusion table: average count per run. Grey = correct. Darker blue = more mistakes", x=.01, ha="left", fontsize=13); fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(FIG / "3_confusion.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True); COL = {100: "#0e3d7e", 30: "#338ced", 10: "#84b9f3"}
for ax, k, title in zip(axes, ("recall", "precision"), ("Recall (defects found)", "Precision (calls that are real)")):
    for f in FRACS:
        v = m[k][f]; ax.plot(v.index, v, color=COL[f], lw=2, label=SIZE[f])
        q = sw[(sw.frac == f) & sw.chosen]; ax.plot(q.threshold, q[k], "o", ms=7, color=COL[f], mec="white", mew=1.2, zorder=3)
    ax.set_title(title, loc="left", fontsize=12); ax.set_xlim(.05, .8); ax.set_ylim(80, 100); ax.set_yticks(range(80, 101, 5)); ax.set_xlabel("Confidence threshold"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); clean(ax)
axes[0].set_ylabel("%"); axes[1].legend(frameon=False, loc="lower right"); fig.suptitle("Lines: mean of 3 seeds. Dots: each run at the threshold picked on the validation images. The axis starts at 80%", x=.01, ha="left", fontsize=10, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / "4_threshold.png", dpi=150); print("\n저장: figures/2, 3, 4")
