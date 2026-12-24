"""돌린 뒤의 분석. 점수를 다시 세고(표), 지도에서 가장 의심한 곳이 기판 위인지 재고(6-1), 그림 1~3을 그린다.
  python analyze_anomaly.py logs VISA폴더     VISA폴더: VisA_20220922.tar 를 푼 곳. logs 에는 maps_*.npz 도 있어야 한다 (레포에는 크기 때문에 없다)
그래프 글자는 영어다. 판정(README 4번)은 visa_anomaly_kaggle.py summary 가 한다. 여기서 하는 일은 판정에 쓰지 않는다"""
import sys
from multiprocessing import Pool
from pathlib import Path
import cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

LOG, VISA = Path(sys.argv[1]), Path(sys.argv[2]); FIG = LOG.resolve().parent / "figures"; FIG.mkdir(exist_ok=True)
METHODS, BOARDS, SEEDS = {"patchcore": "PatchCore", "padim": "PaDiM"}, ["pcb1", "pcb2", "pcb3", "pcb4"], [42, 43, 44]
TEXT, MUTED, LINE, COL = "#191919", "#666666", "#e6e6e6", {"patchcore": "#257de0", "padim": "#d9822b"}
NEAR = 8          # 기판에서 이만큼(256픽셀 중 8, 사진 폭의 3%)까지는 기판 위로 친다. 핀이 빠진 자리와 지도가 번지는 폭 때문
read = lambda m, b, s: pd.read_csv(LOG / f"scores_{m}_{b}_s{s}.csv")
line = lambda bad, miss: np.sort(bad)[miss]   # 불량을 miss 장까지 놓치는 가장 높은 기준선 (이 값 이상이면 불량)

def where_board(f, board):
    """기판이 놓인 자리. 파란 기판의 테두리를 찾고, 거기에 이어진 핀과 전구를 더한다. f: 256x256 BGR"""
    h = cv2.cvtColor(f, cv2.COLOR_BGR2HSV); one, wide = np.ones((3, 3)), np.ones((7, 7))
    blue = cv2.morphologyEx(((h[..., 0] > 92) & (h[..., 0] < 128) & (h[..., 1] > 100) & (h[..., 2] > 50)).astype("uint8"), cv2.MORPH_OPEN, one)
    n, l, s, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(cv2.copyMakeBorder(blue, 30, 30, 30, 30, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, np.ones((41, 41))))
    p = np.argwhere((l[30:-30, 30:-30] == 1 + s[1:, 4].argmax()) & (blue > 0))[:, ::-1].astype("int32"); m = np.zeros((256, 256), "uint8")
    cv2.fillConvexPoly(m, cv2.convexHull(p), 1); m = cv2.dilate(m, wide); g = f.max(2).astype("float32")
    if board == "pcb3": thing = ~((h[..., 0] > 50) & (h[..., 0] < 88) & (h[..., 1] > 110))                        # 초록 바닥이 아닌 곳
    else: cloth = np.minimum(cv2.medianBlur(f.max(2), 41).astype("float32"), np.median(g[m == 0]) * 1.3); thing = g > cloth + (30 if board == "pcb4" else 25)   # 바닥 천보다 밝은 곳
    n, l, _, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((thing | (m > 0)).astype("uint8"), cv2.MORPH_CLOSE, one))
    return cv2.dilate(((l == np.bincount(l[m > 0]).argmax()) | (m > 0)).astype("uint8"), wide) > 0

def photo(a):
    """사진(256x256), 기판 자리, 진짜 불량 자리"""
    path, mask, board = a; f = cv2.resize(cv2.imread(str(VISA / path)), (256, 256), interpolation=cv2.INTER_AREA); d = np.zeros((256, 256), bool)
    if isinstance(mask, str): d = cv2.resize((cv2.imread(str(VISA / mask), 0) > 0).astype("uint8") * 255, (256, 256), interpolation=cv2.INTER_AREA) > 0
    return f[..., ::-1], where_board(f, board), d

def main():
    s = pd.read_csv(LOG / "summary.csv"); wrong = 0
    # 1) 사진별 점수에서 다시 센다
    rows = []
    for r in s.itertuples():
        d = read(r.method, r.board, r.seed); y = (d.label == "anomaly").values; x = d.score.values; t = line(x[y], 1)
        wrong += not ((x[~y] >= t).sum() == r.fp and (x[y] >= t).sum() == r.tp and abs(roc_auc_score(y, x) - r.image_auroc) < 1e-4)
        rows += [dict(method=r.method, board=r.board, seed=r.seed, miss=k, fpr=(x[~y] >= line(x[y], k)).mean() * 100) for k in (0, 1, 2, 5, 10)]
    print(f"사진별 점수에서 다시 센 실행 {len(s)}번, summary.csv와 다른 것 {wrong}번")
    print("\nrecall을 낮췄을 때의 FPR (%, 기판 4종과 시드 3개 평균. 놓친 수는 불량 100장 중)\n", pd.DataFrame(rows).pivot_table(index="method", columns="miss", values="fpr").round(1).to_string())
    # 2) 가장 의심한 곳이 기판 위인가
    c = pd.read_csv(next(VISA.rglob("1cls.csv"))).set_index("image")["mask"].to_dict(); P, out = {}, []
    for b in BOARDS:
        names = read("patchcore", b, 42).image
        with Pool() as p: z = p.map(photo, [(i, c[i], b) for i in names])
        img, reg, bad = (np.stack([q[k] for q in z]) for k in range(3)); near = np.stack([cv2.dilate(a.astype("uint8"), np.ones((2*NEAR+1, 2*NEAR+1))) > 0 for a in reg]); P[b] = img, reg, bad
        print(f"{b}: 기판 자리는 사진의 {reg.mean()*100:.0f}% (둘레 포함 {near.mean()*100:.0f}%), 진짜 불량 픽셀 중 그 안에 든 것 {(bad & near).sum() / bad.sum()*100:.1f}%")
        for m in METHODS:
            for sd in SEEDS:
                d = read(m, b, sd); assert (d.image == names).all(); M = np.load(LOG / f"maps_{m}_{b}_s{sd}.npz")["maps"].astype("float32"); big = np.stack([cv2.resize(a, (256, 256)) for a in M])
                y = (d.label == "anomaly").values; t = line(d.score.values[y], 1)
                on = np.array([near[i][np.unravel_index(a.argmax(), a.shape)] for i, a in enumerate(big)])
                out.append(pd.DataFrame(dict(method=m, board=b, seed=sd, image=d.image, label=d.label, defect=d.defect, score=d.score, called_defect=d.score >= t, peak_on_board=on, map_max=big.max((1, 2)).round(4), map_max_on_board=np.where(near, big, -1).max((1, 2)).round(4))))
    B = pd.concat(out, ignore_index=True); B.to_csv(LOG / "background.csv.gz", index=False); G = B[B.label == "normal"]; F = G[G.called_defect]
    print("\nFP(불량이라고 부른 정상)와, 그중 가장 의심한 곳이 기판 밖인 것"); print(F.groupby(["method", "board"]).peak_on_board.agg(FP="size", 밖=lambda v: (~v).sum()).unstack(0).to_string()); print(F.groupby("method").peak_on_board.agg(FP="size", 밖=lambda v: (~v).sum(), 비율=lambda v: round((~v).mean()*100, 1)).to_string())
    print(F.groupby(["method", "seed"]).peak_on_board.agg(lambda v: round((~v).mean()*100, 1)).unstack().to_string())
    def two(g, col):
        y = (g.label == "anomaly").values; x = g[col].values; return pd.Series(dict(auroc=roc_auc_score(y, x) * 100, fpr=(x[~y] >= line(x[y], 1)).mean() * 100))
    T = {k: B.groupby(["method", "board", "seed"]).apply(two, col, include_groups=False) for k, col in (("원래 점수", "score"), ("지도 전체의 최댓값", "map_max"), ("기판 위만의 최댓값", "map_max_on_board"))}
    print("\n점수를 매기는 자리를 바꿨을 때 (기판 4종 x 시드 3개 평균)"); print(pd.concat({k: v.groupby("method").mean() for k, v in T.items()}, axis=1).round(1).to_string())
    print(pd.concat({k: v.groupby(["method", "board"]).mean() for k, v in T.items()}, axis=1).round(1).to_string())
    q = {k: v.fpr.unstack("method").pipe(lambda e: e.patchcore - e.padim).unstack("seed") for k, v in T.items()}; print({k: (round(v.values.mean(), 1), v.mean().round(1).tolist(), v.mean(axis=1).round(1).tolist()) for k, v in q.items()})

    # 그림 1: 판정에 쓰는 두 지표
    plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": MUTED})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, k, title, lim in ((ax[0], "fpr", "FPR at recall 99% (lower is better), %", (0, 100)), (ax[1], "aupro", "AUPRO (higher is better), %", (60, 95))):
        for n, b in enumerate(BOARDS):
            for m, dx in (("patchcore", -.2), ("padim", .2)):
                v = s[(s.method == m) & (s.board == b)].sort_values("seed")[k].values * 100
                a.plot(n + dx + np.array([-.08, 0, .08]), v, "o", ms=7.5, color=COL[m], mec="white", mew=1.1, zorder=3, label=METHODS[m] if n == 0 else None); a.plot([n + dx - .16, n + dx + .16], [v.mean()] * 2, color=TEXT, lw=1.8, zorder=2)
                a.text(n + dx, max(v) + (lim[1] - lim[0]) * .03, f"{v.mean():.1f}", ha="center", fontsize=10)
        a.set_xticks(range(4), BOARDS); a.set_xlim(-.55, 3.55); a.set_ylim(*lim); a.set_title(title, loc="left", fontsize=12); a.grid(axis="y", color=LINE); a.set_axisbelow(True); a.tick_params(length=0)
        for z in ("top", "right"): a.spines[z].set_visible(False)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper right", fontsize=10.5); fig.text(.01, .015, "One dot = one seed (42, 43, 44 from left). Black line and number = mean of 3 seeds. The right axis starts at 60%", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, .045, 1, .95)); fig.savefig(FIG / "1_fpr_aupro.png", dpi=150); plt.close(fig)

    # 그림 2, 3: 두 방법에 같은 사진을 보여 준다 (시드 42). 고르는 법: 두 방법의 순위를 더해 가장 앞선 사진 하나씩
    for name, kind, up in (("2_false_positives.png", "normal", False), ("3_hard_defects.png", "anomaly", True)):
        fig, ax = plt.subplots(3, 4, figsize=(11, 8.6))
        for n, b in enumerate(BOARDS):
            img, reg, bad = P[b]; D = {m: read(m, b, 42) for m in METHODS}; k = (D["patchcore"].label == kind).values
            i = (sum(D[m].score[k].rank(ascending=up) for m in METHODS)).idxmin(); a = ax[0, n]; a.imshow(img[i]); a.set_title(f"{b}: " + ("normal" if kind == "normal" else f"defect ({D['patchcore'].defect[i]})"), fontsize=11.5)
            if kind == "normal": a.contour(reg[i], [.5], colors="white", linewidths=1, linestyles="dotted")
            for r, m in enumerate(METHODS, 1):
                M = np.load(LOG / f"maps_{m}_{b}_s42.npz")["maps"].astype("float32"); t = line(D[m].score[(D[m].label == "anomaly")].values, 1); x = D[m].score[i]; lo = np.median(M); a = ax[r, n]
                a.imshow(img[i]); h = np.clip((cv2.resize(M[i], (256, 256)) - lo) / (t * 1.6 - lo), 0, 1); a.imshow(h, cmap="inferno", alpha=.25 + .65 * h, vmin=0, vmax=1)
                a.set_title(f"score {x:.2f}, threshold {t:.2f}\n" + ("called defect" if x >= t else "called normal"), fontsize=9.5)
            if kind == "anomaly":
                for r in range(3): ax[r, n].contour(bad[i], [.5], colors="cyan", linewidths=1)
        for a in ax.flat: a.set_xticks([]); a.set_yticks([])
        for r, w in enumerate(("Photo", "PatchCore", "PaDiM")): ax[r, 0].set_ylabel(w, fontsize=12)
        fig.tight_layout(); fig.savefig(FIG / name, dpi=130); plt.close(fig)
    print("저장:", *sorted(p.name for p in FIG.glob("*.png")))

if __name__ == "__main__": main()
