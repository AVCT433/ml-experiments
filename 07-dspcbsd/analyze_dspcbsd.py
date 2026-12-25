"""돌린 뒤 logs/ 의 기록만으로 보고서의 숫자를 다시 세고 그림을 그린다. GPU도 원본 사진도 필요 없다. 1분쯤 걸린다.
    python analyze_dspcbsd.py logs figures
놓친 불량 그림은 노트북이 남긴 logs/figures 에서, 라벨 그림은 label-check 에서 필요한 칸만 잘라 온다."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

LOG = Path(sys.argv[1] if len(sys.argv) > 1 else "logs"); IOU = 0.5
NAMES = ["short", "spur", "spurious_copper", "open", "mousebite", "hole_breakout", "scratch", "conductor_foreign", "base_foreign"]
RUNS = [("yolov8s", 42), ("yolov8s", 43), ("rfdetr", 42), ("rfdetr", 43)]; MODELS = ("yolov8s", "rfdetr"); N_IMG = 2051
rows = pd.read_csv(LOG / "summary.csv").set_index(["model", "seed"])

def iou(a, B):
    w = np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]); h = np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]); s = np.clip(w, 0, None) * np.clip(h, 0, None)
    return s / ((a[2]-a[0])*(a[3]-a[1]) + (B[:, 2]-B[:, 0])*(B[:, 3]-B[:, 1]) - s)

def inside(a, B):
    """상자 a와 B가 겹친 넓이를 둘 중 작은 상자의 넓이로 나눈 것. 크기만 어긋난 상자를 알아보는 데 쓴다"""
    w = np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]); h = np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]); s = np.clip(w, 0, None) * np.clip(h, 0, None)
    return s / np.minimum((a[2]-a[0])*(a[3]-a[1]), (B[:, 2]-B[:, 0])*(B[:, 3]-B[:, 1]))

def load(m, s):
    b = pd.read_csv(LOG / f"boxes_{m}_s{s}.csv", dtype={"image": str}, keep_default_na=False); b["c"] = b.cls.map(NAMES.index)
    p = pd.read_csv(LOG / f"preds_{m}_s{s}.csv.gz", dtype={"image": str}); return b, p[p.part == "val"].reset_index(drop=True)

def match(gt, pr, only_class=True):
    """확신도 순서로 짝짓는다. gt, pr: (종류, x1, y1, x2, y2) 배열. pr은 확신도 내림차순. 예측마다 짝이 된 정답 번호(-1은 없음)"""
    out = np.full(len(pr), -1); free = np.ones(len(gt), bool)
    for k in range(len(pr)):
        ok = free & ((gt[:, 0] == pr[k, 0]) | (not only_class))
        if not ok.any(): continue
        v = np.where(ok, iou(pr[k, 1:], gt[:, 1:]), 0); g = int(v.argmax())
        if v[g] >= IOU: out[k] = g; free[g] = False
    return out

def line_up(r):
    """확신도 순서로 늘어놓은 예측과 맞았는지. mAP(사진마다 100개까지)와, 틀린 상자 수나 recall을 맞춰 놓고 견줄 때 쓴다"""
    b, p = load(*r); at = {i: k for k, i in enumerate(dict.fromkeys(b.image))}; G = {i: g[["c", "x1", "y1", "x2", "y2"]].to_numpy(float) for i, g in b.groupby("image")}; out = []
    for i, q in p.groupby("image"):
        q = q.sort_values("conf", ascending=False, kind="stable").head(100); out.append(pd.DataFrame(dict(im=at[i], c=q.cls, conf=q.conf, ok=match(G[i], q[["cls", "x1", "y1", "x2", "y2"]].to_numpy(float)) >= 0)))
    n = np.zeros((len(at), 9)); np.add.at(n, (b.image.map(at), b.c), 1); return pd.concat(out).sort_values("conf", ascending=False, kind="stable"), n

def map50(d, n, w):
    out = []
    for c in range(9):
        q = d[d.c == c]; ww = w[q.im.to_numpy()]; tp = np.cumsum(ww * q.ok.to_numpy()); pr = tp / np.maximum(np.cumsum(ww), 1e-9); pr = np.maximum.accumulate(pr[::-1])[::-1]; k = np.searchsorted(tp / (w * n[:, c]).sum(), np.linspace(0, 1, 101))
        out.append(np.where(k < len(pr), pr[np.minimum(k, len(pr) - 1)], 0).mean())
    return float(np.mean(out))

def tally(d, n, w):
    ww = w[d.im.to_numpy()]; ok = d.ok.to_numpy(); return np.cumsum(ww * ok), np.cumsum(ww * ~ok), (w[:, None] * n).sum(), w.sum()
def recall_at(d, n, w, wrong): tp, fp, N, I = tally(d, n, w); return tp[np.searchsorted(fp, wrong * I / 100, side="right") - 1] / N
def precision_at(d, n, w, rec): tp, fp, N, _ = tally(d, n, w); k = np.searchsorted(tp / N, rec); return tp[k] / (tp[k] + fp[k])

def study(m, s):
    """정답마다 왜 못 맞혔는지, 틀린 예측마다 어떻게 틀렸는지"""
    b, p = load(m, s); thr = rows.loc[(m, s), "threshold"]; G = {i: g for i, g in b.groupby("image")}; P = {i: g.sort_values("conf", ascending=False, kind="stable") for i, g in p.groupby("image")}; why, wrong = [], []
    for i, g in G.items():
        q = P.get(i); gt = g[["c", "x1", "y1", "x2", "y2"]].to_numpy(float); A = q[["cls", "x1", "y1", "x2", "y2"]].to_numpy(float) if q is not None else np.zeros((0, 5)); conf = q.conf.to_numpy() if q is not None else np.zeros(0)
        up = conf >= thr; U, uc = A[up], conf[up]; hit = match(gt, U); got = set(hit[hit >= 0]); L = A[~up]
        for k in range(len(gt)):
            if k in got: r = "hit"
            else:
                v = iou(gt[k, 1:], U[:, 1:]) if len(U) else np.zeros(0); same = U[:, 0] == gt[k, 0] if len(U) else np.zeros(0, bool); lv = iou(gt[k, 1:], L[:, 1:]) if len(L) else np.zeros(0)
                if (v[~same] >= IOU).any(): r = "wrong_type"                                         # 자리는 맞고 종류가 다름
                elif len(U) and ((v >= .1) & same).any(): r = "box_off"                              # 같은 종류로 찾았지만 상자가 어긋남
                elif len(L) and ((lv >= IOU) & (L[:, 0] == gt[k, 0])).any(): r = "low_conf"          # 맞는 상자가 있지만 확신도가 기준선 아래
                else: r = "nothing"
            why.append((i, g.index[k], r))
        for k in np.where(hit < 0)[0]:
            v = iou(U[k, 1:], gt[:, 1:]); j = int(v.argmax()); others = v[[x for x in range(len(gt)) if x not in got]] if len(got) < len(gt) else np.zeros(0)
            t = "false_alarm" if v[j] < .1 else "bad_box" if v[j] < IOU else "wrong_type" if gt[j, 0] != U[k, 0] else "duplicate"
            wrong.append((i, NAMES[int(U[k, 0])], uc[k], *U[k, 1:], t, NAMES[int(gt[j, 0])], v[j], inside(U[k, 1:], gt[:, 1:]).max()))
    b["why"] = pd.Series({n: r for _, n, r in why}); assert ((b.why == "hit") == (b.how == "hit")).all(), "노트북이 센 것과 다르다"
    return b, pd.DataFrame(wrong, columns=["image", "cls", "conf", "x1", "y1", "x2", "y2", "kind", "near", "iou", "inside"]), p

def same_place(wrong):
    """불량이 없는 곳의 FP 중 네 실행이 모두 같은 자리에 같은 종류로 낸 것 (RF-DETR 시드 42의 상자를 기준으로)"""
    f = wrong[wrong.kind == "false_alarm"]; out = []; C = ["x1", "y1", "x2", "y2"]
    for r in f[(f.model == "rfdetr") & (f.seed == 42)].itertuples():
        conf = [r.conf]
        for m, s in RUNS:
            q = f[(f.image == r.image) & (f.cls == r.cls) & (f.model == m) & (f.seed == s)]
            if (m, s) != ("rfdetr", 42) and len(q):
                v = iou(np.array([r.x1, r.y1, r.x2, r.y2]), q[C].to_numpy(float))
                if v.max() >= IOU: conf.append(q.conf.iloc[int(v.argmax())])
        if len(conf) == 4: out.append((r.image, r.cls, min(conf), np.mean(conf)))
    return pd.DataFrame(out, columns=["image", "cls", "lowest", "mean"]).sort_values("mean", ascending=False)

def numbers():
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.3f}")
    R = {r: study(*r) for r in RUNS}; avg = lambda f: pd.concat({m: sum(f(R[(m, s)]).astype(float) for s in (42, 43)) / 2 for m in MODELS}, axis=1); say = lambda t, x: print(f"\n## {t}\n{x}")
    say("전체", rows[["map50", "map50_95", "threshold", "recall", "precision", "recall_at_20_wrong"]]); B = R[RUNS[0]][0][["image", "cls", "size"]].copy(); W = pd.concat([R[r][0].why.rename(f"{r[0]}_{r[1]}") for r in RUNS], axis=1); B["n_ok"] = (W == "hit").sum(axis=1)
    say("못 맞힌 까닭 (시드 평균, 개수)", avg(lambda r: r[0].why.value_counts()))
    for m in MODELS: say(f"{m}: 종류별 까닭 (시드 평균, %)", sum(pd.crosstab(R[(m, s)][0].cls, R[(m, s)][0].why, normalize="index") for s in (42, 43)).reindex(NAMES) * 50)
    say("틀린 상자 (시드 평균, 개수)", avg(lambda r: r[1].kind.value_counts()))
    for m in MODELS: say(f"{m}: 틀린 상자의 종류 (시드 평균)", sum(pd.crosstab(R[(m, s)][1].cls, R[(m, s)][1].kind).reindex(NAMES, fill_value=0) for s in (42, 43)) / 2)
    for m in MODELS: say(f"{m}: 종류를 헷갈린 것, 줄=정답 칸=모델 (두 시드 합)", sum(pd.crosstab(b.cls, b.said).reindex(index=NAMES, columns=NAMES, fill_value=0) for b in (R[(m, s)][0].query("how=='wrong_type'") for s in (42, 43))).to_string())
    cut = [0, 16, 32, 64, 999]; k = pd.cut(B["size"], cut, right=False)
    say("크기별 recall", avg(lambda r: r[0].assign(ok=r[0].how == "hit").groupby(k, observed=False).ok.mean()).assign(n=k.value_counts())); say("종류와 크기별: 네 실행 평균 recall", B.assign(k=k).pivot_table(index="cls", columns="k", values="n_ok", observed=False, aggfunc=lambda v: v.mean() / 4).reindex(NAMES)); say("종류와 크기별 불량 수", pd.crosstab(B.cls, k).reindex(NAMES))
    z = B.n_ok == 0; t = pd.crosstab(B.cls, B.n_ok).reindex(NAMES); say("네 실행 중 몇 번 맞혔나", t.assign(never_pct=t[0] / t.sum(axis=1) * 100)); say("네 번 다 못 맞힌 불량: 수와 까닭", f"{z.sum()}\n{W[z].apply(lambda c: c.value_counts())}")
    hit = W == "hit"; say("한 모델만 놓친 것 (시드별: 둘 다, YOLO만, RF-DETR만)", [(s, int((~hit[f"yolov8s_{s}"] & ~hit[f"rfdetr_{s}"]).sum()), int((~hit[f"yolov8s_{s}"] & hit[f"rfdetr_{s}"]).sum()), int((hit[f"yolov8s_{s}"] & ~hit[f"rfdetr_{s}"]).sum())) for s in (42, 43)])
    w = pd.concat([R[r][1].assign(model=r[0], seed=r[1]) for r in RUNS]); c = same_place(w); say("네 실행이 모두 낸 FP", f"{len(c)}\n{c.cls.value_counts()}\n{c.head(20).to_string()}")
    say("확신도 0.7 이상인 FP와 그중 hole_breakout", [(r, len(q), int((q.cls == "hole_breakout").sum())) for r in RUNS for q in [R[r][1].query("kind=='false_alarm' and conf>=.7")]])
    L = {r: line_up(r) for r in RUNS}; one = np.ones(N_IMG); print("\n## 조건을 맞춰 놓고 견주기")
    for r in RUNS: print(r, f"mAP50 {map50(*L[r], one)*100:.1f} | 100장당 틀린 상자 5, 10, 20, 50개일 때 recall", *[f"{recall_at(*L[r], one, x)*100:.1f}" for x in (5, 10, 20, 50)], "| recall 70, 75, 80, 85, 90일 때 precision", *[f"{precision_at(*L[r], one, x)*100:.1f}" for x in (.7, .75, .8, .85, .9)])
    g = np.random.default_rng(0); D = [np.bincount(g.integers(0, N_IMG, N_IMG), minlength=N_IMG).astype(float) for _ in range(200)]
    for s in (42, 43): v = [map50(*L[("rfdetr", s)], x) - map50(*L[("yolov8s", s)], x) for x in D]; print(f"시드 {s}: mAP50 차이, 시험 사진을 다시 뽑아 200번 본 95% 범위 {np.percentile(v, 2.5)*100:.1f}~{np.percentile(v, 97.5)*100:.1f}")
    print("\n## 떼어 둔 사진의 mAP50 (라이브러리가 학습 중에 잰 값): 최고 에폭과 마지막 에폭")
    for r in RUNS: v = hold_curve(*r); print(r, f"최고 {max(v):.1f} ({v.index(max(v))+1}에폭), 마지막 {v[-1]:.1f}")

def hold_curve(m, s):
    d = pd.read_csv(LOG / f"curve_{m}_s{s}.csv"); d.columns = d.columns.str.strip(); return (d["metrics/mAP50(B)" if m == "yolov8s" else "val/ema_mAP_50"].dropna() * 100).tolist()

def pictures(out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from PIL import Image
    out.mkdir(exist_ok=True); GREY, BLUE, INK, MUTE = "#898781", "#2a78d6", "#0b0b0b", "#52514e"
    fig, a = plt.subplots(figsize=(7.6, 3.9))
    for m, c, name in (("rfdetr", BLUE, "RF-DETR Large (10 epochs)"), ("yolov8s", GREY, "YOLOv8s (100 epochs)")):
        for s, ls in ((42, "-"), (43, "--")):
            v = hold_curve(m, s); x = [(i + 1) / len(v) * 100 for i in range(len(v))]; a.plot(x, v, ls, color=c, lw=2, label=f"{name}, seed {s}"); a.plot(x[-1], v[-1], "o", color=c, ms=8, mec="white", mew=1.5, clip_on=False, zorder=4)
            if m == "yolov8s": k = v.index(max(v)); a.plot(x[k], v[k], "^", color=c, ms=9, mec="white", mew=1.5, zorder=4)
    a.set_xlim(0, 100); a.set_ylim(70, 90); a.set_xlabel("training progress (%)", color=MUTE); a.set_title("mAP50 on the 400 held-out photos (%)", loc="left", fontsize=11, color=INK); a.grid(axis="y", color="#e1e0d9"); a.set_axisbelow(True); [a.spines[z].set_visible(False) for z in ("top", "right", "left")]; a.tick_params(length=0, colors=MUTE)
    a.legend(frameon=False, fontsize=8.5, loc="lower right"); fig.tight_layout(); fig.savefig(out / "1_heldout_curve.png", dpi=150); plt.close(fig)
    cell = lambda f, r, c: Image.open(LOG / "figures" / f).convert("RGB").crop((lambda x, y: (x, y, x + 268, y + 268))([18, 297, 577, 856, 1136, 1415][c], round(75 + r * 305.2)))
    def tiles(file, items, n, size=2.5):                                  # 그림의 칸들을 제목과 함께 늘어놓는다
        k = -(-len(items) // n); fig, ax = plt.subplots(k, n, figsize=(size * n, (size + .42) * k), squeeze=False)
        for q in ax.ravel(): q.axis("off")
        for q, (im, title) in zip(ax.ravel(), items): q.imshow(im, interpolation="lanczos"); q.set_title(title, fontsize=9, color=INK, pad=4, loc="left")
        fig.subplots_adjust(left=.005, right=.995, bottom=.01, top=1 - .3 / ((size + .42) * k), wspace=.03, hspace=.17); fig.savefig(out / file, dpi=150); plt.close(fig)
    M = "2_missed_by_both.png"
    def spot(n):                                                          # 원본 사진으로 다시 그린 label-check 의 n번 칸 (make_label_check.py 가 만든다)
        j = (n - 1) % 20; x, y = 14 + j % 5 * 344, 14 + j // 5 * 370 + 26; return Image.open(LOG.parent / "label-check" / f"sheet_{(n - 1) // 20 + 1}.jpg").convert("RGB").crop((x, y, x + 330, y + 330))
    tiles("2_label_cases.png", [(spot(4), "A. #4  label: hole near the edge"), (spot(6), "B. #6  labeled holes well inside too"), (spot(41), "C. #41  only the upper one is labeled"), (spot(44), "C. #44  only the big one is labeled")], 4)
    tiles("3_missed.png", [(cell(M, 0, 0), "A. label: one short"), (cell(M, 0, 2), "A. RF-DETR: two spurs"), (cell(M, 4, 3), "B. label: one big short"), (cell(M, 4, 4), "B. YOLOv8s: two shorts"),
                           (cell(M, 5, 0), "C. label: faint spur"), (cell(M, 5, 2), "C. RF-DETR: nothing"), (cell(M, 3, 0), "D. label: scratch"), (cell(M, 3, 2), "D. RF-DETR: nothing")], 4)

if __name__ == "__main__":
    numbers()
    if len(sys.argv) > 2: pictures(Path(sys.argv[2]))
