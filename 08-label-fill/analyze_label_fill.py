"""08의 숫자를 예측 파일에서 다시 세고 그림을 그린다.  python analyze_label_fill.py   (1분쯤, GPU는 필요 없다)
07의 예측(../07-dspcbsd/logs)과 08의 예측(logs)을 같은 코드로 채점한다. 노트북의 채점 코드는 쓰지 않고 새로 짰다."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = Path(__file__).parent; L7, L8 = H.parent / "07-dspcbsd" / "logs", H / "logs"
N = ["short", "spur", "spurious_copper", "open", "mousebite", "hole_breakout", "scratch", "conductor_foreign", "base_foreign"]
ARMS = {"base": "원래 라벨", "model": "모델 혼자 채움", "claude": "Claude가 보고 채움"}; SEEDS, BOX = (42, 43), ["x1", "y1", "x2", "y2"]
g = pd.read_csv(L8 / "defects_model_s42.csv", dtype={"image": str}); several = ~g.main.values; n_img = 2051        # 시험 사진의 정답. main: 사진 한가운데에 가장 가까운 불량
j = pd.read_csv(H / "judged.csv", dtype={"image": str}); j = j[j.part == "val"]; n_miss = int((j.verdict == "missing").sum())
G = {i: (q.cls.map(N.index).values, q[BOX].values, q.index.values) for i, q in g.groupby("image")}; J = {i: q for i, q in j.groupby("image")}

def iou(p, B):
    w = np.clip(np.minimum(p[2], B[:, 2]) - np.maximum(p[0], B[:, 0]), 0, None) * np.clip(np.minimum(p[3], B[:, 3]) - np.maximum(p[1], B[:, 1]), 0, None)
    return w / ((p[2]-p[0]) * (p[3]-p[1]) + (B[:, 2]-B[:, 0]) * (B[:, 3]-B[:, 1]) - w)

def match(path):
    """불량마다 맞게 찾은 상자의 확신도, 예측마다 (맞았나, 정답에 없는 자리라면 사진으로 본 판단은 무엇이었나)"""
    p = pd.read_csv(path, dtype={"image": str}); p = p[(p.part == "val") & (p.conf >= .01)].sort_values("conf", ascending=False, kind="stable"); got, out = np.zeros(len(g)), []
    for im, q in p.groupby("image", sort=False):
        c, B, ix = G[im]; free = np.ones(len(c), bool); jj = J.get(im); jb = None if jj is None else jj[BOX].values.astype(float)
        for cl, cf, *b in q[["cls", "conf", *BOX]].itertuples(index=False):
            v = np.where(free & (c == cl), iou(b, B), -1); k = v.argmax(); hit = v[k] >= .5; ver, spot = "", -1
            if hit: free[k] = False; got[ix[k]] = cf
            elif jj is not None and (u := iou(b, jb)).max() >= .5: ver, spot = jj.verdict.iloc[u.argmax()], jj.index[u.argmax()]
            out.append((cl, cf, hit, ver, spot))
    return got, pd.DataFrame(out, columns=["cls", "conf", "hit", "ver", "spot"])

R = {(a, s): match(L7 / f"preds_rfdetr_s{s}.csv.gz" if a == "base" else L8 / f"preds_{a}_s{s}.csv.gz") for a in ARMS for s in SEEDS}
S = pd.read_csv(L8 / "summary.csv").set_index("run"); own = {(a, s): float(pd.read_csv(L7 / f"row_rfdetr_s{s}.csv").threshold[0]) if a == "base" else float(S.threshold[f"{a}_s{s}"]) for a in ARMS for s in SEEDS}
doubt = lambda P: P.ver.isin(["missing", "unclear"])
def same_fp(P, m=25): c = np.sort(P.conf[~P.hit & ~doubt(P)].values)[::-1]; return np.nextafter(c[int(m * n_img / 100)], 1)    # 틀린 상자가 사진 100장당 m개가 되는 확신도
rows = []
for (a, s), (got, P) in R.items():
    for how, t in (("own", own[a, s]), ("fp25", same_fp(P))):
        k = P[P.conf >= t]; f = got >= t; assert f.sum() == k.hit.sum()
        seen = {v: k[~k.hit & (k.ver == v)].spot.nunique() / (j.verdict == v).sum() for v in ("missing", "unclear", "not_defect")}
        kind = {f"several_{c}": f[several & (g.cls == c)].mean() for c in N}
        rows.append(dict(label=a, seed=s, how=how, threshold=t, recall=f.mean(), precision=k.hit.mean(), recall_center=f[~several].mean(), recall_several=f[several].mean(), precision_no_doubt=k.hit.sum() / (len(k) - (doubt(k) & ~k.hit).sum()),
                         wrong_per_100=(~k.hit).sum() / n_img * 100, **{f"spot_{v}": x for v, x in seen.items()}, **kind))
T = pd.DataFrame(rows); T.round(5).to_csv(L8 / "analysis.csv", index=False)
print(T.set_index(["how", "label", "seed"]).sort_index().round(4).iloc[:, :11].to_string())
print("\n시드 평균 (%)\n", (T.groupby(["how", "label"]).mean(numeric_only=True).drop(columns=["seed", "wrong_per_100"]) * 100).round(1).T.to_string())
for m in (10, 15, 20, 25, 30, 40, 50): print(f"틀린 상자 100장당 {m}개일 때 여러 불량 recall:", {a: round(100 * float(np.mean([(R[a, s][0][several] >= same_fp(R[a, s][1], m)).mean() for s in SEEDS])), 1) for a in ARMS})
F = np.array([R[k][0] >= same_fp(R[k][1]) for k in R]); print("여섯 번 모두 놓친 여러 불량:", int((~F.any(0) & several).sum()), "/", int(several.sum()))

from matplotlib import font_manager as fm
have = {f.name for f in fm.fontManager.ttflist}; plt.rcParams.update({"font.family": next((f for f in ("Noto Sans KR", "Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic", "NanumGothic") if f in have), "sans-serif"), "axes.unicode_minus": False}); INK, MUTE, COL = "#0b0b0b", "#52514e", {"base": "#898781", "model": "#eb6834", "claude": "#2a78d6"}
O = T[T.how == "own"]; fig, ax = plt.subplots(1, 2, figsize=(10, 5.1))
for q, col, title in ((ax[0], "recall_several", "정답 표시가 있는 불량: 거의 그대로"), (ax[1], "spot_missing", f"정답 표시가 빠진 불량 {n_miss}곳: 훨씬 더 찾는다")):
    for x, a in enumerate(ARMS):
        v = O[O.label == a][col].values * 100; q.bar(x, v.mean(), width=.52, color=COL[a], zorder=2); q.scatter([x - .09, x + .09], v, s=34, color="white", edgecolor=INK, lw=1.1, zorder=4)
        q.text(x, 4, f"{v.mean():.1f}", ha="center", fontsize=14, color="white", fontweight="bold", zorder=5)
    q.set_ylim(0, 100); q.set_yticks([0, 25, 50, 75, 100]); q.set_xticks(range(3), ["원래 라벨", "모델 혼자\n채움", "Claude가\n보고 채움"], fontsize=11, color=INK); q.grid(axis="y", color="#e1e0d9", zorder=0); q.set_axisbelow(True); q.tick_params(length=0, colors=MUTE); [q.spines[k].set_visible(False) for k in ("top", "right", "left")]
    q.set_title(title, loc="left", fontsize=12.5, color=INK, pad=12); q.set_ylabel("찾은 비율 (%)", color=MUTE)
for x, e in ((1, 75), (2, 80)): ax[0].text(x, e + 1.6, f"예상 {e}", ha="center", fontsize=10.5, color=INK); ax[0].plot([x - .34, x + .34], [e, e], color=INK, lw=1.6, ls=(0, (3, 2)), zorder=5)
fig.text(.01, .012, "막대는 시드 2개의 평균, 흰 점은 시드 하나, 점선은 돌리기 전의 예상이다.\n왼쪽은 한 사진에 불량이 여러 개인 경우, 사진 한가운데 것을 뺀 2,041개를 셌다. 오른쪽은 AI가 사진을 보고 표시가 빠졌다고 본 곳이다.", fontsize=9.6, color=MUTE); fig.tight_layout(rect=(0, .085, 1, 1), w_pad=3); fig.savefig(H / "figures" / "1_result.png", dpi=150); plt.close(fig)
