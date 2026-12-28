"""05 보충 실험(6-5)의 숫자를 저장된 예측에서 다시 세고 그림을 그린다. 학습이 끝난 뒤 따로 돌린다 (GPU 필요 없음)

  git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git
  python analyze_brightness.py logs DeepPCB ../../04-pcb-template/logs ../../03-pcb-detection/logs

모두 900장 모델, 처음 보는 기판 332장. 세는 법과 상자 크기를 재는 법은 pcb_brightness_kaggle.py 와 같다.
그래프 글자는 영어다 (Kaggle 기본 글꼴에 한글이 없어서).
"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

LOG, PCB, LOG4, LOG3 = Path(sys.argv[1]), Path(sys.argv[2]) / "PCBData", Path(sys.argv[3]), Path(sys.argv[4])
FIG = LOG.resolve().parent / "figures"; FIG.mkdir(exist_ok=True); SEEDS = (42, 43, 44)
ARMS = {"without": "04 뺌 (모두 끔)", "bright": "밝기만 켬", "rest": "나머지 넷만 켬", "03": "03 (모두 켬)"}
SRC = {"without": (LOG4, "without_"), "bright": (LOG, "bright_"), "rest": (LOG, "rest_"), "03": (LOG3, "")}
GT = {}
for l in open(PCB / "test.txt"):
    if l.strip():
        i, b = l.split(); GT[Path(i).stem] = [(q[4] - 1, *q[:4]) for q in (list(map(int, r.replace(",", " ").split())) for r in open(PCB / b) if r.strip())]
assert (LOG / "splits.csv").read_bytes() == (LOG4 / "splits.csv").read_bytes(), "04 와 다르게 나눴다"
sp = pd.read_csv(LOG / "splits.csv", dtype=str); new = sp[sp.part == "test_new"].image.tolist()

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w * h)
def count(gt, preds, thr=.33):                                 # [찾음, 종류 틀림, 놓침, 배경 FP, 중복]
    preds = sorted(preds, key=lambda p: -p[1]); left = list(range(len(gt))); rest, n = [], [0] * 5
    def best(p, same):
        c = [(iou(gt[g][1:], p[2:]), g) for g in left if gt[g][0] == p[0] or not same]; return max(c)[1] if c and max(c)[0] >= thr else None
    for p in preds:
        g = best(p, True)
        if g is None: rest.append(p)
        else: left.remove(g); n[0] += 1
    for p in rest:
        g = best(p, False)
        if g is not None: left.remove(g); n[1] += 1
        elif any(iou(t[1:], p[2:]) >= thr for t in gt): n[4] += 1
        else: n[3] += 1
    n[2] = len(left); return n
def at(P, c): return np.sum([count(GT[i], [p for p in P.get(i, []) if p[1] >= c]) for i in new], axis=0)
def box_ratio(P):
    o = []
    for i in new:
        for p in P.get(i, []):
            if p[1] >= .3:
                v, g = max(((iou(g[1:], p[2:]), g) for g in GT[i]), key=lambda z: z[0])
                if v > .2: o.append(((p[4] - p[2]) / (g[3] - g[1]), (p[5] - p[3]) / (g[4] - g[2])))
    return float(np.sqrt(np.prod(np.median(o, axis=0)))) * 100

T, S = [], []
for a in ARMS:
    d = pd.read_csv(SRC[a][0] / "summary.csv"); d = d[d.frac == 100]; d = d if a == "03" else d[d.arm == a]
    for s in SEEDS:
        r = d[d.seed == s].iloc[0]; q = pd.read_csv(SRC[a][0] / f"preds_{SRC[a][1]}f100_s{s}.csv.gz", dtype={"image": str}); q = q[(q.conf >= .05) & (q["set"] == "test")]
        P = {i: list(g[["cls", "conf", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None)) for i, g in q.groupby("image")}
        n = at(P, r.threshold); assert list(n) == [r.hit_new, r.wrong_type_new, r.missed_new, r.false_alarm_new, r.duplicate_new], (a, s, n)
        b = box_ratio(P); assert "box_ratio" not in d or abs(b - r.box_ratio * 100) < .02, (a, s, b)
        T.append(dict(arm=a, seed=s, 상자=b, recall=n[0] / n[:3].sum() * 100, precision=n[0] / (n[0] + n[1] + n[3] + n[4]) * 100, 배경FP=n[3], FN=n[1] + n[2], mAP50=r.map50_new * 100, mAP50_95=r.map50_95_new * 100))
        c = [(x, *at(P, x)) for x in np.arange(.05, .951, .05)]; S += [dict(arm=a, seed=s, threshold=round(x, 2), recall=k[0] / sum(k[:3]) * 100, fp=k[3]) for x, *k in c]
T = pd.DataFrame(T); print("12번 모두, 다시 센 숫자가 학습 코드가 센 숫자와 같다")
for c in T.columns[2:]:
    p = T.pivot(index="arm", columns="seed", values=c).loc[list(ARMS)]; p["평균"], p["표준편차"] = p[list(SEEDS)].mean(axis=1), p[list(SEEDS)].std(axis=1); print(f"\n{c}\n{p.rename(index=ARMS).round(2).to_string()}")
X = T.set_index(["arm", "seed"]).상자
back = {a: round(X[a].mean(), 4) >= 90 and (X[a] > X["without"]).all() for a in ("bright", "rest")}
print("\n돌아왔나:", {ARMS[a]: bool(v) for a, v in back.items()}, "→", {(1, 0): "밝기가 까닭이다", (0, 1): "나머지 넷이 까닭이다"}.get((int(back["bright"]), int(back["rest"])), "이 실험으로는 까닭을 가를 수 없다"))
# recall 을 똑같이 맞춘 배경 FP. 04 의 6-4 처럼 기준선을 0.05 씩 옮긴 점 사이를 이어서 읽는다
S = pd.DataFrame(S); S.round(3).to_csv(LOG / "threshold_sweep.csv", index=False)
for t in (92, 94, 95, 96):
    o = pd.Series({k: np.interp(t, g.recall, g.fp) for k, g in S.sort_values("recall").groupby(["arm", "seed"])}).unstack().loc[list(ARMS)]
    o["평균"] = o.mean(axis=1); print(f"\nrecall {t}% 에서 배경 FP\n{o.rename(index=ARMS).round(1).to_string()}")

EN = {"without": "all off\n(04)", "rest": "other four\nonly", "bright": "brightness\nonly", "03": "all on\n(03)"}; COL = {"without": "#8a8f98", "rest": "#8a8f98", "bright": "#2a78d6", "03": "#8a8f98"}
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
for k, a in enumerate(EN):
    v = X[a]; ax.scatter(k + np.array([-.12, 0, .12]), v, s=46, color=COL[a], zorder=3); ax.hlines(v.mean(), k - .27, k + .27, color="#1b1b1b", lw=2, zorder=2)
    ax.text(k + .31, v.mean(), f"{v.mean():.1f}%", va="center", fontsize=11, color="#1b1b1b")
ax.axhline(90, color="#555", ls="--", lw=1); ax.text(-.45, 90.4, "criterion set before the run: 90%", fontsize=9, color="#555")
ax.set_xticks(range(4), EN.values(), fontsize=11); ax.set_xlim(-.5, 3.75); ax.set_ylim(74, 97); ax.set_ylabel("Predicted box size (% of label)"); ax.grid(axis="y", color="#e6e6e6", lw=.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "7_brightness.png"); print("그림:", FIG / "7_brightness.png")
