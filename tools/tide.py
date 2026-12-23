"""TIDE 오류 분석과 confusion matrix. 저장해 둔 예측 상자(preds_*.csv.gz)만으로 계산한다 (GPU, 학습 필요 없음)

  git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git
  python tide.py --data DeepPCB --splits logs/splits.csv --out . \
      --run "설정 이름,영어 이름,시드,preds 파일,기준선,막대 색" --run ...   # 실행마다 --run 하나. 색은 빼도 된다. 이름에 쉼표를 쓰지 않는다. 03, 04, 05 의 명령은 README.md 에 있다
  python tide.py --selftest                                              # 손으로 푼 작은 예와 맞는지 확인

TIDE (Bolya 외, ECCV 2020, arXiv 2008.08115): 실수를 여섯 종류로 나누고, 한 종류만 모두 고쳤다고 쳤을 때 AP 가 얼마나 오르는지(dAP)를 잰다.
논문의 정의를 보고 직접 짰다 (tidecv 를 쓰지 않았다). AP 는 101개 recall 점의 평균이고, 사진마다 확신도가 높은 예측 100개까지 쓴다. 기준선은 쓰지 않는다.

  Cls   자리는 맞는데(정답과 IoU 0.5 이상) 종류가 틀림
  Loc   종류는 맞는데 상자가 어긋남 (IoU 0.1~0.5)
  Both  종류도 틀리고 상자도 어긋남
  Dupe  이미 찾은 불량을 또 짚음
  Bkg   배경을 짚음 (모든 정답과 IoU 0.1 이하)
  Miss  아무것도 짚지 않은 불량 (Cls 나 Loc 로도 짚지 않은 것)
"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]; KINDS = ["Cls", "Loc", "Both", "Dupe", "Bkg", "Miss"]

def ious(p, g):                                                # 예측 상자들 x 정답 상자들
    if not len(p) or not len(g): return np.zeros((len(p), len(g)))
    w = np.clip(np.minimum(p[:, None, 2], g[None, :, 2]) - np.maximum(p[:, None, 0], g[None, :, 0]), 0, None); h = np.clip(np.minimum(p[:, None, 3], g[None, :, 3]) - np.maximum(p[:, None, 1], g[None, :, 1]), 0, None)
    a = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); return w * h / (a(p)[:, None] + a(g)[None] - w * h)

def ap(points, n_gt):                                          # points: [(확신도, 맞았나)]. COCO 방식의 101점 AP (%)
    if n_gt <= 0: return None
    if not points: return 0.0
    s = np.array([x[0] for x in points]); t = np.array([x[1] for x in points], bool)[np.argsort(-s, kind="stable")]; tp = np.cumsum(t); rec = tp / n_gt; pre = tp / np.arange(1, len(t) + 1)
    pre = np.maximum.accumulate(pre[::-1])[::-1]; k = np.searchsorted(rec, np.linspace(0, 1, 101), side="left"); return float(np.where(k < len(pre), pre[np.minimum(k, len(pre) - 1)], 0).mean() * 100)

def tide(gts, preds, pos=.5, bg=.1, top=100, classes=range(6)):
    """gts: {사진: [(종류, x1,y1,x2,y2)]}, preds: {사진: [(종류, 확신도, x1,y1,x2,y2)]} -> {AP, 종류별 dAP, n_종류별 개수}"""
    D, n_gt, best = [], {c: 0 for c in classes}, {}            # D: 예측마다 [종류, 확신도, 맞았나, 실수, 고칠 정답]. best: 정답마다 그것으로 고쳐질 수 있는 가장 확신도 높은 예측
    miss = {c: 0 for c in classes}
    for im, g in gts.items():
        for t in g: n_gt[t[0]] += 1
        p = sorted(preds.get(im, []), key=lambda q: -q[1])[:top]; gc = np.array([t[0] for t in g], int); M = ious(np.array([q[2:] for q in p], float).reshape(-1, 4), np.array([t[1:] for t in g], float).reshape(-1, 4)); used = {}
        first = len(D)
        for i, q in enumerate(p):                              # 1) 맞은 것: 같은 종류의 아직 짝 없는 정답 중 가장 많이 겹치는 것
            c = [(M[i, j], -j) for j in range(len(g)) if gc[j] == q[0] and j not in used and M[i, j] >= pos]; j = -max(c)[1] if c else None
            if j is not None: used[j] = first + i
            D.append([q[0], q[1], j is not None, None, None])
        covered = set()
        for i, q in enumerate(p):                              # 2) 틀린 것을 논문의 정의대로 나눈다
            d = D[first + i]
            if d[2]: continue
            same = np.where(gc == q[0], M[i], -1) if len(g) else np.array([-1.0]); other = np.where(gc != q[0], M[i], -1) if len(g) else np.array([-1.0])
            if bg <= same.max() < pos: d[3], j = "Loc", int(same.argmax())
            elif other.max() >= pos: d[3], j = "Cls", int(other.argmax())
            elif same.max() >= pos: d[3] = "Dupe"; continue
            elif max(same.max(), other.max()) <= bg: d[3] = "Bkg"; continue
            else: d[3] = "Both"; continue
            covered.add(j); d[4] = (im, j, gc[j])
            if j not in used: best.setdefault((d[3], im, j), first + i)   # 확신도 순서로 보므로 처음 것이 가장 높다
        for j in range(len(g)):
            if j not in used and j not in covered: miss[gc[j]] += 1
    def score(kind=None):                                      # kind 만 모두 고친 AP
        pts = {c: [] for c in classes}
        for i, (c, s, ok, e, fix) in enumerate(D):
            if e is None or e != kind: pts[c].append((s, ok))
            elif fix and best.get((e, *fix[:2])) == i: pts[int(fix[2])].append((s, True))   # Cls 는 종류를, Loc 는 상자를 고쳐 맞은 것으로 친다. 나머지는 지운다
        v = [ap(pts[c], n_gt[c] - (miss[c] if kind == "Miss" else 0)) for c in classes]; v = [x for x in v if x is not None]; return float(np.mean(v)) if v else 0.0
    base = score(); return {"AP": base, **{k: score(k) - base for k in KINDS}, **{"n_" + k: sum(d[3] == k for d in D) if k != "Miss" else sum(miss.values()) for k in KINDS}}

def confusion(gts, preds, thr, pos=.33):
    """보고서와 같은 방법(기준선 이상, IoU 0.33)으로 센 confusion matrix. 줄 = 진짜 종류와 배경, 칸 = 부른 종류와 놓침. 중복은 뺀다"""
    T = np.zeros((7, 7), int)
    for im, g in gts.items():
        p = sorted([q for q in preds.get(im, []) if q[1] >= thr], key=lambda q: -q[1]); M = ious(np.array([q[2:] for q in p], float).reshape(-1, 4), np.array([t[1:] for t in g], float).reshape(-1, 4)); left = list(range(len(g))); rest = []
        def take(i, same): c = [(M[i, j], j) for j in left if g[j][0] == p[i][0] or not same]; return max(c)[1] if c and max(c)[0] >= pos else None
        for i in range(len(p)):
            j = take(i, True)
            if j is None: rest.append(i)
            else: left.remove(j); T[g[j][0], p[i][0]] += 1
        for i in rest:
            j = take(i, False)
            if j is not None: left.remove(j); T[g[j][0], p[i][0]] += 1
            elif not len(g) or M[i].max() < pos: T[6, p[i][0]] += 1
        for j in left: T[g[j][0], 6] += 1
    return pd.DataFrame(T, index=NAMES + ["배경"], columns=NAMES + ["놓침"])

def selftest():
    """불량 두 개(A: 종류 0, B: 종류 1)가 있는 사진으로, 답을 손으로 풀 수 있는 예"""
    A, B = (0, 0, 100, 100), (300, 300, 400, 400); G = {"x": [(0, *A), (1, *B)]}; off = (300, 300, 400, 330); far = (600, 600, 700, 700); a = (0, .9, *A); b = (1, .8, *B); two = (0, 1)
    near = lambda x, y: abs(x - y) < 1e-6
    def t(name, preds, **want):
        r = tide(G, {"x": preds}, classes=two); w = {"AP": 100.0, **{k: 0.0 for k in KINDS}, **want}; assert all(near(r[k], w[k]) for k in w), (name, {k: r[k] for k in w}, w); print("  맞음:", name, {k: round(r[k], 2) for k in ("AP", *KINDS)})
    t("둘 다 맞음", [a, b])
    t("B 를 놓침. 고치면 종류 1 의 정답이 0개가 되어 평균에서 빠진다", [a], AP=50.0, Miss=50.0)
    t("B 의 상자가 작음 (IoU 0.3)", [a, (1, .8, *off)], AP=50.0, Loc=50.0)
    t("B 의 종류를 틀림. 종류 0 의 틀린 예측이 A 보다 확신도가 낮아 AP 0 은 100 그대로", [a, (0, .8, *B)], AP=50.0, Cls=50.0)
    t("B 의 종류를 틀리고 확신도가 A 보다 높음. AP 0 은 1/2 라 50", [a, (0, .95, *B)], AP=25.0, Cls=75.0)
    t("종류도 상자도 틀림 (확신도 높음). 지우면 AP 0 이 50 -> 100. B 는 짚지 않은 것이라 Miss", [a, (0, .95, *off)], AP=25.0, Both=25.0, Miss=25.0)
    t("A 를 두 번 짚음. 둘째가 첫째보다 확신도가 낮아 AP 는 그대로", [a, (0, .85, *A), b])
    t("배경을 A 보다 높은 확신도로 짚음. AP 0 은 50", [a, b, (0, .95, *far)], AP=75.0, Bkg=25.0)
    G2 = {"x": [(0, *A), (0, *B)]}; r = tide(G2, {"x": [a]}, classes=(0,)); assert near(r["AP"], 51 / 101 * 100) and near(r["Miss"], 50 / 101 * 100), r; print("  맞음: 같은 종류 둘 중 하나를 놓침 (AP = 51/101)", round(r["AP"], 2), round(r["Miss"], 2))
    r = tide(G2, {"x": [a, (0, .8, *A), (0, .7, *far), (0, .6, *B)]}, classes=(0,)); assert near(r["AP"], (51 + 50 * .5) / 101 * 100) and near(r["Dupe"], (50 * 2 / 3 - 25) / 101 * 100) and near(r["Bkg"], (50 * 2 / 3 - 25) / 101 * 100), r; print("  맞음: 중복과 배경이 하나씩 끼어 precision 1/2. 하나를 지우면 2/3", {k: round(r[k], 2) for k in ("AP", "Dupe", "Bkg")})
    c = confusion(G, {"x": [a, (0, .8, *B), (1, .7, *far), (0, .3, *far)]}, .5); assert c.values.sum() == 3 and c.loc["open", "open"] == c.loc["short", "open"] == c.loc["배경", "short"] == 1; print("  맞음: confusion matrix"); print("작은 예 모두 맞음")

GTS = {}
def one(a):
    lab, en, seed, path, thr, ids, pos = a; d = pd.read_csv(path, dtype={"image": str}); d = d[(d["set"] == "test") & d.image.isin(set(ids))]; P = {i: [] for i in ids}
    for r in d.itertuples(): P[r.image].append((int(r.cls), r.conf, r.x1, r.y1, r.x2, r.y2))
    G = {i: GTS[i] for i in ids}; return [{"setting": lab, "seed": int(seed), "iou": p, **tide(G, P, pos=p)} for p in pos], confusion(G, P, float(thr))

def draw(R, runs, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    en = {r[0]: r[1] for r in runs}; labs = list(en); pal = ["#9a9a9a", "#f47230", "#257de0", "#008a17", "#7a4fd0", "#c98a00"]; col = {l: pal[n % 6] for n, l in enumerate(labs)}; col.update({r[0]: r[5] for r in runs if len(r) > 5})
    text = {"Cls": "Class\nwrong type", "Loc": "Localization\nbox is off", "Both": "Both\ntype and box", "Dupe": "Duplicate\nsame defect again", "Bkg": "Background\nnothing there", "Miss": "Missed\nno box at all"}; q = R[R.iou == .5]; rest = [k for k in KINDS if k != "Loc"]
    split = q.Loc.max() > 3 * q[rest].to_numpy().max(); parts = [["Loc"], rest] if split else [KINDS]          # 상자 실수만 유난히 크면 눈금을 따로 쓴다
    fig, axes = plt.subplots(1, len(parts), figsize=(12.5, 4.9), width_ratios=(1, 4) if split else (1,), squeeze=False); w = .86 / len(labs)
    for ax, ks in zip(axes[0], parts):
        top = max(q[ks].to_numpy().max(), .5) * 1.14
        for n, l in enumerate(labs):
            for k, e in enumerate(ks):
                v = q[q.setting == l][e]; x = k + (n - (len(labs) - 1) / 2) * w; ax.bar(x, v.mean(), w * .9, color=col[l], label=en[l] if k == 0 else None, zorder=2); ax.plot([x] * len(v), v, "o", ms=3.6, color="#191919", mec="white", mew=.5, zorder=3); ax.text(x, max(v.max(), v.mean(), 0) + top * .018, f"{v.mean():.1f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(ks)), [text[k] for k in ks], fontsize=10); ax.set_ylim(min(0, q[ks].to_numpy().min() * 1.1), top); ax.tick_params(length=0); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True); [z.set_visible(False) for z in ax.spines.values()]
    fig.suptitle("TIDE: how many points AP50 would gain if only this kind of error were fixed", x=.008, ha="left", fontsize=12.5); fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower left", ncol=3, frameon=False, fontsize=9.5)
    fig.text(.995, .015, "Bar = mean, dot = one seed" + (". Left and right use different scales" if split else ""), ha="right", color="#666666", fontsize=9); fig.tight_layout(rect=(0, .07 if len(labs) <= 3 else .11, 1, 1)); fig.savefig(out, dpi=130); print("저장:", out)

if __name__ == "__main__":
    A = argparse.ArgumentParser(); A.add_argument("--selftest", action="store_true"); A.add_argument("--data"); A.add_argument("--splits"); A.add_argument("--out", default="."); A.add_argument("--fig", default="tide.png"); A.add_argument("--part", default="test_new"); A.add_argument("--run", action="append", default=[]); A.add_argument("--no-confusion", action="store_true"); A.add_argument("--iou", type=float, nargs="+", default=[.5, .33]); A = A.parse_args()
    selftest()
    if A.selftest: sys.exit()
    root = Path(A.data) / "PCBData"
    for name in ("trainval.txt", "test.txt"):
        for l in open(root / name):
            if l.strip(): i, b = l.split(); GTS[Path(i).stem] = [(q[4] - 1, *q[:4]) for q in (list(map(int, r.replace(",", " ").split())) for r in open(root / b) if r.strip())]
    sp = pd.read_csv(A.splits, dtype=str); ids = sp[sp.part == A.part].image.tolist(); runs = [r.split(",") for r in A.run]; print(f"\n사진 {len(ids)}장, 불량 {sum(len(GTS[i]) for i in ids)}개, 실행 {len(runs)}개")
    with ProcessPoolExecutor() as ex: res = list(ex.map(one, [(*r[:5], ids, A.iou) for r in runs]))
    R = pd.DataFrame([x for t, _ in res for x in t]); out = Path(A.out); (out / "logs").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True); R.round(3).to_csv(out / "logs" / "tide.csv", index=False)
    pd.set_option("display.width", 220)
    for p in A.iou: q = R[R.iou == p].drop(columns="iou"); print(f"\n맞은 자리 기준 IoU {p}: 시드별"); print(q.round(2).to_string(index=False)); print("시드 평균"); print(q.drop(columns="seed").groupby("setting", sort=False).mean().round(2).to_string())
    T = {}
    for r, (_, c) in zip(runs, res): T[r[0]] = T.get(r[0], 0) + c
    if not A.no_confusion: pd.concat(T, names=["setting", "real"]).to_csv(out / "logs" / "confusion.csv")
    for l, c in T.items(): print(f"\nconfusion matrix, {l} (줄 = 진짜, 칸 = 부른 종류, 시드 3개 합)"); print(c.to_string())
    draw(R, runs, out / "figures" / A.fig)
