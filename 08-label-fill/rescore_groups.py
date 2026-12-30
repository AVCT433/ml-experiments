"""저장된 예측 8개를 묶음을 인정하는 채점법으로 다시 채점하고, 일부러 만든 답으로 시험한다 (README 7-8).  python rescore_groups.py   (GPU 필요 없음)"""
from pathlib import Path
import numpy as np, pandas as pd
from group_score import score, area, iou
H = Path(__file__).parent; L7, L8 = H.parent / "07-dspcbsd" / "logs", H / "logs"; BOX = ["x1", "y1", "x2", "y2"]; W = 226.
N = ["short", "spur", "spurious_copper", "open", "mousebite", "hole_breakout", "scratch", "conductor_foreign", "base_foreign"]
g = pd.read_csv(L8 / "defects_model_s42.csv", dtype={"image": str}); g["c"] = g.cls.map(N.index); several = ~g.main.values; n_img = 2051
j = pd.read_csv(H / "judged.csv", dtype={"image": str}); j = j[(j.part == "val") & j.verdict.isin(["missing", "unclear"])]; J = {i: q[BOX].values.astype(float) for i, q in j.groupby("image")}
KEY = {k: q.index.values for k, q in g.groupby(["image", "c"])}; G = {k: g.loc[v, BOX].values.astype(float) for k, v in KEY.items()}
ARMS = {"base": "원래 라벨", "model": "모델 혼자", "claude": "Claude", "yolo": "YOLOv8s (07)"}; SM = pd.read_csv(L8 / "summary.csv").set_index("run")
def path(a, s): return L7 / f"preds_{'rfdetr' if a == 'base' else 'yolov8s'}_s{s}.csv.gz" if a in ("base", "yolo") else L8 / f"preds_{a}_s{s}.csv.gz"
def own(a, s): return float(pd.read_csv(L7 / f"row_{'rfdetr' if a == 'base' else 'yolov8s'}_s{s}.csv").threshold[0]) if a in ("base", "yolo") else float(SM.threshold[f"{a}_s{s}"])
def load(a, s):
    p = pd.read_csv(path(a, s), dtype={"image": str}); p = p[(p.part == "val") & (p.conf >= .05)].sort_values("conf", ascending=False, kind="stable").reset_index(drop=True)
    p["doubt"] = False    # 07의 6-5에서 표시가 빠졌거나 애매하다고 본 자리
    for i, q in p.groupby("image"):
        if i in J: p.loc[q.index, "doubt"] = [iou(b, J[i]).max() >= .5 for b in q[BOX].values.astype(float)]
    return p
def run(p, t, rule, **kw):
    q = p[p.conf >= t]; K = {k: v for k, v in q.groupby(["image", "cls"]).groups.items()}; R = score(G, {k: q.loc[v, BOX].values.astype(float) for k, v in K.items()}, rule, **kw); f, h = np.zeros(len(g)), pd.Series(0., index=q.index); ev = []
    for k, r in R.items():
        if k in KEY: f[KEY[k]] = r[0]
        if k in K: h[K[k]] = r[1]
        if len(r) > 2: ev += [(k, *e) for e in r[2]]
    return f, h, q, ev
def nums(f, h, q, rule):
    s = (lambda v: v) if rule == "deteval" else (lambda v: v > 0); n = h[h >= 0]; r, p = float(np.mean(s(f))), float(np.mean(s(n))) if len(n) else 0.    # -1: 나눈 상자 묶음은 첫 상자만 센다
    return dict(recall=r, precision=p, f1=2 * r * p / max(r + p, 1e-9), several=float(np.mean(s(f[several]))), wrong100=float(((h == 0) & ~q.doubt).sum() / n_img * 100))

if __name__ == "__main__":
    PR = {(a, s): load(a, s) for a in ARMS for s in (42, 43)}; rows, EV = [], []
    for (a, s), p in PR.items():
        t = own(a, s)
        for rule, kw in (("one", {}), ("union", {}), ("enclose", {}), ("deteval_on_rest", {}), ("deteval", {}), ("deteval", {"pen": 1.}), ("union", {"center": True}), ("union", {"first": True})):
            f, h, q, ev = run(p, t, rule, **kw); name = rule + ("_nopen" if kw.get("pen") else "_center" if kw.get("center") else "_first" if kw.get("first") else ""); d = dict(model=a, seed=s, rule=name, threshold=t, **nums(f, h, q, rule))
            if rule != "deteval": ok = [e for e in ev if e[5]]; d |= dict(merge_ok=sum(e[1] == "merge" for e in ok), grow_ok=sum(e[1] == "grow" for e in ok), grow_no=sum(e[1] == "grow" and not e[5] for e in ev), merge_no=sum(e[1] == "merge" and not e[5] for e in ev), split_ok=sum(e[1] == "split" for e in ok), split_no=sum(e[1] == "split" and not e[5] for e in ev), labels_merge=int((f == 2).sum()), labels_split=int((f == 3).sum()), lost_one=int(((f == 0)).sum()))
            rows.append(d)
            if name in ("one", "union"): rows[-1] |= {f"r_{c}": float((f[g.cls == c] > 0).mean()) for c in N}
            if name in ("one", "union"):    # FP를 맞춘 비교: 애매한 자리를 뺀 틀린 상자가 100장당 25개가 되는 기준선
                lo, hi = .05, .95
                for _ in range(12):
                    m = (lo + hi) / 2; w = nums(*run(p, m, rule)[:3], rule)["wrong100"]; lo, hi = (m, hi) if w > 25 else (lo, m)
                z = nums(*run(p, hi, rule)[:3], rule); rows[-1] |= dict(fp25_threshold=hi, fp25_recall=z["recall"], fp25_several=z["several"])
            if name in ("union", "union_first", "enclose"): EV += [dict(rule=name, model=a, seed=s, image=k[0], cls=N[k[1]], kind=e, ok=bool(ok), iou=round(u, 3), n=len(c)) for k, e, _, c, u, ok in ev]
    T = pd.DataFrame(rows); T.round(5).to_csv(L8 / "group_scores.csv", index=False); E = pd.DataFrame(EV); E.to_csv(H / "error-analysis" / "group_cases.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(T[["model", "seed", "rule", "recall", "precision", "f1", "several", "merge_ok", "merge_no", "grow_ok", "grow_no", "split_ok", "split_no", "labels_merge", "labels_split", "fp25_several"]].round(4).to_string())
    print((T.groupby(["rule", "model"])[["recall", "precision", "f1", "several", "fp25_several", "wrong100"]].mean() * 100).round(1).to_string())
    c = T[T.rule.isin(["one", "union"])].groupby(["model", "rule"])[[f"r_{x}" for x in N]].mean().mul(100).round(1); print(c.T.to_string())
    print(E[E.rule == "union"].groupby(["model", "cls", "kind", "ok"]).size().unstack(fill_value=0).to_string())
