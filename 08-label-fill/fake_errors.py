"""일부러 만든 답으로 묶음 채점법을 시험한다 (README 7-8의 통과 기준).  python fake_errors.py"""
import numpy as np, pandas as pd
from rescore_groups import G, N, H, W
from group_score import score_one, deteval, iou, area
RULES = ("one", "union", "enclose", "deteval_on_rest")
def clip(b): return np.clip(b, 0, W)
def scale(b, k):    # 넓이를 k배로
    c, h = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) / 2 * np.sqrt(k); return clip(np.r_[c - h, c + h])
def shift(b):
    w = b[2] - b[0]; d = w if b[2] + w <= W else -w; return b + [d, 0, d, 0]
def hull(B): return np.r_[B[:, :2].min(0), B[:, 2:].max(0)]
def gap(a, b): return float(np.hypot(max(a[0] - b[2], b[0] - a[2], 0), max(a[1] - b[3], b[1] - a[3], 0)))
def thirds(b, f=.05):    # 긴 쪽을 셋으로, 사이를 길이의 5%씩 띄움
    k = int(b[3] - b[1] > b[2] - b[0]); L = b[k + 2] - b[k]; w = L * (1 - 2 * f) / 3; o = []
    for i in range(3): q = b.copy(); q[k] = b[k] + i * (w + L * f); q[k + 2] = q[k] + w; o.append(q)
    return np.array(o)
def main():
    rows = []; add = lambda test, cls, rule, n, ok, extra=0: rows.append(dict(test=test, cls=N[cls], rule=rule, n=n, ok=ok, extra=extra))
    seen = []
    for (im, c), B in G.items():
        n = len(B)
        for r in RULES:
            add("그대로", c, r, n, int((score_one(B, B, r)[0] > 0).sum())); 
            for name, f in (("3배로 키움", lambda b: scale(b, 3)), ("3분의 1로 줄임", lambda b: scale(b, 1 / 3)), ("자기 폭만큼 옮김", shift)):
                bad = np.array([f(b) for b in B]); one = [score_one(B, b[None], "one")[1][0] > 0 for b in bad]; new = [score_one(B, b[None], r)[1][0] > 0 for b in bad]
                add(name, c, r, n, sum(new), sum(x and not y for x, y in zip(new, one)))
                add(name + " (한꺼번에)", c, r, n, int((score_one(B, bad, r)[1] > 0).sum()), int((score_one(B, bad, r)[1] > 0).sum() - (score_one(B, bad, "one")[1] > 0).sum()))
            if n > 1: add("사진 전체", c, r, 1, int((score_one(B, np.array([[0, 0, W, W]]), r)[1] == 2).any()))
            s = [score_one(B, thirds(b), r) for b in B]; add("셋으로 나눔", c, r, n, sum(int(x[0][i] > 0) for i, x in enumerate(s)))
            for i in range(n):
                for k in range(i):
                    d = gap(B[i], B[k]); name = "50픽셀 넘게 먼 둘을 묶음" if d > 50 else "10픽셀 안의 둘을 묶음" if d <= 10 else "10~50픽셀의 둘을 묶음"
                    g_, p_, ev = score_one(B, hull(B[[i, k]])[None], r); add(name, c, r, 1, int((g_[[i, k]] > 0).all()), int(p_[0] == 1))
                    if r == "union": seen.append(dict(image=im, cls=N[c], gap=round(d, 1), ok=bool((g_[[i, k]] > 0).all()), first=int(p_[0] == 1), iou=round(ev[0][3], 3) if ev else np.nan))
    T = pd.DataFrame(rows); S = T.groupby(["test", "rule"], sort=False)[["n", "ok", "extra"]].sum(); S["ok_pct"], S["extra_pct"] = (100 * S.ok / S.n).round(2), (100 * S.extra / S.n).round(2); print(S.to_string())
    # 모든 사진에 아홉 종류마다 사진 전체 상자
    full = np.array([[0, 0, W, W]]); tot = sum(len(b) for b in G.values())
    for r in RULES: q = [score_one(B, full, r) for B in G.values()]; print("사진마다 전체 상자 9개", r, "recall %.2f%%" % (100 * sum((x[0] > 0).sum() for x in q) / tot), "precision %.2f%%" % (100 * sum((x[1] > 0).sum() for x in q) / (2051 * 9)))
    P = pd.DataFrame(seen); near = P[P.gap <= 10]; print("10픽셀 안의 둘 (영역 합)\n", near.groupby("cls").agg(n=("ok", "size"), ok=("ok", "mean"), 하나와만_짝=("first", "mean"), iou=("iou", "median")).round(2).to_string())
    print(pd.cut(P.gap, [-1, 0, 5, 10, 20, 35, 50, 400]).pipe(lambda k: P.groupby(k, observed=True).agg(n=("ok", "size"), ok=("ok", "mean"), first=("first", "mean"))).round(3).to_string())
    T.groupby(["test", "cls", "rule"], sort=False)[["n", "ok", "extra"]].sum().reset_index().to_csv(H / "error-analysis" / "group_fake_errors.csv", index=False); P.to_csv(H / "error-analysis" / "group_fake_pairs.csv", index=False)


if __name__ == "__main__": main()
