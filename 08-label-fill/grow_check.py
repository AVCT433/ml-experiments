"""7-8에서 드러난 빈틈을 메우는 확장(grow)의 영향. 정한 규칙에는 넣지 않았다.  python grow_check.py"""
import numpy as np, pandas as pd
from rescore_groups import *
from fake_errors import scale, shift, hull, gap
from group_score import score_one
rows = []
for a in ARMS:
    for s in (42, 43):
        p = load(a, s); t = own(a, s)
        for name, kw in (("정한 규칙", {}), ("확장", {"grow": True})): f, h, q, ev = run(p, t, "union", **kw); rows.append(dict(model=a, seed=s, how=name, **nums(f, h, q, "union"), merged=int((f == 2).sum()), split=int((f == 3).sum()), grow_ok=sum(e[1] == "grow" and bool(e[5]) for e in ev), grow_no=sum(e[1] == "grow" and not e[5] for e in ev)))
T = pd.DataFrame(rows); print(T.round(4).to_string()); print((T.groupby(["how", "model"])[["recall", "precision", "f1", "several"]].mean() * 100).round(1).to_string()); T.round(5).to_csv(L8 / "group_scores_grow.csv", index=False)
n = {}
def cnt(k, ok): v = n.setdefault(k, [0, 0]); v[0] += 1; v[1] += bool(ok)
for B in G.values():
    r = lambda b, **k: (score_one(B, b[None], "union", **k)[0] > 0)
    for i in range(len(B)):
        for name, b in (("3배로 키움: 라벨이 더 인정", scale(B[i], 3)), ("3분의 1로 줄임: 라벨이 더 인정", scale(B[i], 1 / 3)), ("옮김: 라벨이 더 인정", shift(B[i]))): cnt(name, r(b, grow=True).sum() > (score_one(B, b[None], "one")[0] > 0).sum())
        for k in range(i): d = gap(B[i], B[k]); cnt("50픽셀 넘게 먼 둘" if d > 50 else "10픽셀 안의 둘" if d <= 10 else "그 사이의 둘", r(hull(B[[i, k]]), grow=True)[[i, k]].all())
    if len(B) > 1: cnt("사진 전체", r(np.array([0, 0, W, W]), grow=True).sum() > 1)
print({k: (*v, round(100 * v[1] / v[0], 1)) for k, v in n.items()})
