"""묶어서 맞힌 것도 인정하는 채점법 (README 7-8).

score(정답, 예측, 기준선)은 한 종류씩, 사진 한 장씩 본다.
  1단계  원래대로 하나씩 짝짓기: 확신도 높은 상자부터, IoU 0.5 이상인 라벨 중 IoU가 가장 큰 것과
  2단계  묶음: 상자마다 (짝이 있는 상자도) 자기 짝 라벨과, 덮었지만 아직 못 찾은 라벨을 모은다.
         라벨이 둘 이상이고 상자와 라벨 영역 합의 IoU가 0.5 이상이면 모두 찾은 것
  3단계  나눔: 남은 라벨마다, 넓이의 절반 넘게 그 안에 들어온 남은 상자를 모은다.
         상자가 둘 이상이고 라벨과 상자 영역 합의 IoU가 0.5 이상이면 라벨은 찾은 것, 상자들은 합쳐서 정답 하나 (첫 상자 3, 나머지 -1: 세지 않음)
덮는다 = 라벨 넓이의 절반 넘게 상자 안에 들어온다. 다른 상자가 이미 찾은 라벨은 넣지 않는다.
rule: "one"(1단계만) / "union"(영역 합, 이 보고서의 규칙) / "enclose"(둘러싸는 큰 네모) / "deteval_on_rest"(2단계를 DetEval 조건으로)
12월 30일 밤 9시 19분에 적은 처음 규칙은 first=True다 (짝이 있는 상자는 2단계에서 빼고, 3단계의 상자를 모두 따로 정답으로 센다).
"""
import numpy as np

def area(b): return np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)

def inter(p, B):
    return np.clip(np.minimum(p[2], B[:, 2]) - np.maximum(p[0], B[:, 0]), 0, None) * np.clip(np.minimum(p[3], B[:, 3]) - np.maximum(p[1], B[:, 1]), 0, None)

def iou(p, B): i = inter(p, B); return i / np.maximum(area(p) + area(B) - i, 1e-9)

def union_area(B):
    """상자들이 차지하는 넓이. 겹친 곳은 한 번만 센다."""
    if len(B) == 1: return float(area(B)[0])
    x, y = np.unique(B[:, [0, 2]]), np.unique(B[:, [1, 3]]); on = np.zeros((len(x) - 1, len(y) - 1), bool)
    for b in B: on[(x[:-1] >= b[0]) & (x[1:] <= b[2])] |= (y[:-1] >= b[1]) & (y[1:] <= b[3])
    return float((np.diff(x)[:, None] * np.diff(y)[None] * on).sum())

def group_iou(one, many, rule="union"):
    """상자 하나와 상자 여럿의 IoU"""
    if rule == "enclose": return float(iou(one, np.r_[many[:, :2].min(0), many[:, 2:].max(0)][None])[0])
    c = np.c_[np.maximum(many[:, :2], one[:2]), np.minimum(many[:, 2:], one[2:])]; c = c[area(c) > 0]
    i = union_area(c) if len(c) else 0.; return i / (area(one) + union_area(many) - i)

def score_one(gt, pred, rule="union", t=.5, cover=.5, center=False, first=False):
    """한 사진, 한 종류. pred는 확신도 높은 순. 돌려주는 것: 라벨마다 0 놓침, 1 하나씩, 2 묶음, 3 나눔 / 상자마다 같은 표시 / 묶음 목록"""
    G, P, ev, mate = np.zeros(len(gt), int), np.zeros(len(pred), int), [], {}
    for q, p in enumerate(pred):
        if len(gt) == 0: break
        v = np.where(G == 0, iou(p, gt), -1); k = v.argmax()
        if v[k] >= t: G[k] = P[q] = 1; mate[q] = k
    if rule == "one": return G, P, ev
    def inside(box, B):    # B가 box 안에 덮였나
        if rule == "deteval_on_rest": return inter(box, B) >= .8 * area(B)
        if center: x, y = (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2; return (x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])
        return inter(box, B) > cover * area(B)
    for q in range(len(pred)):
        c = np.where((G == 0) & inside(pred[q], gt))[0] if len(gt) else []
        own = [mate[q]] if P[q] == 1 else []
        if (own and (first or not len(c))) or len(own) + len(c) < 2: continue
        c = np.r_[own, c].astype(int); u = group_iou(pred[q], gt[c], rule); ok = inter(pred[q], gt[c]).sum() >= .4 * area(pred[q]) if rule == "deteval_on_rest" else u >= t; ev.append(("grow" if own else "merge", q, c, u, ok))
        if ok: G[c[len(own):]] = 2; P[q] = 1 if own else 2    # 짝이던 라벨과 상자는 1 그대로
    left = []
    for k in np.where(G == 0)[0]:
        c = np.where((P == 0) & (inter(gt[k], pred) >= .4 * area(pred) if rule == "deteval_on_rest" else inside(gt[k], pred)))[0] if len(pred) else []
        if len(c) >= 2: left.append((c[0], k))
    for _, k in sorted(left):
        c = np.where((P == 0) & (inter(gt[k], pred) >= .4 * area(pred) if rule == "deteval_on_rest" else inside(gt[k], pred)))[0]
        if len(c) < 2: continue
        u = group_iou(gt[k], pred[c], rule); ok = inter(gt[k], pred[c]).sum() >= .8 * area(gt[k]) if rule == "deteval_on_rest" else u >= t; ev.append(("split", k, c, u, ok))
        if ok: G[k] = 3; P[c] = 3 if first else -1; P[c[0]] = 3
    return G, P, ev

def deteval(gt, pred, tr=.8, tp=.4, pen=.8):
    """DetEval (Wolf, Jolion 2006): 라벨 넓이의 tr 이상, 상자 넓이의 tp 이상이 겹쳐야 한다. 묶거나 나눈 것은 pen점. 라벨 점수와 상자 점수를 돌려준다"""
    g, d = np.zeros(len(gt)), np.zeros(len(pred))
    if not len(gt) or not len(pred): return g, d
    I = np.array([inter(b, pred) for b in gt]); s, u = I / np.maximum(area(gt)[:, None], 1e-9), I / np.maximum(area(pred)[None], 1e-9); M = (s >= tr) & (u >= tp)
    for i, j in zip(*np.where(M)):
        if M[i].sum() == 1 and M[:, j].sum() == 1: g[i] = d[j] = 1
    for i in np.where(g == 0)[0]:
        c = np.where((d == 0) & (u[i] >= tp))[0]
        if len(c) >= 2 and s[i, c].sum() >= tr: g[i] = pen; d[c] = pen
        elif len(c) == 1 and s[i, c[0]] >= tr: g[i] = d[c[0]] = 1
    for j in np.where(d == 0)[0]:
        c = np.where((g == 0) & (s[:, j] >= tr))[0]
        if len(c) >= 2 and u[c, j].sum() >= tp: g[c] = pen; d[j] = pen
        elif len(c) == 1 and u[c[0], j] >= tp: g[c[0]] = d[j] = 1
    return g, d

def score(G, P, rule="union", **kw):
    """G, P: {(사진, 종류): 상자 배열}. P는 확신도 높은 순. 라벨 표시와 상자 표시를 같은 키로 돌려준다"""
    none = np.zeros((0, 4)); return {k: (deteval(G.get(k, none), P.get(k, none), **kw) if rule == "deteval" else score_one(G.get(k, none), P.get(k, none), rule, **kw)) for k in {**G, **P}}

if __name__ == "__main__":    # 손으로 답을 아는 경우로 확인
    f = lambda *b: np.array(b, float); a, b = [0, 0, 10, 10], [12, 0, 22, 10]
    assert union_area(f(a, [5, 0, 15, 10])) == 150 and union_area(f(a, b)) == 200 and union_area(f(a, a)) == 100
    r = np.random.default_rng(0)
    for _ in range(300):    # 정수 격자에 칠해서 센 값과 같은지
        B = r.integers(0, 30, (r.integers(1, 6), 4)).astype(float); B = np.c_[np.minimum(B[:, :2], B[:, 2:]), np.maximum(B[:, :2], B[:, 2:]) + 1]; g = np.zeros((40, 40), bool); [g.__setitem__((slice(int(x[0]), int(x[2])), slice(int(x[1]), int(x[3]))), True) for x in B]; assert union_area(B) == g.sum()
        o = np.array([5, 5, 25, 20.]); h = np.zeros((40, 40), bool); h[5:25, 5:20] = True; assert abs(group_iou(o, B) - (g & h).sum() / (g | h).sum()) < 1e-9
    assert score_one(f(a, b), f([0, 0, 22, 10]))[:2][0].tolist() == [2, 2]                      # 붙은 둘을 묶음
    assert score_one(f(a, [90, 0, 100, 10]), f([0, 0, 100, 10]))[0].tolist() == [0, 0]            # 먼 둘을 묶음: 인정 안 함
    assert score_one(f(a, [90, 0, 100, 10]), f([0, 0, 100, 10]), "enclose")[0].tolist() == [2, 2]
    assert score_one(f([0, 0, 30, 10]), f([0, 0, 10, 10], [10, 0, 20, 10], [20, 0, 30, 10]), first=True)[1].tolist() == [3, 3, 3]
    assert score_one(f([0, 0, 30, 10]), f([0, 0, 10, 10], [10, 0, 20, 10], [20, 0, 30, 10]))[1].tolist() == [3, -1, -1]    # 셋으로 나눔: 합쳐서 정답 하나
    assert score_one(f([0, 0, 30, 10]), f([0, 0, 30, 10], [0, 0, 10, 10], [10, 0, 20, 10]))[1].tolist() == [1, 0, 0]    # 이미 찾은 라벨에 남은 상자는 FP
    assert score_one(f(a, b), f([0, 0, 22, 10], [0, 0, 22, 10]))[1].tolist() == [2, 0]            # 같은 묶음을 또 짚으면 FP
    assert score_one(f(a, b), f(a, [0, 0, 22, 10]))[0].tolist() == [1, 0]                        # 먼저 하나를 맞힌 뒤의 큰 상자
    assert score_one(f([0, 0, 20, 10], [20, 0, 26, 10]), f([0, 0, 26, 10]))[0].tolist() == [1, 2]    # 큰 라벨과 짝이 된 상자에 든 작은 라벨
    assert score_one(f([0, 0, 20, 10], [20, 0, 26, 10]), f([0, 0, 26, 10]), first=True)[0].tolist() == [1, 0]
    assert score_one(f([0, 0, 20, 10], [20, 0, 26, 10]), f([0, 0, 26, 10], [20, 0, 26, 10]))[0].tolist() == [1, 1]    # 자기 상자가 있는 라벨은 그 상자의 것
    print("ok")
