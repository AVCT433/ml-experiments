"""틀린 사진 몇 장에 정답(초록)과 예측(빨강 점선) 상자를 그린다. DeepPCB 사진이 들어간 그림이 나온다.

  python draw_examples.py logs DeepPCB        # figures/5_examples.png
"""
import cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from analyze_types import LOG, PCB, NAMES, GT, runs, new, iou

FIG = LOG.resolve().parent / "figures"; FIG.mkdir(exist_ok=True); H = 48; GREEN, RED, TEXT, MUTED = "#008a17", "#ec4647", "#191919", "#666666"
PATH = {l.split()[0].split("/")[-1][:-4]: str(PCB / l.split()[0][:-4]) for l in open(PCB / "test.txt") if l.strip()}
img = lambda i, normal=False: cv2.imread(PATH[i] + ("_temp.jpg" if normal else "_test.jpg"), 0)
thr = {(r.frac, r.seed): r.threshold for r in runs.itertuples()}; PRED = {}
def pred(f, s, i, kind="test"):
    if (f, s) not in PRED: d = pd.read_csv(LOG / f"preds_f{f}_s{s}.csv.gz", dtype={"image": str}); PRED[f, s] = d[(d.conf >= thr[f, s])].groupby(["set", "image"])
    g = PRED[f, s]; return list(g.get_group((kind, i))[["cls", "conf", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None)) if (kind, i) in g.groups else []
def crop(m, b):
    cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2); return cv2.copyMakeBorder(m, H, H, H, H, cv2.BORDER_CONSTANT, value=150)[cy:cy + 2 * H, cx:cx + 2 * H], cx - H, cy - H
def show(ax, m, b, title, real=(), said=()):
    c, ox, oy = crop(m, b); ax.imshow(c, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_xlim(-.5, 2 * H - .5); ax.set_ylim(2 * H - .5, -.5)
    for boxes, col, ls, up in ((real, GREEN, "-", True), (said, RED, (0, (4, 2)), False)):
        for (n, *q) in boxes:
            x1, y1, x2, y2 = q[0] - ox, q[1] - oy, q[2] - ox, q[3] - oy
            if not (0 < (x1 + x2) / 2 < 2 * H and 0 < (y1 + y2) / 2 < 2 * H): continue
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, ls=ls, lw=2.2))
            ax.text(max(x1, 1), y1 - 2 if up else y2 + 2, n, color="white", fontsize=8.5, va="bottom" if up else "top", bbox=dict(fc=col, ec="none", pad=1.5))
    ax.set_title(title, fontsize=10, loc="left", color=TEXT); ax.set_xticks([]); ax.set_yticks([])
    for q in ax.spines.values(): q.set_color("#b8b8b8")
def twin(c, m, b, hits):                                        # 이 헛경보 자리와 가장 비슷하게 생긴, 맞게 찾은 같은 종류의 진짜 불량
    a = crop(m, b)[0][14:-14, 14:-14].astype(np.float32)
    return max((cv2.matchTemplate(crop(img(i), GT[i][g][1:])[0].astype(np.float32), a, cv2.TM_CCOEFF_NORMED).max(), i, g) for i, g in hits if GT[i][g][0] == c)

R = lambda i: [(NAMES[t[0]], *t[1:]) for t in GT[i]]; Q = lambda p: [(f"{NAMES[q[0]]} {q[1]:.2f}", *q[2:]) for q in p]
fig, axes = plt.subplots(3, 6, figsize=(15, 9.8)); K = (100, 42)
for n, (i, g) in enumerate([("90100059", 3), ("90100066", 4), ("90100075", 1)]):                       # 가. 시드 3개가 모두 놓친 short
    b = GT[i][g][1:]; show(axes[0, 2 * n], img(i), b, "Inspected", R(i), Q(pred(*K, i))); show(axes[0, 2 * n + 1], img(i, True), b, "Normal board, same place")
hits = [(i, g) for i in new for g, t in enumerate(GT[i]) if any(q[0] == t[0] and iou(t[1:], q[2:]) >= .5 for q in pred(*K, i))]
for n, (i, c) in enumerate([("12300235", 1), ("12000593", 5), ("90100042", 4)]):                        # 나. 정상 사진에서 울린 헛경보
    al = pred(*K, i, "test_temp"); q = max([q for q in al if q[0] == c], key=lambda q: q[1]); s, j, g = twin(c, img(i, True), q[2:], hits)
    show(axes[1, 2 * n], img(i, True), q[2:], "Normal board: false alarm", (), Q(al)); show(axes[1, 2 * n + 1], img(j), GT[j][g][1:], f"A real {NAMES[c]}, found", R(j), Q(pred(*K, j))); print(i, NAMES[c], "닮은 진짜 불량", j, g, round(s, 2))
def called(real, said):                                         # 90장 모델이 real 을 said 라고만 부른 첫 번째 자리
    for i in reversed(new):
        for g, t in enumerate(GT[i]):
            for s in (42, 43, 44):
                near = [q[0] for q in pred(10, s, i) if iou(t[1:], q[2:]) >= .33] if t[0] == real else []
                if near == [said]: return 10, s, i, g
for n, (f, s, i, g) in enumerate([called(0, 2), called(2, 0), (100, 42, "44000052", 6)]):               # 다. 종류 틀림 둘, 학습에 나온 묶음 44000 의 놓친 spur
    t = GT[i][g]; print(i, NAMES[t[0]], f, s)
    show(axes[2, 2 * n], img(i), t[1:], f"Inspected ({f * 9} images, seed {s})", R(i), Q(pred(f, s, i))); show(axes[2, 2 * n + 1], img(i, True), t[1:], "Normal board, same place")
fig.tight_layout(rect=(0, 0, 1, .94), h_pad=4.2, w_pad=.6)
for k, t in enumerate(("A. Real shorts missed by all 3 seeds (900 training images)", "B. False alarms on normal boards, next to the most similar real defect the model found", "C. Open and mousebite mixed up (left two, 90 training images), and a missed spur from group44000 (right)")):
    fig.text(.008, axes[k, 0].get_position().y1 + .028, t, fontsize=12, color=TEXT, weight="bold")
fig.text(.008, .985, "Green = real defect. Red dashed = model, with its confidence. Images: DeepPCB (Tang et al.)", fontsize=10, color=MUTED, va="top")
fig.savefig(FIG / "5_examples.png", dpi=130); print("저장: figures/5_examples.png")
