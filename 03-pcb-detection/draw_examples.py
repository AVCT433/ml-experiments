"""보고서에 넣는 기판 사진 그림을 만든다. 사진은 DeepPCB (Tang 외) 에서 받은 것을 잘라 쓴다.

  python draw_examples.py logs DeepPCB

  figures/0_defect_types.png            불량 종류별 예시 (정상 사진과 불량 사진 짝)
  figures/5_two_photos.png              배경 FP를 두 종류의 사진에서 따로 센다
  figures/6_not_same_place.png          같은 자리인데 한쪽 사진에서만 나온 배경 FP
  figures/7_real_vs_false.png           진짜 불량과 배경 FP를 정상 사진과 견주기
  figures/8_examples.png                틀린 자리 예시 (놓친 short, 배경 FP, 종류 틀림)
  figures/9_board_groups.png            처음 보는 기판 네 묶음의 정상 사진
  figures/10_crowding.png               둘레가 복잡한 정도만으로 설명되지 않는 short
"""
import random
import cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from analyze_types import LOG, PCB, NAMES, GT, runs, splits, new, iou

FIG = LOG.resolve().parent / "figures"; FIG.mkdir(exist_ok=True); GREEN, RED, TEXT, MUTED = "#008a17", "#d92b2b", "#191919", "#666666"
PATH = {}
for f in ("trainval.txt", "test.txt"):
    for l in open(PCB / f):
        if l.strip():
            i, b = l.split(); k = i.split("/")[-1][:-4]; PATH[k] = str(PCB / i[:-4])
            GT[k] = [(r[4] - 1, *r[:4]) for r in (list(map(int, q.replace(",", " ").split())) for q in open(PCB / b) if q.strip())]
img = lambda i, normal=False: cv2.imread(PATH[i] + ("_temp.jpg" if normal else "_test.jpg"), 0)
thr = {(r.frac, r.seed): r.threshold for r in runs.itertuples()}; PRED = {}
def pred(f, s, i, kind="test", every=False):                    # 기준선을 넘은 예측. every 면 기준선 아래도
    if (f, s) not in PRED: PRED[f, s] = pd.read_csv(LOG / f"preds_f{f}_s{s}.csv.gz", dtype={"image": str}).groupby(["set", "image"])
    g = PRED[f, s]
    return [q for q in g.get_group((kind, i))[["cls", "conf", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None) if every or q[1] >= thr[f, s]] if (kind, i) in g.groups else []
real = lambda i: [(NAMES[t[0]], *t[1:]) for t in GT[i]]
said = lambda p: [(f"{NAMES[q[0]]} {q[1]:.2f}", *q[2:]) for q in p]
false = lambda p, i: [q for q in p if all(iou(t[1:], q[2:]) < .33 for t in GT[i])]

def crop(m, b, h):
    cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2); return cv2.copyMakeBorder(m, h, h, h, h, cv2.BORDER_CONSTANT, value=150)[cy:cy + 2 * h, cx:cx + 2 * h], cx - h, cy - h
def show(ax, m, b, title="", green=(), red=(), h=48, color=TEXT, size=10):
    """m 에서 b 를 가운데 두고 잘라 보여 준다. 초록 = 진짜 불량, 빨강 점선 = 모델이 짚은 곳"""
    c, ox, oy = crop(m, b, h); ax.imshow(c, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_xlim(-.5, 2 * h - .5); ax.set_ylim(2 * h - .5, -.5); ax.set_xticks([]); ax.set_yticks([])
    for q in ax.spines.values(): q.set_color("#b8b8b8")
    for boxes, col, ls, up in ((green, GREEN, "-", True), (red, RED, (0, (4, 2)), False)):
        for (n, *q) in boxes:
            x1, y1, x2, y2 = q[0] - ox, q[1] - oy, q[2] - ox, q[3] - oy
            if not (0 < (x1 + x2) / 2 < 2 * h and 0 < (y1 + y2) / 2 < 2 * h): continue
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, ls=ls, lw=2.2))
            if n: ax.text(max(x1, 1), y1 - 2 if up else y2 + 2, n, color="white", fontsize=8.5, va="bottom" if up else "top", bbox=dict(fc=col, ec="none", pad=1.5), clip_on=True)
    ax.set_title(title, fontsize=size, loc="left", color=color)
def save(fig, name): fig.savefig(FIG / name, dpi=120); plt.close(fig); print("저장: figures/" + name)

# ---------- 0. 불량 종류별 예시: 학습 사진에서 서로 다른 묶음 셋씩, 정해 둔 난수로 고른다 ----------
random.seed(3); train = sorted(splits[splits.part == "train"].image); grp = dict(zip(splits.image, splits.group)); h = 40
fig, axes = plt.subplots(6, 6, figsize=(11.5, 12.4))
for k in range(6):
    c = [(i, t[1:]) for i in train for t in GT[i] if t[0] == k and max(t[3] - t[1], t[4] - t[2]) <= 2 * h - 14 and h < (t[1] + t[3]) / 2 < 640 - h and h < (t[2] + t[4]) / 2 < 640 - h]; random.shuffle(c); used = set(); pick = []
    for i, b in c:
        if grp[i] not in used and len(pick) < 3: used.add(grp[i]); pick.append((i, b))
    for n, (i, b) in enumerate(pick):
        show(axes[k, 2 * n], img(i, True), b, "Normal" if k == 0 else "", h=h, size=12); show(axes[k, 2 * n + 1], img(i), b, "With defect" if k == 0 else "", [("", *b)], h=h, size=12)
    axes[k, 0].set_ylabel(NAMES[k], fontsize=15, color=TEXT)
fig.suptitle("Six defect types. Each pair: the same place on the normal photo and on the photo with a defect. Images: DeepPCB (Tang et al.)", x=.01, ha="left", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, .985)); save(fig, "0_defect_types.png")

# ---------- 5. 배경 FP를 두 종류의 사진에서 따로 센다 ----------
def pick():                                                    # 진짜 불량은 모두 찾고, 두 사진에서 배경 FP가 하나씩만 나온 사진 중 불량이 가장 적은 것
    o = []
    for s in (42, 43, 44):
        for i in new:
            a, n = pred(100, s, i), pred(100, s, i, "test_temp"); f = [q for q in a if all(iou(t[1:], q[2:]) < .05 for t in GT[i])]
            if len(f) == 1 and len(n) == 1 and all(any(q[0] == t[0] and iou(t[1:], q[2:]) > .33 for q in a) for t in GT[i]): o.append((f[0][0] in (1, 5), n[0][0] in (1, 5), len(GT[i]), i, s, f, n))
    _, _, _, i, s, f, n = min(o); return s, i, f, n
s, i, f, n = pick(); print("그림 5:", i, "시드", s, said(f), said(n))
fig, axes = plt.subplots(1, 2, figsize=(12, 6.9))
for ax, m, title, g, r in ((axes[0], img(i), "1. Photo with defects", GT[i], f), (axes[1], img(i, True), "2. Normal photo of the same place (no defects)", [], n)):
    ax.imshow(m, cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=14, loc="left", color=TEXT)
    for boxes, col, lab in ((g, GREEN, lambda q: "real " + NAMES[q[0]]), (r, RED, lambda q: f'background FP: "{NAMES[q[0]]}"')):
        for q in boxes:
            x1, y1, x2, y2 = q[-4:]; ax.add_patch(plt.Rectangle((x1 - 6, y1 - 6), x2 - x1 + 12, y2 - y1 + 12, fill=False, ec=col, lw=2.6))
            ax.text(min(max(x1 - 6, 4), 470), y1 - 12 if y1 > 40 else y2 + 26, lab(q), color="white", fontsize=9.5, bbox=dict(fc=col, ec="none", pad=2))
fig.text(.008, .012, f"One run with 900 training images (seed {s}). The bottom row of the confusion table counts only photo 1. Images: DeepPCB (Tang et al.)", fontsize=10, color=MUTED); fig.tight_layout(rect=(0, .035, 1, 1)); save(fig, "5_two_photos.png")

# ---------- 6. 같은 자리인데 한쪽 사진에서만 나온 배경 FP ----------
def one_side(i, s, c, x, y):
    b = (x - 14, y - 14, x + 14, y + 14); o = []
    for kind in ("test", "test_temp"):
        near = [q for q in pred(100, s, i, kind, True) if q[0] == c and abs((q[2] + q[4]) / 2 - x) < 12 and abs((q[3] + q[5]) / 2 - y) < 12]; o.append(max(near, key=lambda q: q[1]) if near else None)
    return b, o
fig, axes = plt.subplots(2, 4, figsize=(14, 8.9))
for ax, (i, s, c, x, y) in zip(axes.reshape(-1, 2), [("12000068", 44, 5, 607, 264), ("90100022", 43, 1, 535, 160), ("12300228", 43, 1, 280, 147), ("12300234", 44, 1, 321, 490)]):
    b, o = one_side(i, s, c, x, y); print("그림 6:", i, s, NAMES[c], [round(q[1], 2) if q else None for q in o])
    for a, q, normal in zip(ax, o, (False, True)):
        v = q[1] if q else 0; on = v >= thr[100, s]
        show(a, img(i, normal), b, f"{'Normal photo' if normal else 'Photo with defects'}\n" + (f"{NAMES[c]}, confidence {v:.2f} (threshold {thr[100, s]:.2f})\nCalled a defect, but WRONG: background FP" if on else f"{NAMES[c]}, confidence {v:.2f} (threshold {thr[100, s]:.2f})\nNot called: correct"), () if normal else [("real " + t[0], *t[1:]) for t in real(i)], [("", *q[2:])] if on else (), h=64, color=RED if on else TEXT)
        if not on: a.add_patch(plt.Circle((64, 64), 22, fill=False, ec="#888888", lw=1.8, ls="--"))
fig.text(.008, .985, "Confidence = how sure the model is, not whether it is right. All four places are part of the normal design. Images: DeepPCB (Tang et al.)", fontsize=10.5, color=MUTED, va="top")
fig.tight_layout(rect=(0, 0, 1, .955), h_pad=3)
fig.subplots_adjust(top=.88, hspace=.24); save(fig, "6_not_same_place.png")

# ---------- 7. 진짜 불량과 배경 FP를 정상 사진과 견주기 ----------
def first(i, c): return next(t[1:] for t in GT[i] if t[0] == c and 50 < (t[1] + t[3]) / 2 < 590 and 50 < (t[2] + t[4]) / 2 < 590)
def alarm(i, s, c, x, y): return max([q for q in pred(100, s, i) if q[0] == c and abs((q[2] + q[4]) / 2 - x) < 12 and abs((q[3] + q[5]) / 2 - y) < 12], key=lambda q: q[1])[2:]
fig, axes = plt.subplots(2, 4, figsize=(12, 6.7))
for n, (t, i, b, ok) in enumerate([("Real pin-hole", "20085151", first("20085151", 5), True), ('Background FP: "pin-hole"', "12000068", alarm("12000068", 44, 5, 607, 264), False), ("Real short", "44000105", first("44000105", 1), True), ('Background FP: "short"', "90100022", alarm("90100022", 43, 1, 535, 160), False)]):
    show(axes[0, n], img(i, True), b, t, color=GREEN if ok else RED, size=13); show(axes[1, n], img(i), b, "", [("", *b)] if ok else (), () if ok else [("", *b)])
axes[0, 0].set_ylabel("Normal photo", fontsize=12); axes[1, 0].set_ylabel("Inspected photo", fontsize=12)
fig.text(.008, .012, "A real defect is not on the normal photo. A background FP is: the hole and the short line were there from the start. Images: DeepPCB (Tang et al.)", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, .035, 1, 1)); save(fig, "7_real_vs_false.png")

# ---------- 8. 틀린 자리 예시 ----------
def twin(c, m, b, hits):                                       # 이 배경 FP 자리와 가장 비슷하게 생긴, 맞게 찾은 같은 종류의 진짜 불량
    a = crop(m, b, 48)[0][14:-14, 14:-14].astype(np.float32)
    return max((cv2.matchTemplate(crop(img(i), GT[i][g][1:], 48)[0].astype(np.float32), a, cv2.TM_CCOEFF_NORMED).max(), i, g) for i, g in hits if GT[i][g][0] == c)
def called(a, b):                                              # 90장 모델이 a 를 b 라고만 부른 자리 하나
    for i in reversed(new):
        for g, t in enumerate(GT[i]):
            for s in (42, 43, 44):
                near = [q[0] for q in pred(10, s, i) if iou(t[1:], q[2:]) >= .33] if t[0] == a else []
                if near == [b]: return 10, s, i, g
fig, axes = plt.subplots(3, 6, figsize=(15, 9.8)); K = (100, 42)
for n, (i, g) in enumerate([("90100059", 3), ("90100066", 4), ("90100075", 1)]):                       # 가. 시드 3개가 모두 놓친 short
    b = GT[i][g][1:]; show(axes[0, 2 * n], img(i), b, "Inspected photo", real(i), said(pred(*K, i))); show(axes[0, 2 * n + 1], img(i, True), b, "Normal photo, same place")
hits = [(i, g) for i in new for g, t in enumerate(GT[i]) if any(q[0] == t[0] and iou(t[1:], q[2:]) >= .5 for q in pred(*K, i))]
for n, (i, c) in enumerate([("12300235", 1), ("12000593", 5), ("90100042", 4)]):                        # 나. 정상 사진에서 나온 배경 FP
    al = pred(*K, i, "test_temp"); q = max([q for q in al if q[0] == c], key=lambda q: q[1]); _, j, g = twin(c, img(i, True), q[2:], hits)
    show(axes[1, 2 * n], img(i, True), q[2:], "Normal photo: background FP", (), said(al)); show(axes[1, 2 * n + 1], img(j), GT[j][g][1:], f"A real {NAMES[c]}, found", real(j), said(pred(*K, j)))
for n, (f, s, i, g) in enumerate([called(0, 2), called(2, 0), (100, 42, "44000052", 6)]):               # 다. 종류 틀림 둘, 학습에 나온 묶음 44000 의 놓친 spur
    t = GT[i][g]; show(axes[2, 2 * n], img(i), t[1:], f"Inspected ({f * 9} images, seed {s})", real(i), said(pred(f, s, i))); show(axes[2, 2 * n + 1], img(i, True), t[1:], "Normal photo, same place")
fig.tight_layout(rect=(0, 0, 1, .94), h_pad=4.2, w_pad=.6)
for k, t in enumerate(("A. Real shorts missed by all 3 seeds (900 training images)", "B. Background FP on normal photos, next to the most similar real defect the model found", "C. Open and mousebite mixed up (left two, 90 training images), and a missed spur from group44000 (right)")):
    fig.text(.008, axes[k, 0].get_position().y1 + .028, t, fontsize=12, color=TEXT, weight="bold")
fig.text(.008, .985, "Green = real defect. Red dashed = what the model said, with its confidence. Images: DeepPCB (Tang et al.)", fontsize=10, color=MUTED, va="top"); save(fig, "8_examples.png")

# ---------- 9. 처음 보는 기판 네 묶음: 이름순으로 1/4, 2/4, 3/4 자리에 있는 정상 사진 (골라 담지 않으려고 자리를 정해 둔다) ----------
gs = ["group12000", "group12100", "group12300", "group90100"]; fig, axes = plt.subplots(3, 4, figsize=(12, 9.8))
for n, g in enumerate(gs):
    c = sorted(i for i in new if grp[i] == g)
    for k in (0, 1, 2):
        ax = axes[k, n]; ax.imshow(img(c[len(c) * (k + 1) // 4], True), cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
    axes[0, n].set_title(f"{g[5:]} ({len(c)} photos)", fontsize=13, loc="left", color=RED if g == "group90100" else TEXT)
fig.text(.008, .012, "Normal photos of the four unseen board groups. Images: DeepPCB (Tang et al.)", fontsize=10, color=MUTED); fig.tight_layout(rect=(0, .035, 1, 1)); save(fig, "9_board_groups.png")

# ---------- 10. 둘레가 복잡한 정도만으로 설명되지 않는 short: 조건에 맞는 것을 이름순으로 늘어놓고 1/6, 3/6, 5/6 자리를 쓴다 ----------
def pieces(i, b, m=30):                                        # analyze_errors.py 와 같은 방법
    c = (img(i, True) < 128)[max(0, b[1] - m):b[3] + m, max(0, b[0] - m):b[2] + m].astype(np.uint8); return int((cv2.connectedComponentsWithStats(c, connectivity=8)[2][1:, 4] >= 20).sum())
A, B = [], []
for i in sorted(new):
    for t in GT[i]:
        if t[0] == 1:
            near = [[q for q in pred(100, s, i) if iou(t[1:], q[2:]) >= .33] for s in (42, 43, 44)]; p = pieces(i, t[1:])
            if grp[i] != "group90100" and p >= 6 and all(any(q[0] == 1 for q in n) for n in near): A.append((i, t[1:], p))
            if grp[i] == "group90100" and p <= 3 and not any(near): B.append((i, t[1:], p))
print("그림 10: 복잡해도 모두 찾음", len(A), "| 90100, 덜 복잡한데 모두 놓침", len(B)); fig, axes = plt.subplots(2, 6, figsize=(15, 6.8))
for r, (Z, col, word) in enumerate(((A, GREEN, "Found by all 3"), (B, RED, "Missed by all 3"))):
    for n in range(3):
        i, b, p = Z[int((n + .5) * len(Z) / 3)]; show(axes[r, 2 * n], img(i), b, f"{word} ({p} pieces nearby)", [("short", *b)], color=col); show(axes[r, 2 * n + 1], img(i, True), b, "Normal photo, same place")
fig.tight_layout(rect=(0, 0, 1, .9), h_pad=4)
for r, t in enumerate(("A. Other groups: crowded, but the short was found", "B. Group 90100: not crowded, but the short was missed")): fig.text(.008, axes[r, 0].get_position().y1 + .042, t, fontsize=12, color=TEXT, weight="bold")
fig.text(.008, .985, "900 training images. Pieces = separate black shapes within 30 pixels of the box, counted on the normal photo. Images: DeepPCB (Tang et al.)", fontsize=10, color=MUTED, va="top"); save(fig, "10_crowding.png")
