"""네 실행이 모두 '불량'이라고 했지만 정답에는 없는 55곳을 logs 에서 다시 찾아, 원본 사진에 번호를 붙여 그린다.
    python make_label_check.py <logs 폴더> <DsPCBSD+.zip> <저장할 폴더>      필요한 것: Pillow"""
import csv, gzip, io, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
LOG, ZIP, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["short", "spur", "spurious_copper", "open", "mousebite", "hole_breakout", "scratch", "conductor_foreign", "base_foreign"]
RUNS = ["rfdetr_s42", "yolov8s_s42", "yolov8s_s43", "rfdetr_s43"]; K = ("x1", "y1", "x2", "y2")
def iou(a, b):
    s = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return s / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - s)
GT = defaultdict(list)
for r in csv.DictReader(open(LOG / "boxes_rfdetr_s42.csv", encoding="utf-8")): GT[r["image"]].append((r["cls"], [float(r[k]) for k in K]))
def false_alarms(run):
    thr = float(next(csv.DictReader(open(LOG / f"row_{run}.csv", encoding="utf-8")))["threshold"]); P = defaultdict(list)
    for r in csv.DictReader(gzip.open(LOG / f"preds_{run}.csv.gz", "rt", encoding="utf-8")):
        if r["part"] == "val" and float(r["conf"]) >= thr: P[r["image"]].append((NAMES[int(r["cls"])], float(r["conf"]), [float(r[k]) for k in K]))
    return {i: [p for p in v if max(iou(p[2], g[1]) for g in GT[i]) < .1] for i, v in P.items()}
F = [false_alarms(r) for r in RUNS]; FP = []
for i, v in F[0].items():
    for c, conf, b in v:
        cs = [conf]
        for f in F[1:]:
            q = [(iou(b, p[2]), p[1]) for p in f.get(i, []) if p[0] == c]
            if q and max(q)[0] >= .5: cs.append(max(q)[1])
        if len(cs) == 4: FP.append((i, c, sum(cs) / 4, b))
n = Counter(f[1] for f in FP); FP.sort(key=lambda f: (-n[f[1]], f[1], -f[2]))
with open(OUT / "fp_list.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["no", "image", "cls", "mean_conf", *K]); w.writerows([k, i, c, round(m, 3), *b] for k, (i, c, m, b) in enumerate(FP, 1))
z = zipfile.ZipFile(ZIP); names = {Path(x).stem: x for x in z.namelist() if "Data_YOLO/" in x and "/images/val/" in x}
lost = sorted({f[0] for f in FP} - set(names))
if lost: raise SystemExit(f"사진을 못 찾음 {len(lost)}장: {lost[:10]}")
S, PAD, COLS, HEAD, PER = 330, 14, 5, 26, 20; font, small = ImageFont.load_default(16), ImageFont.load_default(13)
def cell(no, i, c, m, b):
    im = Image.open(io.BytesIO(z.read(names[i]))).convert("RGB"); k = S / max(im.size); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS); d = ImageDraw.Draw(im)
    for lc, lb in GT[i]:                                   # 회색: 이미 있는 정답
        g = [v * k for v in lb]; d.rectangle(g, outline="white", width=3); d.rectangle(g, outline="#7a7a74", width=2); d.text((g[0] + 3, g[1] + 2), lc, fill="white", font=small, stroke_width=2, stroke_fill="#4a4a46")
    r = [b[0] * k - 3, b[1] * k - 3, b[2] * k + 3, b[3] * k + 3]; d.rectangle(r, outline="white", width=5); d.rectangle(r, outline="#e34948", width=3)   # 빨강: 네 실행이 모두 짚은 곳
    o = Image.new("RGB", (S, S + HEAD), "white"); o.paste(im, (0, HEAD)); ImageDraw.Draw(o).text((2, 3), f"#{no}  {c}  ({m:.2f})", fill="#0b0b0b", font=font); return o
for p in range(0, len(FP), PER):
    part = list(enumerate(FP, 1))[p:p + PER]; rows = -(-len(part) // COLS); sh = Image.new("RGB", (PAD + COLS * (S + PAD), PAD + rows * (S + HEAD + PAD)), "white")
    for j, (no, f) in enumerate(part): sh.paste(cell(no, *f), (PAD + j % COLS * (S + PAD), PAD + j // COLS * (S + HEAD + PAD)))
    sh.save(OUT / f"sheet_{p // PER + 1}.jpg", quality=90)
print("모두", len(FP), "곳, 사진", len({f[0] for f in FP}), "장,", dict(n))
