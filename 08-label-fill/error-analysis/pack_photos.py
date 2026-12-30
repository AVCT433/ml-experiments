"""오답 분석에 쓸 시험 사진을 골라 묶고, 사진마다 복잡한 정도를 잰다. 학습도 예측도 하지 않고, 원본은 읽기만 한다.
  python pack_photos.py <DsPCBSD+ 폴더 또는 zip> <photo_list.txt> <나올 폴더>
나오는 것: photos_1.zip, photos_2.zip ... (고른 원본 사진, 하나에 5MB까지), photo_stats.csv (시험 사진 2,051장의 숫자), labels.csv (정답 상자 전체)"""
import sys, io, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
src, lst, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
if src.is_file(): z = zipfile.ZipFile(src); files = {n: (lambda n=n: z.read(n)) for n in z.namelist() if not n.endswith("/")}
else: files = {p.relative_to(src).as_posix(): p.read_bytes for p in src.rglob("*") if p.is_file()}
low = {n: n.lower() for n in files}; pic = {n: f for n, f in files.items() if low[n].endswith((".jpg", ".jpeg", ".png", ".bmp"))}
part = lambda n: "val" if "/val" in "/" + low[n] else "train" if "/train" in "/" + low[n] else ""
val = {Path(n).stem: f for n, f in pic.items() if part(n) == "val"}; print("시험 사진", len(val), "| 전체 사진", len(pic)); assert len(val) == 2051, "시험 사진이 2,051장이 아니에요. 폴더를 확인해 주세요"
want = lst.read_text(encoding="utf-8").split(); miss = [w for w in want if w not in val]; assert not miss, f"없는 사진 {len(miss)}장: {miss[:5]}"
k, size, pack = 1, 0, None
for w in want:
    b = val[w]()
    if pack is None or size + len(b) > 5_000_000:
        if pack: pack.close(); k += 1
        pack, size = zipfile.ZipFile(out / f"photos_{k}.zip", "w", zipfile.ZIP_STORED), 0
    pack.writestr(f"{w}.jpg", b); size += len(b)
pack.close(); rows = []
for n, f in val.items():
    im = Image.open(io.BytesIO(f())).convert("RGB"); a = np.asarray(im, float); r, y = a[..., 0], a.mean(2); gy, gx = np.gradient(y); m = np.hypot(gx, gy)
    h = np.histogram(r, 256, (0, 256))[0].astype(float); c, s = np.cumsum(h), np.cumsum(h * np.arange(256)); w1 = c[-1] - c; v = np.where((c > 0) & (w1 > 0), c * w1 * (s / np.maximum(c, 1) - (s[-1] - s) / np.maximum(w1, 1)) ** 2, 0); t = v.argmax(); cu = r > t   # Otsu: 구리와 바탕을 빨강의 밝기로 나눈다
    lap = y[1:-1, 1:-1] * 4 - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]
    rows.append(dict(image=n, W=im.width, H=im.height, copper=cu.mean(), gap=r[cu].mean() - r[~cu].mean() if cu.any() and (~cu).any() else 0, border=((cu[1:, :] != cu[:-1, :]).mean() + (cu[:, 1:] != cu[:, :-1]).mean()) / 2, edge=(m > 20).mean(), rough=m.mean(), sharp=lap.var(), bright=y.mean(), red=r.mean(), green=a[..., 1].mean(), blue=a[..., 2].mean()))
pd.DataFrame(rows).round(4).to_csv(out / "photo_stats.csv", index=False); L = []
for n, f in files.items():
    if low[n].endswith(".txt") and "label" in low[n] and part(n):
        for ln in f().decode("utf-8", "ignore").splitlines():
            q = ln.split()
            if len(q) == 5: L.append((part(n), Path(n).stem, *q))
pd.DataFrame(L, columns=["part", "image", "cls", "cx", "cy", "w", "h"]).to_csv(out / "labels.csv", index=False)
print("고른 사진", len(want), "장, 묶음", k, "개 | 정답", len(L), "개 (20,276개여야 함) |", {p.name: f"{p.stat().st_size/2**20:.1f}MB" for p in sorted(out.iterdir())})
