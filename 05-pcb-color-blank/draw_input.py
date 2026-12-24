"""그림 0: 두 설정의 입력. python draw_input.py DeepPCB폴더"""
import sys, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
base = Path(sys.argv[1]) / "PCBData/group20085/20085/20085220"          # 구리가 없어진 불량과 더 생긴 불량이 함께 보이는 학습 사진
insp, temp = (cv2.imread(f"{base}_{k}.jpg", 0) for k in ("test", "temp"))
def hsv(im, s, v):                                                       # YOLO의 색 변형과 같은 계산 (채도 s배, 밝기 v배)
    h = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(float); h[..., 1] = np.clip(h[..., 1] * s, 0, 255); h[..., 2] = np.clip(h[..., 2] * v, 0, 255)
    return cv2.cvtColor(h.astype("uint8"), cv2.COLOR_HSV2RGB)
color, blank = np.dstack([insp, temp, insp]), np.dstack([insp, temp, np.zeros_like(insp)])
fig, axes = plt.subplots(1, 6, figsize=(15, 3.1)); y, x = 30, 390
for ax, (title, im) in zip(axes, [("Inspected photo", insp), ("Normal photo", temp), ("Color-on input\n(inspected / normal / inspected)", color), ("Color-on, saturation x0.3", hsv(color, .3, 1)),
                                  ("Color-on, brightness x0.6", hsv(color, 1, .6)), ("Blank-channel input\n(inspected / normal / 0)", blank)]):
    ax.imshow(im[y:y+220, x:x+220], cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_title(title, fontsize=9.5); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); Path("figures").mkdir(exist_ok=True); fig.savefig("figures/0_input.png", dpi=130)
