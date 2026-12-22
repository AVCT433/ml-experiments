"""logs/summary.csv 로 표의 숫자를 찍고 그림을 그린다.  python plot_results.py logs
그래프 글자는 영어다 (Colab, Kaggle 기본 글꼴에 한글이 없어서)."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LOG = Path(sys.argv[1] if len(sys.argv) > 1 else "logs"); FIG = LOG.resolve().parent / "figures"; FIG.mkdir(exist_ok=True)
d = pd.read_csv(LOG / "summary.csv")
FRACS, EXPECT = [100, 30, 10], {30: 95, 10: 90}   # EXPECT: 돌리기 전에 적은 recall 예상 (README 5번). 100%의 98은 공개 결과에서 가져온 값이라 뺐다
TEXT, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"

# 표: 처음 보는 기판. 판정은 README 4번 (평균 1.0%p 이상, 시드 3개 모두 하락)
for m in ("recall_new", "precision_new", "map50_new"):
    p = d.pivot(index="seed", columns="frac", values=m) * 100
    for f in FRACS:
        v = p[f]; diff = v - p[100]
        print(f"{m:>13} {f:>3}% | {v.round(2).tolist()} | {v.mean():.2f} ± {v.std():.2f} | 범위 {v.max()-v.min():.2f}"
              + ("" if f == 100 else f" | 차이 {diff.round(2).tolist()} 평균 {diff.mean():+.2f} → {'나빠졌다' if diff.mean() <= -1 and (diff < 0).all() else '구분이 안 된다'}"))

plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, m, title in zip(axes, ("recall_new", "precision_new"), ("Recall (defects found)", "Precision (alarms that are real)")):
    for x, f in enumerate(FRACS):
        v = d[d.frac == f].sort_values("seed")[m] * 100
        for dx, y in zip((-.09, 0, .09), v):                    # 시드 42, 43, 44 순서로 왼쪽부터. 겹치지 않게 조금 벌린다
            ax.plot(x + dx, y, "o", ms=8, color=BLUE, mec="white", mew=1.2, zorder=3, label="One seed" if x == 0 and dx == 0 else None)
        ax.plot([x - .2, x + .2], [v.mean()] * 2, color=TEXT, lw=2, zorder=2, label="Mean of 3 seeds" if x == 0 else None)
        ax.text(x + .24, v.mean(), f"{v.mean():.1f}", va="center", color=TEXT)
        if m == "recall_new" and f in EXPECT:
            ax.plot(x - .3, EXPECT[f], "D", ms=7, mfc="white", mec=MUTED, mew=1.5, zorder=3, label="My guess before the run" if f == 30 else None)
    ax.set_title(title, loc="left", fontsize=12); ax.set_xticks(range(3), ["900 images", "270 images", "90 images"]); ax.set_xlim(-.5, 2.6)
    ax.set_ylim(88, 99); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#b8b8b8")
axes[0].set_ylabel("%"); fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=3, fontsize=10)
fig.suptitle("332 test images from unseen board groups. The axis starts at 88%", x=.01, ha="left", fontsize=10, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / "1_recall_precision.png", dpi=150); print("저장: figures/1_recall_precision.png")
