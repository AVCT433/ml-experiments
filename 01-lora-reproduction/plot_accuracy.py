"""에폭별 검증 정확도 그래프 (accuracy.png)를 만든다. 숫자는 Colab 출력을 그대로 옮긴 것."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

lora20 = [92.55, 93.35, 94.27, 93.58, 94.27, 94.04, 93.46, 93.69, 93.46, 94.61,
          94.04, 94.38, 94.15, 93.81, 94.50, 94.27, 94.15, 94.50, 94.61, 94.50]
lora2 = [92.78, 93.46]
full2 = [95.07, 94.61]
PAPER_LORA, PAPER_FT = 95.1, 94.8

BLUE, ORANGE, AQUA, GRAY, TEXT, MUTED = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"

fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
ep20 = range(1, 21)
ax.plot(ep20, lora20, color=BLUE, lw=2, marker="o", ms=5,
        markeredgecolor="white", markeredgewidth=1.2, label="LoRA r=8, 20-epoch run", zorder=3)
ax.plot([1, 2], full2, color=ORANGE, lw=2, marker="s", ms=8,
        markeredgecolor="white", markeredgewidth=1.5, label="Full fine-tuning, 2-epoch run", zorder=4)
ax.plot([1, 2], lora2, color=AQUA, lw=2, marker="D", ms=7,
        markeredgecolor="white", markeredgewidth=1.5, label="LoRA r=8, 2-epoch run", zorder=4)

for y, name in [(PAPER_LORA, "Paper LoRA 95.1% (60 ep, best epoch, median of 5 seeds)"),
                (PAPER_FT, "Paper full FT 94.8%")]:
    ax.axhline(y, color=GRAY, lw=1.2, ls="--", zorder=1)
    ax.text(20.4, y, name, va="center", ha="right", fontsize=8.5, color=MUTED,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

ax.annotate("final 94.50%", (20, 94.50), xytext=(17.6, 93.15), fontsize=9, color=TEXT,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))

ax.set_xlim(0.5, 20.6)
ax.set_ylim(92.2, 95.5)
ax.set_xticks(list(ep20))
ax.set_xlabel("Epoch", color=TEXT)
ax.set_ylabel("Validation accuracy (%)", color=TEXT)
ax.set_title("RoBERTa-base on SST-2: validation accuracy per epoch (seed 42, 872 sentences)",
             fontsize=11, color=TEXT, loc="left")
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#bdbdbd")
ax.tick_params(colors=MUTED, labelsize=9)
ax.legend(loc="lower right", frameon=False, fontsize=9)
fig.text(0.01, 0.01, "Note: each run decays its learning rate over its own length, so epoch 1-2 of the 20-epoch run differ from the 2-epoch run. 1 sentence = 0.11%p.",
         fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("accuracy.png")
print("saved accuracy.png")
