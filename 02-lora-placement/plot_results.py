# lora_placement_colab.py 나 lora_placement_kaggle.py 가 남긴 기록(CSV)으로 그래프를 그린다.
# Colab이든 Kaggle이든 학습 칸 다음 새 칸에 붙여 실행한다. 어디서 도는지 보고 기록 폴더를 고른다.
# Kaggle: /kaggle/working/logs 를 읽어 /kaggle/working/figures 에 저장 (Output 탭에 같이 남는다).
# GPU가 없어도 되니, Kaggle 기록을 드라이브에 옮긴 뒤 Colab CPU 런타임에서 그려도 된다.
# 학습 셀이 끝난 뒤 실행한다. 일부 설정만 끝났어도 그때까지 쌓인 만큼 그린다
# (같은 노트북에서는 학습 셀이 도는 동안 다른 셀이 실행되지 않는다).
# 결과: FIG_DIR 에 PNG 5장 + 에폭별 정확도 표(epoch_table.csv). Colab 화면에도 바로 보인다.
# 그래프 글자는 영어다 (Colab 기본 글꼴에 한글이 없어서).
import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── 여기만 바꿔요 ──────────────────────────────────────────
LOG_DIR = "/content/drive/MyDrive/ml-experiments/02-lora-placement/logs"
if os.path.isdir("/kaggle/working"):
    LOG_DIR = "/kaggle/working/logs"   # Kaggle: lora_placement_kaggle.py 가 쓰는 곳
if not os.path.isdir(LOG_DIR):
    try:   # 드라이브가 안 붙어 있으면 붙인다
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception:
        pass
if not os.path.isdir(LOG_DIR):
    LOG_DIR = "logs"            # SAVE_TO_DRIVE = False 로 돌렸을 때
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(LOG_DIR)), "figures")
SMOOTH = 10                     # 학습 손실을 기록 몇 개씩 평균 내서 부드럽게 (10개 = 500스텝)
# ──────────────────────────────────────────────────────────

# 설정마다 색을 고정한다 (몇 개만 그려도 색이 바뀌지 않게)
STYLE = {
    ("qv", 8):   ("qv r=8 (baseline)", "#257de0"),
    ("attn", 8): ("attn r=8",          "#f47230"),
    ("all", 8):  ("all r=8",           "#00b894"),
    ("attn", 4): ("attn r=4",          "#f2a600"),
    ("all", 2):  ("all r=2",           "#ee7fac"),
    ("full", 0): ("full fine-tuning",  "#008a17"),
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
os.makedirs(FIG_DIR, exist_ok=True)

files = sorted(glob.glob(os.path.join(LOG_DIR, "steps_*.csv")))
assert files, f"{LOG_DIR} 에 steps_*.csv 가 없어요. 학습 코드를 먼저 돌려요."
steps = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
summary_path = os.path.join(LOG_DIR, "summary.csv")
summary = pd.read_csv(summary_path) if os.path.exists(summary_path) else pd.DataFrame()
configs = [k for k in STYLE if ((steps.config == k[0]) & (steps.r == k[1])).any()]
print("기록 폴더:", LOG_DIR, "| 그래프 폴더:", FIG_DIR)
print("찾은 설정:", ", ".join(f"{c} r={r}" for c, r in configs))

def sel(df, key):
    return df[(df.config == key[0]) & (df.r == key[1])]

def tidy(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=TEXT); ax.set_ylabel(ylabel, color=TEXT)
    ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=8.5)

def band(ax, df, col, key, x="epoch", marker=None):
    """시드 평균을 선으로, 시드 최솟값~최댓값을 옅은 띠로."""
    label, color = STYLE[key]
    g = df.dropna(subset=[col]).groupby(x)[col]
    m, lo, hi, n = g.mean(), g.min(), g.max(), g.count()
    seeds = sel(df, key).seed.nunique()
    ax.fill_between(m.index, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(m.index, m, color=color, lw=2, marker=marker, ms=4,
            label=f"{label} ({seeds} seed{'s' if seeds > 1 else ''})")
    return m

def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.show(); plt.close(fig)
    print("저장:", path)

evals = steps.dropna(subset=["val_acc"]).copy()
evals["val_acc"] *= 100

# 1) 검증 정확도 추세 (질문 1·2·3): 왼쪽은 첫 에폭 확대 (0스텝 포함), 오른쪽은 전체
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
for key in configs:
    e = sel(evals, key)
    band(a1, e[e.epoch <= 1.0], "val_acc", key, marker="o")
    band(a2, e[e.epoch_end == 1], "val_acc", key, marker="o")
a1.axhline(50, color=MUTED, lw=1, ls="--")
a1.text(1.0, 49, "random guess 50%", color=MUTED, fontsize=8, ha="right", va="top")
tidy(a1, "Epoch (0 = before training)", "Validation accuracy (%)", "First epoch, evaluated every 200 steps")
tidy(a2, "Epoch", "Validation accuracy (%)", "Whole run, end of each epoch (shaded = min-max over seeds)")
lo = evals[evals.epoch_end == 1].val_acc
if len(lo): a2.set_ylim(lo.min() - 0.5, lo.max() + 0.5)   # 0에폭(50%)은 왼쪽 그래프에서 본다
a2.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.suptitle("RoBERTa-base on SST-2: validation accuracy during training (872 sentences, 1 sentence = 0.11%p)",
             x=0.01, ha="left", fontsize=11, color=TEXT)
save(fig, "1_val_accuracy.png")

# 2) 손실 (질문 3·4): 학습 손실이 계속 내려가는데 검증 손실이 오르면 과적합 신호
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
tr = steps.dropna(subset=["train_loss"]).sort_values(["config", "r", "seed", "step"]).copy()
tr["smooth"] = tr.groupby(["config", "r", "seed"]).train_loss.transform(
    lambda s: s.rolling(SMOOTH, min_periods=1).mean())
for key in configs:
    band(a1, sel(tr, key), "smooth", key)
    band(a2, sel(evals, key), "val_loss", key)
tidy(a1, "Epoch", "Train loss", f"Train loss (moving average of {SMOOTH} log points)")
tidy(a2, "Epoch", "Validation loss", "Validation loss (rising while train loss falls = overfitting)")
a2.legend(frameon=False, fontsize=8.5)
save(fig, "2_loss.png")

# 에폭 끝 정확도 표 (0에폭 = 학습 전). 보고서 표에 옮기기 좋게 CSV로도 남긴다
ends = evals[(evals.epoch_end == 1) | (evals.step == 0)].copy()
ends["ep"] = ends.epoch.round().astype(int)
table = (ends.groupby(["config", "r", "ep"]).val_acc
         .agg(seeds="count", mean="mean", min="min", max="max").round(2).reset_index())
table.to_csv(os.path.join(FIG_DIR, "epoch_table.csv"), index=False)

# 3) 에폭마다 오른 폭 (질문 2·3): 설정마다 한 칸, 막대 = 시드 평균, 점 = 시드별
per_seed = ends.sort_values("ep").copy()
per_seed["gain"] = per_seed.groupby(["config", "r", "seed"]).val_acc.diff()
per_seed = per_seed.dropna(subset=["gain"])
later = per_seed[per_seed.ep >= 2].gain
YMAX = max(1.0, later.max() * 1.15) if len(later) else 3.0   # 2에폭부터의 폭에 맞춘 세로축
YMIN = min(-0.5, later.min() * 1.15) if len(later) else -1.0
fig, axes = plt.subplots(1, len(configs), figsize=(3.2 * len(configs), 3.8), sharey=True, squeeze=False)
for ax, key in zip(axes[0], configs):
    label, color = STYLE[key]
    g = sel(per_seed, key)
    m = g.groupby("ep").gain.mean()
    ax.bar(m.index, m.clip(YMIN, YMAX), color=color, width=0.7)
    ax.scatter(g.ep, g.gain.clip(YMIN, YMAX), s=9, color=TEXT, alpha=0.5, zorder=3, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlim(0.4, per_seed.ep.max() + 0.6)
    # 1에폭 상승폭은 너무 커서 막대를 자르고, 값은 제목에 적는다
    title = label + (f"\nepoch 1: +{m[1]:.1f}%p (bar cut)" if 1 in m.index and m[1] > YMAX else "")
    tidy(ax, "Epoch", "Accuracy change from previous epoch (%p)" if ax is axes[0][0] else "", title)
ax.set_ylim(YMIN, YMAX)
fig.suptitle("Gain per epoch (epoch 0 = before training): bar = seed mean, dot = each seed",
             x=0.01, y=1.08, ha="left", fontsize=11, color=TEXT)
save(fig, "3_gain_per_epoch.png")

# 4) 마지막 에폭 정확도 (미리 정한 판정 기준): 점 = 시드, 가로선 = 평균
if len(summary):
    fig, ax = plt.subplots(figsize=(1.6 * len(configs) + 2, 4.5))
    xs = []
    for i, key in enumerate(configs):
        label, color = STYLE[key]
        g = sel(summary, key)
        if not len(g): continue
        y = g.acc_final * 100
        ax.scatter(np.full(len(y), i), y, s=60, color=color, edgecolor="white", lw=1.5, zorder=3)
        ax.hlines(y.mean(), i - 0.25, i + 0.25, color=TEXT, lw=1.5, zorder=2)
        ax.text(i + 0.3, y.mean(), f"{y.mean():.2f}", va="center", fontsize=8.5, color=TEXT)
        xs.append(i)
    ax.set_xticks(range(len(configs)), [STYLE[k][0] for k in configs], fontsize=8.5)
    ax.set_xlim(-0.5, len(configs) - 0.3)
    ep = ", ".join(str(e) for e in sorted(summary.epochs.unique()))
    tidy(ax, "", "Final-epoch validation accuracy (%)",
         f"Final epoch accuracy ({ep} epochs). Dots = seeds, line = mean")
    save(fig, "4_final_accuracy.png")
else:
    print("summary.csv 가 아직 없어서 4번 그래프는 건너뛰어요 (끝난 실행이 있어야 함)")

# 5) 가중치가 원래에서 얼마나 움직였나 (질문 4): ‖ΔW‖/‖W0‖, 층 평균
fig, ax = plt.subplots(figsize=(9, 4.5))
for key in configs:
    band(ax, sel(steps.dropna(subset=["update_rel"]), key), "update_rel", key)
tidy(ax, "Epoch", "Relative weight change  |ΔW| / |W0|",
     "How far the adapted weights moved from the pretrained ones (mean over adapted layers)")
ax.legend(frameon=False, fontsize=8.5)
save(fig, "5_weight_change.png")

print("\n에폭 끝 검증 정확도 (0 = 학습 전, 시드 평균 %):")
print(table.pivot_table(index="ep", columns=["config", "r"], values="mean").to_string())
