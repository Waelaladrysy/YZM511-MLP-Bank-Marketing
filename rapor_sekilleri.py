import json
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9})


def box(ax, x, y, w, h, text, fc="#E8EEF7", ec="#4C72B0", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, color="#333"))


def flow_diagram(path="figures/flow_split_nested_cv.png"):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.6); ax.axis("off")
    box(ax, 2.6, 5.9, 4.8, 0.55, "bank-additional.csv (4119 satır)\nduration çıkarıldı, 19 tam kopya silindi -> 4100", bold=True)
    arrow(ax, 5, 5.9, 5, 5.55)
    box(ax, 2.6, 5.0, 4.8, 0.5, "Stratified split (seed 14930)")
    arrow(ax, 4.2, 5.0, 2.2, 4.55); arrow(ax, 5.8, 5.0, 8.0, 4.55)
    box(ax, 0.3, 3.95, 3.8, 0.6, "Development %80\n3280 satır, 360 pozitif (%10.98)", fc="#EAF4EA", ec="#55A868", bold=True)
    box(ax, 6.6, 3.95, 3.1, 0.6, "Bağımsız test %20\n820 satır, 90 pozitif", fc="#F7E8E8", ec="#C44E52", bold=True)
    arrow(ax, 2.2, 3.95, 2.2, 3.6)
    box(ax, 0.3, 2.75, 3.8, 0.85,
        "Outer StratifiedKFold (3 kat, seed 14931)\nOuter train -> Inner StratifiedKFold (3 kat)\n12 aday (M1-M6, R1-R6), seçim: iç CV mean AP")
    arrow(ax, 2.2, 2.75, 2.2, 2.4)
    box(ax, 0.3, 1.6, 3.8, 0.8,
        "Her eğitimde: %15 early-stop ayrımı\nfold içi ön işleme (fit sadece eğitim kısmında)\nMLP + ReduceLROnPlateau + early stopping")
    arrow(ax, 2.2, 1.6, 2.2, 1.25)
    box(ax, 0.3, 0.45, 3.8, 0.8, "Outer evaluation: sadece ölçüm\nMLP manuel, MLP random, LR, Dummy\nMean ± SD (n=3)")
    box(ax, 4.6, 2.75, 1.7, 0.85, "Tüm development\nüzerinde iç CV\n-> M2 seçildi")
    arrow(ax, 4.1, 3.17, 4.6, 3.17)
    arrow(ax, 5.45, 2.75, 5.45, 2.4)
    box(ax, 4.6, 1.6, 1.7, 0.8, "Nihai eğitim\n3 init seed\n+ LR, Dummy")
    arrow(ax, 6.3, 2.0, 6.8, 2.0)
    box(ax, 6.8, 1.6, 2.9, 0.8, "test_predictions_locked.csv\nayrı commit (C4, 49e82d8)", fc="#FFF4E0", ec="#DD8452")
    arrow(ax, 8.15, 3.95, 8.15, 2.4)
    arrow(ax, 8.15, 1.6, 8.15, 1.25)
    box(ax, 6.8, 0.45, 2.9, 0.8, "Test etiketleri okundu (C5)\nmetrikler, bootstrap CI,\nROC/PR, hata analizi", fc="#F7E8E8", ec="#C44E52")
    plt.savefig(path); plt.close(fig)


def architecture(path="figures/mlp_architecture.png", n_in=62, hidden=32):
    p1 = n_in * hidden + hidden
    p2 = hidden + 1
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.set_xlim(0, 10); ax.set_ylim(0.2, 3.1); ax.axis("off")
    box(ax, 0.2, 1.1, 2.4, 1.8, f"Girdi: {n_in}\n9 sayısal\n+ pdays_999\n+ {n_in - 10} one-hot", fc="#EAF4EA", ec="#55A868")
    arrow(ax, 2.6, 2.0, 3.6, 2.0)
    ax.text(3.1, 2.25, f"W1: {n_in}x{hidden}\n+ b1: {hidden}", ha="center", fontsize=8)
    box(ax, 3.6, 1.1, 2.2, 1.8, f"Gizli katman\n{hidden} nöron\nReLU", bold=True)
    arrow(ax, 5.8, 2.0, 6.8, 2.0)
    ax.text(6.3, 2.25, f"W2: {hidden}x1\n+ b2: 1", ha="center", fontsize=8)
    box(ax, 6.8, 1.1, 2.9, 1.8, "Çıkış: 1 logit\nBCEWithLogitsLoss\nsigmoid -> olasılık\neşik 0.50", fc="#FFF4E0", ec="#DD8452")
    ax.text(5, 0.45, f"Öğrenilebilir parametre: ({n_in}·{hidden} + {hidden}) + ({hidden}·1 + 1) = {p1} + {p2} = {p1 + p2}",
            ha="center", fontsize=9.5, fontweight="bold")
    plt.savefig(path); plt.close(fig)


if __name__ == "__main__":
    try:
        with open("results/final_hyperparameters.json") as f:
            hp = json.load(f)
        n_in, hidden = hp["architecture"]["n_inputs"], hp["architecture"]["hidden"][0]
    except FileNotFoundError:
        n_in, hidden = 62, 32
    flow_diagram()
    architecture(n_in=n_in, hidden=hidden)
