"""
visualize_models.py - Danh gia va truc quan hoa so sanh 3 mo hinh
Xuat ra thu muc charts/ voi nhieu loai bieu do dep hon.

Usage:
    python visualize_models.py
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os, json, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
from collections import defaultdict
import tensorflow as tf

# ── Cau hinh ──────────────────────────────────────────────────────────────────
DATA_DIR   = r"C:\Users\Uncle Bao\Desktop\AI\merged_dataset"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED       = 123
OUT_DIR    = r"C:\Users\Uncle Bao\Desktop\AI\charts"
os.makedirs(OUT_DIR, exist_ok=True)

# Palette dep hon
COLORS = {
    "MobileNetV2":    "#38BDF8",
    "EfficientNetB0": "#4ADE80",
    "ResNet50V2":     "#FB923C",
}
BG      = "#0F172A"   # navy den
PANEL   = "#1E293B"   # panel toi
GRID_C  = "#334155"   # grid mat
TEXT_W  = "#F1F5F9"   # chu trang
TEXT_M  = "#94A3B8"   # chu xam

# Chon font ho tro tieng Viet
import matplotlib.font_manager as fm
_VI_FONTS = ["Arial", "Segoe UI", "Tahoma", "Calibri", "Arial Unicode MS",
             "FreeSans", "Liberation Sans", "DejaVu Sans"]
_avail = {f.name for f in fm.fontManager.ttflist}
_vi_font = next((f for f in _VI_FONTS if f in _avail), "DejaVu Sans")

plt.rcParams.update({
    'font.family':       _vi_font,
    'text.color':        TEXT_W,
    'axes.labelcolor':   TEXT_W,
    'xtick.color':       TEXT_M,
    'ytick.color':       TEXT_M,
    'axes.edgecolor':    GRID_C,
    'figure.facecolor':  BG,
    'axes.facecolor':    PANEL,
    'axes.grid':         True,
    'grid.color':        GRID_C,
    'grid.linewidth':    0.6,
    'grid.linestyle':    '--',
    'legend.framealpha': 0.85,
    'legend.facecolor':  PANEL,
    'legend.edgecolor':  GRID_C,
})

MODELS_INFO = {
    "MobileNetV2": {
        "file":       "nail_disease_model_v2.keras",
        "preprocess": tf.keras.applications.mobilenet_v2.preprocess_input,
        "size_mb":    27.9,
        "params_m":   3.5,
    },
    "EfficientNetB0": {
        "file":       "efficientnet_model.keras",
        "preprocess": tf.keras.applications.efficientnet.preprocess_input,
        "size_mb":    51.0,
        "params_m":   5.3,
    },
    "ResNet50V2": {
        "file":       "resnet_model.keras",
        "preprocess": tf.keras.applications.resnet_v2.preprocess_input,
        "size_mb":    227.5,
        "params_m":   25.6,
    },
}

# ── Load class names ───────────────────────────────────────────────────────────
CNF = os.path.join(os.path.dirname(DATA_DIR), "class_names.json")
if os.path.exists(CNF):
    with open(CNF, "r", encoding="utf-8") as f:
        meta = json.load(f)
    class_names = meta["class_order"]
    vi_map = meta["class_vi_names"]
else:
    class_names = sorted(os.listdir(DATA_DIR))
    vi_map = {c: c for c in class_names}

vi_names    = [vi_map.get(c, c) for c in class_names]
num_classes = len(class_names)

# Ten ngan hon (cat bo phan trong ngoac cho gon)
def short_name(s, maxlen=22):
    s = s.split("(")[0].strip()
    return s[:maxlen] + "…" if len(s) > maxlen else s

short_vi = [short_name(v) for v in vi_names]

# ── Load validation set ────────────────────────────────────────────────────────
print("[INFO] Dang tai validation dataset...")
val_ds_raw = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)
val_true_labels, val_images_list = [], []
for imgs, lbls in val_ds_raw:
    for img, lbl in zip(imgs.numpy(), lbls.numpy()):
        val_true_labels.append(int(lbl))
        val_images_list.append(img)

# dem so anh moi class
val_counts = defaultdict(int)
for lbl in val_true_labels:
    val_counts[class_names[lbl]] += 1

total_val = len(val_true_labels)
print(f"[OK] Validation: {total_val} anh, {num_classes} classes\n")

# ── Danh gia model ────────────────────────────────────────────────────────────
def evaluate_model(name, info):
    path = os.path.join(os.path.dirname(DATA_DIR), info["file"])
    if not os.path.exists(path):
        print(f"[WARN] Bo qua {name}: khong tim thay file")
        return None
    print(f"[...] Dang danh gia {name}...")
    model = tf.keras.models.load_model(path)
    prep  = info["preprocess"]
    t0    = time.time()
    preds = []
    for s in range(0, len(val_images_list), 64):
        batch = np.array(val_images_list[s:s+64], dtype=np.float32)
        out   = model.predict(prep(batch), verbose=0)
        preds.extend(np.argmax(out, 1).tolist())
    elapsed = time.time() - t0
    ms_per  = elapsed / total_val * 1000

    correct = sum(p == t for p, t in zip(preds, val_true_labels))
    acc     = correct / total_val
    cc, ct  = defaultdict(int), defaultdict(int)
    cm      = np.zeros((num_classes, num_classes), int)
    for p, t in zip(preds, val_true_labels):
        cls = class_names[t]; ct[cls] += 1
        if p == t: cc[cls] += 1
        cm[t][p] += 1
    per = {c: cc[c]/ct[c] if ct[c] else 0.0 for c in class_names}

    tf.keras.backend.clear_session(); del model
    print(f"   [OK] {name}: {acc*100:.2f}% | {ms_per:.1f} ms/img")
    return {"name": name, "overall_acc": acc, "per_class": per,
            "cm": cm, "ms_per_img": ms_per,
            "size_mb": info["size_mb"], "params_m": info["params_m"]}

results = {n: r for n, info in MODELS_INFO.items()
           if (r := evaluate_model(n, info)) is not None}
model_names = list(results.keys())
if not results:
    print("[ERROR] Khong co model nao load duoc!"); exit(1)

best_m = max(results, key=lambda m: results[m]["overall_acc"])

# ═════════════════════════════════════════════════════════════════════════════
# BIEU DO 1 — Summary Dashboard (4 panel gop lai 1 figure)
# ═════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 10), facecolor=BG)
fig.suptitle("NAIL DISEASE AI — MODEL COMPARISON DASHBOARD",
             fontsize=20, fontweight='bold', color=TEXT_W, y=0.98)
gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35,
              left=0.07, right=0.97, top=0.92, bottom=0.08)

# ── Panel A: Overall Accuracy (gradient bar) ──────────────────────────────────
ax_a = fig.add_subplot(gs[0, 0])
ax_a.set_facecolor(PANEL)
ax_a.set_title("Overall Accuracy", fontsize=13, fontweight='bold', pad=10, color=TEXT_W)

sorted_mn = sorted(model_names, key=lambda m: results[m]["overall_acc"])
accs  = [results[m]["overall_acc"] * 100 for m in sorted_mn]
cols  = [COLORS[m] for m in sorted_mn]

bars = ax_a.barh(sorted_mn, accs, color=cols, height=0.5,
                 edgecolor=BG, linewidth=1.5, zorder=3)
for bar, acc, m in zip(bars, accs, sorted_mn):
    ax_a.text(acc + 0.5, bar.get_y() + bar.get_height()/2,
              f"{acc:.1f}%", va='center', ha='left',
              color=COLORS[m], fontsize=13, fontweight='bold')
ax_a.set_xlim(0, 105); ax_a.set_xlabel("Accuracy (%)", fontsize=10)
ax_a.tick_params(labelsize=10)
ax_a.set_axisbelow(True)
for spine in ax_a.spines.values(): spine.set_visible(False)

# ── Panel B: Model Size & Speed ───────────────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 1])
ax_b.set_facecolor(PANEL)
ax_b.set_title("Size & Inference Speed", fontsize=13, fontweight='bold', pad=10, color=TEXT_W)

x_pos = np.arange(len(model_names))
sizes = [results[m]["size_mb"] for m in model_names]
speeds= [results[m]["ms_per_img"] for m in model_names]
cols_list = [COLORS[m] for m in model_names]

ax_b2 = ax_b.twinx()
b1 = ax_b.bar(x_pos - 0.2, sizes,  0.35, color=cols_list, alpha=0.8, label="Size (MB)", zorder=3)
b2 = ax_b2.bar(x_pos + 0.2, speeds, 0.35, color=cols_list, alpha=0.45, hatch='//', label="Speed (ms/img)", zorder=3)
ax_b.set_xticks(x_pos); ax_b.set_xticklabels(model_names, fontsize=9, rotation=10)
ax_b.set_ylabel("Model Size (MB)", fontsize=9, color=TEXT_W)
ax_b2.set_ylabel("ms / image", fontsize=9, color=TEXT_M)
ax_b.tick_params(axis='y', labelcolor=TEXT_W)
ax_b2.tick_params(axis='y', labelcolor=TEXT_M)
for spine in ax_b.spines.values(): spine.set_color(GRID_C)
for spine in ax_b2.spines.values(): spine.set_color(GRID_C)
ax_b.set_axisbelow(True)
handles = [mpatches.Patch(facecolor=cols_list[0], label='Size (MB)'),
           mpatches.Patch(facecolor=cols_list[0], alpha=0.4, hatch='//', label='Speed (ms/img)')]
ax_b.legend(handles=handles, fontsize=8, loc='upper left')

# Them nhan tren moi cot
for bar, v in zip(b1.patches, sizes):
    ax_b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2,
              f"{v:.0f}", ha='center', va='bottom', fontsize=8, color=TEXT_W, fontweight='bold')
for bar, v in zip(b2.patches, speeds):
    ax_b2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
               f"{v:.1f}", ha='center', va='bottom', fontsize=8, color=TEXT_M, fontweight='bold')

# ── Panel C: Radar Chart sach hon ─────────────────────────────────────────────
ax_c = fig.add_subplot(gs[0, 2], polar=True)
ax_c.set_facecolor(PANEL)
ax_c.set_title("Multi-criteria Radar", fontsize=13, fontweight='bold', pad=20, color=TEXT_W)

cats   = ["Accuracy", "Top-5\nclass", "Bottom-5\nclass", "Speed\n(Fast=Good)", "Compact\n(Small=Good)"]
N      = len(cats)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]

def radar_vals(r):
    per  = list(r["per_class"].values())
    srt  = sorted(per, reverse=True)
    t5   = np.mean(srt[:5]) * 100
    b5   = np.mean(srt[-5:]) * 100
    spd  = max(0, 100 - r["ms_per_img"] * 1.5)
    size = max(0, 100 - r["size_mb"] / 2.5)
    return [r["overall_acc"]*100, t5, b5, spd, size]

for m in model_names:
    vals = radar_vals(results[m]) + [radar_vals(results[m])[0]]
    ax_c.plot(angles, vals, color=COLORS[m], lw=2.5, label=m)
    ax_c.fill(angles, vals, color=COLORS[m], alpha=0.12)

ax_c.set_xticks(angles[:-1])
ax_c.set_xticklabels(cats, fontsize=9, color=TEXT_W)
ax_c.set_yticks([25, 50, 75, 100])
ax_c.set_yticklabels(['25', '50', '75', '100'], fontsize=7, color=TEXT_M)
ax_c.yaxis.grid(True, color=GRID_C, ls='--', lw=0.6)
ax_c.xaxis.grid(True, color=GRID_C, ls='--', lw=0.6)
ax_c.spines['polar'].set_color(GRID_C)
ax_c.set_facecolor(PANEL)
ax_c.legend(loc='lower right', bbox_to_anchor=(1.45, -0.1), fontsize=9, labelcolor=TEXT_W)

# ── Panel D: Per-class heatmap (nua tren) ─────────────────────────────────────
ax_d = fig.add_subplot(gs[1, :])
ax_d.set_facecolor(PANEL)
ax_d.set_title("Per-class Accuracy Heatmap — All 24 Diseases", fontsize=13, fontweight='bold', pad=10, color=TEXT_W)

matrix = np.array([[results[m]["per_class"].get(c, 0)*100 for c in class_names]
                    for m in model_names])
im = ax_d.imshow(matrix, aspect='auto', cmap='RdYlGn', vmin=0, vmax=100)

ax_d.set_xticks(range(num_classes))
ax_d.set_xticklabels(short_vi, rotation=40, ha='right', fontsize=7.5, color=TEXT_W)
ax_d.set_yticks(range(len(model_names)))
ax_d.set_yticklabels(model_names, fontsize=10, color=TEXT_W)

for i in range(len(model_names)):
    for j in range(num_classes):
        v = matrix[i, j]
        txt_col = 'black' if 35 < v < 75 else 'white'
        ax_d.text(j, i, f"{v:.0f}", ha='center', va='center',
                  fontsize=7, color=txt_col, fontweight='bold')

cbar = fig.colorbar(im, ax=ax_d, shrink=0.7, pad=0.01)
cbar.set_label("Accuracy (%)", color=TEXT_W, fontsize=10)
plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=TEXT_W)
for spine in ax_d.spines.values(): spine.set_color(GRID_C)
ax_d.grid(False)

path1 = os.path.join(OUT_DIR, "01_dashboard.png")
plt.savefig(path1, dpi=160, bbox_inches='tight', facecolor=BG)
plt.close()
print(f"[SAVED] {path1}")


# ═════════════════════════════════════════════════════════════════════════════
# BIEU DO 2 — Per-class chi tiet chia 2 nua (12 class moi nua)
# ═════════════════════════════════════════════════════════════════════════════
def draw_per_class_half(cls_slice, vi_slice, title, filename):
    fig, ax = plt.subplots(figsize=(16, 8), facecolor=BG)
    ax.set_facecolor(PANEL)
    ax.set_title(title, fontsize=14, fontweight='bold', color=TEXT_W, pad=14)

    x    = np.arange(len(cls_slice))
    w    = 0.22
    n    = len(model_names)
    for i, m in enumerate(model_names):
        vals = [results[m]["per_class"].get(c, 0)*100 for c in cls_slice]
        off  = (i - n/2 + 0.5) * w
        bars = ax.bar(x + off, vals, w, color=COLORS[m], label=m,
                      edgecolor=BG, linewidth=0.8, zorder=3)
        # nhan tren moi cot
        for bar, v in zip(bars, vals):
            if v > 5:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        f"{v:.0f}", ha='center', va='bottom', fontsize=6.5,
                        color=COLORS[m], fontweight='bold')

    ax.axhline(50, color='#F87171', ls='--', lw=1.5, label='Nguong 50%', zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(vi_slice, rotation=35, ha='right', fontsize=9, color=TEXT_W)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 118)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.legend(fontsize=10, labelcolor=TEXT_W, loc='upper right')
    ax.set_axisbelow(True)
    for spine in ax.spines.values(): spine.set_color(GRID_C)

    # them so mau nen khac nhau giua cac class
    for j in range(len(cls_slice)):
        if j % 2 == 0:
            ax.axvspan(j - 0.5, j + 0.5, color='white', alpha=0.02, zorder=0)

    # them so luong anh validation moi class
    ax2 = ax.twinx()
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("So anh validation", fontsize=9, color=TEXT_M)
    ax2.tick_params(axis='y', labelcolor=TEXT_M)
    for spine in ax2.spines.values(): spine.set_color(GRID_C)
    counts = [val_counts.get(c, 0) for c in cls_slice]
    ax2.step(x, [c/max(counts)*100 if max(counts) else 0 for c in counts],
             where='mid', color='#CBD5E1', lw=1.2, ls=':', alpha=0.6, label='Val samples')
    ax2.set_yticks([])

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"[SAVED] {filename}")

half = num_classes // 2
draw_per_class_half(
    class_names[:half], short_vi[:half],
    f"Per-class Accuracy — Nhom 1 (Benh 1-{half})",
    os.path.join(OUT_DIR, "02a_per_class_group1.png")
)
draw_per_class_half(
    class_names[half:], short_vi[half:],
    f"Per-class Accuracy — Nhom 2 (Benh {half+1}-{num_classes})",
    os.path.join(OUT_DIR, "02b_per_class_group2.png")
)


# ═════════════════════════════════════════════════════════════════════════════
# BIEU DO 3 — Top & Bottom 5 class (best model)
# ═════════════════════════════════════════════════════════════════════════════
per_best  = results[best_m]["per_class"]
sorted_c  = sorted(class_names, key=lambda c: per_best.get(c, 0), reverse=True)
top5, bot5 = sorted_c[:5], sorted_c[-5:]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)
fig.suptitle(f"Model tốt nhất: {best_m}  —  Phân tích Top & Bottom 5 bệnh",
             fontsize=14, fontweight='bold', color=TEXT_W, y=1.01)

for ax, cls_list, label, col, icon in [
    (ax1, top5, "TOP 5 — Dự đoán CHÍNH XÁC nhất", "#4ADE80", "▲"),
    (ax2, bot5, "BOTTOM 5 — Dự đoán KÉM nhất (cần thêm dữ liệu)", "#F87171", "▼"),
]:
    ax.set_facecolor(PANEL)
    ax.set_title(f"{icon} {label}", fontsize=12, fontweight='bold', color=col, pad=10)
    names_vi = [vi_map.get(c, c) for c in cls_list]
    accs_val  = [per_best.get(c, 0)*100 for c in cls_list]
    cnts      = [val_counts.get(c, 0) for c in cls_list]

    bars = ax.barh(names_vi, accs_val, color=col, height=0.55,
                   edgecolor=BG, linewidth=1.2, zorder=3)
    # background zebra
    for i, (bar, acc, cnt) in enumerate(zip(bars, accs_val, cnts)):
        ax.axhspan(bar.get_y()-0.15, bar.get_y()+bar.get_height()+0.15,
                   color='white', alpha=0.025 if i%2==0 else 0.0, zorder=0)
        # nhan accuracy + so anh
        ax.text(acc + 1, bar.get_y() + bar.get_height()/2,
                f"{acc:.1f}%  ({cnt} ảnh val)", va='center', ha='left',
                color=TEXT_W, fontsize=11, fontweight='bold')

    ax.axvline(50, color='#94A3B8', ls='--', lw=1.2, alpha=0.7)
    ax.set_xlim(0, 125); ax.set_xlabel("Accuracy (%)", fontsize=10)
    ax.tick_params(axis='y', labelsize=9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values(): spine.set_color(GRID_C)

plt.tight_layout()
path3 = os.path.join(OUT_DIR, "03_top_bottom.png")
plt.savefig(path3, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print(f"[SAVED] {path3}")


# ═════════════════════════════════════════════════════════════════════════════
# BIEU DO 4 — Accuracy vs Cost (scatter dep)
# ═════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(1, 1, figsize=(11, 7), facecolor=BG)
ax.set_facecolor(PANEL)
ax.set_title("Accuracy vs Toc do vs Kich thuoc Model\n(Bong bong lon = Model nang hon)",
             fontsize=14, fontweight='bold', color=TEXT_W, pad=12)

for m in model_names:
    r    = results[m]
    size = r["size_mb"]
    spd  = r["ms_per_img"]
    acc  = r["overall_acc"] * 100
    col  = COLORS[m]

    # bong bong chinh
    sc = ax.scatter(spd, acc, s=size * 4.5, color=col, alpha=0.75,
                    edgecolors='white', linewidths=2, zorder=5)
    # vong ngoai phat sang
    ax.scatter(spd, acc, s=size * 4.5 * 1.6, color=col, alpha=0.12, zorder=4)

    # nhan model
    ax.annotate(
        f"{m}\n{acc:.1f}%\n{size:.0f} MB | {spd:.1f} ms",
        (spd, acc), fontsize=10, color=TEXT_W, fontweight='bold',
        xytext=(10, 12), textcoords='offset points',
        bbox=dict(boxstyle='round,pad=0.4', facecolor=PANEL, edgecolor=col, linewidth=1.5),
        arrowprops=dict(arrowstyle='->', color=col, lw=1.5)
    )

# Vung goi y
ax.fill_betweenx([0, 100], 0, 35, color='#4ADE80', alpha=0.04, label='Vung: Nhanh')
ax.fill_betweenx([80, 100], 0, 200, color='#38BDF8', alpha=0.04, label='Vung: Do chinh xac cao')
ax.text(2, 2, "Nhanh", color='#4ADE80', fontsize=9, alpha=0.7)
ax.text(2, 98, "Chinh xac cao", color='#38BDF8', fontsize=9, alpha=0.7, va='top')

ax.set_xlabel("Inference Speed (ms / anh)  —  Cang nho cang nhanh", fontsize=11)
ax.set_ylabel("Validation Accuracy (%)", fontsize=11)
ax.set_ylim(50, 100); ax.set_xlim(15, 65)
ax.yaxis.set_major_locator(MultipleLocator(5))
ax.xaxis.set_major_locator(MultipleLocator(5))
for spine in ax.spines.values(): spine.set_color(GRID_C)

plt.tight_layout()
path4 = os.path.join(OUT_DIR, "04_tradeoff_chart.png")
plt.savefig(path4, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print(f"[SAVED] {path4}")


# ═════════════════════════════════════════════════════════════════════════════
# BIEU DO 5 — Confusion Matrix model tot nhat (sach, dep)
# ═════════════════════════════════════════════════════════════════════════════
cm      = results[best_m]["cm"].astype(float)
cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

fig, ax = plt.subplots(figsize=(18, 15), facecolor=BG)
ax.set_facecolor(BG)
im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1, aspect='auto')

ax.set_xticks(range(num_classes))
ax.set_yticks(range(num_classes))
ax.set_xticklabels(short_vi, rotation=45, ha='right', fontsize=8, color=TEXT_W)
ax.set_yticklabels(short_vi, fontsize=8, color=TEXT_W)

# chi hien gia tri lon hon 0.05
for i in range(num_classes):
    for j in range(num_classes):
        v = cm_norm[i, j]
        if v >= 0.05:
            txt_c = 'black' if v > 0.5 else 'white'
            ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                    fontsize=6.5, color=txt_c, fontweight='bold')

# to dam duong cheo
for i in range(num_classes):
    rect = plt.Rectangle((i-0.5, i-0.5), 1, 1, fill=False,
                          edgecolor=COLORS[best_m], linewidth=1.5)
    ax.add_patch(rect)

cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Ti le du doan (chuan hoa theo hang)", color=TEXT_W, fontsize=10)
plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=TEXT_W)

ax.set_xlabel("Du doan (Predicted Class)", color=TEXT_W, fontsize=12, labelpad=8)
ax.set_ylabel("Thuc te (True Class)", color=TEXT_W, fontsize=12, labelpad=8)
ax.set_title(f"Confusion Matrix — {best_m}  (Model tot nhat)\nDuong cheo = Du doan dung | O khac = Nham sang benh nao",
             color=TEXT_W, fontsize=13, fontweight='bold', pad=14)
for spine in ax.spines.values(): spine.set_color(GRID_C)
ax.grid(False)

plt.tight_layout()
path5 = os.path.join(OUT_DIR, "05_confusion_matrix.png")
plt.savefig(path5, dpi=160, bbox_inches='tight', facecolor=BG)
plt.close()
print(f"[SAVED] {path5}")


# ── Tong ket ──────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[DONE] Tat ca bieu do da luu tai:")
print(f"   {OUT_DIR}")
print("   01_dashboard.png           - Tong quan (4 panel)")
print("   02a_per_class_group1.png   - Per-class nhom 1")
print("   02b_per_class_group2.png   - Per-class nhom 2")
print("   03_top_bottom.png          - Top/Bottom 5 benh")
print("   04_tradeoff_chart.png      - Accuracy vs Speed vs Size")
print("   05_confusion_matrix.png    - Confusion Matrix")
print("="*60)
print(f"\n[RANKING] Model tot nhat: {best_m} ({results[best_m]['overall_acc']*100:.2f}%)")
