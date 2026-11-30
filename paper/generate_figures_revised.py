"""
Generates all three 300 DPI publication figures for the revised IEEE paper
directly from Single-Source-of-Truth JSON artifacts in model/.
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER_DIR = Path(__file__).resolve().parent
ROOT_DIR = PAPER_DIR.parent
MODEL_DIR = ROOT_DIR / "model"
OUT_DIR = PAPER_DIR / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_REG = r"C:\Windows\Fonts\times.ttf"
FONT_BOLD = r"C:\Windows\Fonts\timesbd.ttf"
FONT_ITAL = r"C:\Windows\Fonts\timesi.ttf"


def get_font(path, size):
    return ImageFont.truetype(path, size)


def draw_rotated_text(base_img, xy, text, font, fill=(0, 0, 0), angle=90):
    dummy = ImageDraw.Draw(base_img)
    bbox = dummy.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0] + 10, bbox[3] - bbox[1] + 10
    txt_img = Image.new("RGBA", (tw, th), (255, 255, 255, 0))
    td = ImageDraw.Draw(txt_img)
    td.text((5, 5), text, font=font, fill=fill)
    rot = txt_img.rotate(angle, expand=True)
    base_img.paste(rot, (int(xy[0] - rot.width / 2), int(xy[1] - rot.height / 2)), rot)


def make_fig1_common_ablation():
    """Fig. 1: Identical Common-Manifest Feature Ablation (N=15,000, Prev=21.79%) loaded from JSON."""
    with open(MODEL_DIR / "feature_ablation_metrics.json", "r", encoding="utf-8") as f:
        mods = json.load(f)["models"]

    s_arch = mods["archive_13feat_on_common_val_tuned_thresh"]
    s_13 = mods["indomain_13feat_common"]["test"]
    s_16 = mods["indomain_16feat_common"]["test"]
    s_18 = mods["indomain_18feat_common"]["test"]

    series = [
        ("Archive 13-Feat (Val Thresh=0.23)", (148, 163, 184), s_arch),
        ("In-Domain 13-Feat (Thresh=0.34)", (99, 102, 241), s_13),
        ("In-Domain 16-Feat (Thresh=0.54)", (37, 99, 235), s_16),
        ("Production 18-Feat (Thresh=0.53)", (5, 150, 105), s_18),
    ]
    keys = [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Recall", "recall"), ("Precision", "precision"), ("F2-Score", "f2_score")]

    W, H = 1560, 940
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_lbl = get_font(FONT_BOLD, 28)
    f_tck = get_font(FONT_REG, 24)
    f_val = get_font(FONT_BOLD, 18)
    f_leg = get_font(FONT_REG, 23)

    left, top, right, bottom = 155, 105, 1510, 795
    pw, ph = right - left, bottom - top

    for step in range(6):
        v = step * 0.2
        y = int(bottom - v * ph)
        draw.line([(left, y), (right, y)], fill=(218, 224, 232), width=2)
        t_s = f"{v:.1f}"
        tb = draw.textbbox((0, 0), t_s, font=f_tck)
        draw.text((left - (tb[2] - tb[0]) - 14, y - 13), t_s, font=f_tck, fill=(20, 20, 20))
    draw.rectangle([left, top, right, bottom], outline=(40, 40, 40), width=3)

    n_grp = len(keys)
    grp_w = pw / n_grp
    bar_w = int(grp_w * 0.18)
    gap = int(grp_w * 0.03)

    for gi, (mlabel, mkey) in enumerate(keys):
        cx = left + (gi + 0.5) * grp_w
        tot_w = 4 * bar_w + 3 * gap
        sx = cx - tot_w / 2
        for si, (_, col, mdict) in enumerate(series):
            val = float(mdict[mkey])
            bx0 = int(sx + si * (bar_w + gap))
            bx1 = bx0 + bar_w
            by0 = int(bottom - val * ph)
            draw.rectangle([bx0, by0, bx1, bottom], fill=col, outline=(30, 30, 30), width=1)
            vs = f"{val:.3f}"
            vb = draw.textbbox((0, 0), vs, font=f_val)
            draw.text((int(bx0 + bar_w / 2 - (vb[2] - vb[0]) / 2), max(top + 2, by0 - 24)), vs, font=f_val, fill=(15, 15, 15))
        mb = draw.textbbox((0, 0), mlabel, font=f_lbl)
        draw.text((int(cx - (mb[2] - mb[0]) / 2), bottom + 16), mlabel, font=f_lbl, fill=(10, 10, 10))

    xlab = "Binary Metrics on Identical Common Test Manifest (N = 15,000, Prev = 21.79%)"
    xb = draw.textbbox((0, 0), xlab, font=f_lbl)
    draw.text((int(left + pw / 2 - (xb[2] - xb[0]) / 2), bottom + 68), xlab, font=f_lbl, fill=(10, 10, 10))
    draw_rotated_text(img, (48, int(top + ph / 2)), "Evaluation Score (Dimensionless, 0.0 to 1.0)", f_lbl, fill=(10, 10, 10), angle=90)

    lx, ly = 160, 16
    for si, (sname, col, _) in enumerate(series):
        cx_l = lx + (si % 2) * 670
        ry_l = ly + (si // 2) * 36
        draw.rectangle([cx_l, ry_l + 4, cx_l + 24, ry_l + 24], fill=col, outline=(30, 30, 30), width=1)
        draw.text((cx_l + 34, ry_l), sname, font=f_leg, fill=(20, 20, 20))

    img.save(OUT_DIR / "fig1_common_ablation.png", dpi=(300, 300))
    print("Saved fig1_common_ablation.png")


def make_fig2_confusion_matrix():
    """Fig. 2: 7x7 Multiclass Confusion Matrix from multiclass_calibrated_metrics.json."""
    with open(MODEL_DIR / "multiclass_calibrated_metrics.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    cm = np.array(data["confusion_matrix"], dtype=int)
    labels = ["C0: No Rain", "C1: V. Light", "C2: Light", "C3: Moderate", "C4: Heavy", "C5: V. Heavy", "C6: Ext. Heavy"]
    cm_pct = (cm / cm.sum(axis=1, keepdims=True)) * 100.0

    W, H = 1550, 1180
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_axis = get_font(FONT_BOLD, 30)
    f_tick = get_font(FONT_REG, 24)
    f_cell_b = get_font(FONT_BOLD, 24)
    f_cell_s = get_font(FONT_REG, 20)

    left, top, right, bottom = 260, 75, 1340, 965
    cw, ch = (right - left) / 7.0, (bottom - top) / 7.0

    for i in range(7):
        for j in range(7):
            pct, cnt = float(cm_pct[i, j]), int(cm[i, j])
            t = np.clip(pct / 75.0, 0.0, 1.0)
            col = (int(246 - t * 222), int(249 - t * 171), int(253 - t * 75))
            x0, y0, x1, y1 = int(left + j * cw), int(top + i * ch), int(left + (j + 1) * cw), int(top + (i + 1) * ch)
            draw.rectangle([x0, y0, x1, y1], fill=col, outline=(210, 218, 226), width=2)
            if i == j:
                draw.rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], outline=(15, 23, 42), width=3)
            tc = (255, 255, 255) if pct > 36.0 else (15, 23, 42)
            s_c, s_p = f"{cnt:,}", f"({pct:.1f}%)"
            b1, b2 = draw.textbbox((0, 0), s_c, font=f_cell_b), draw.textbbox((0, 0), s_p, font=f_cell_s)
            draw.text((int(x0 + cw / 2 - (b1[2] - b1[0]) / 2), int(y0 + ch / 2 - 28)), s_c, font=f_cell_b, fill=tc)
            draw.text((int(x0 + cw / 2 - (b2[2] - b2[0]) / 2), int(y0 + ch / 2 + 4)), s_p, font=f_cell_s, fill=tc)

    draw.rectangle([left, top, right, bottom], outline=(30, 30, 30), width=3)
    for i, lbl in enumerate(labels):
        yc = int(top + (i + 0.5) * ch)
        lb = draw.textbbox((0, 0), lbl, font=f_tick)
        draw.text((left - (lb[2] - lb[0]) - 16, yc - 13), lbl, font=f_tick, fill=(15, 15, 15))
        draw_rotated_text(img, (int(left + (i + 0.5) * cw), bottom + 65), lbl, f_tick, fill=(15, 15, 15), angle=32)

    cb_x0, cb_x1 = 1385, 1425
    for py in range(top, bottom):
        frac = 1.0 - (py - top) / float(bottom - top)
        draw.line([(cb_x0, py), (cb_x1, py)], fill=(int(246 - frac * 222), int(249 - frac * 171), int(253 - frac * 75)), width=1)
    draw.rectangle([cb_x0, top, cb_x1, bottom], outline=(40, 40, 40), width=2)
    for vp in [0, 25, 50, 75]:
        draw.text((cb_x1 + 12, int(bottom - (vp / 75.0) * (bottom - top)) - 12), f"{vp}%", font=f_tick, fill=(15, 15, 15))
    draw_rotated_text(img, (1515, int(top + (bottom - top) / 2)), "Row-Normalized Recall (%)", f_axis, fill=(15, 15, 15), angle=90)

    xlab = "Predicted IMD Category (Classes C0 to C6)"
    xb = draw.textbbox((0, 0), xlab, font=f_axis)
    draw.text((int(left + (right - left) / 2 - (xb[2] - xb[0]) / 2), H - 50), xlab, font=f_axis, fill=(10, 10, 10))
    draw_rotated_text(img, (48, int(top + (bottom - top) / 2)), "True Observed IMD Category (Classes C0 to C6)", f_axis, fill=(10, 10, 10), angle=90)
    img.save(OUT_DIR / "fig2_confusion_matrix.png", dpi=(300, 300))
    print("Saved fig2_confusion_matrix.png")


def make_fig3_gain_and_shap():
    """Fig. 3: Dual-panel Split Gain Importance & Exact 18-Feature TreeSHAP from shap_and_importance.json."""
    with open(MODEL_DIR / "shap_and_importance.json", "r", encoding="utf-8") as f:
        sdata = json.load(f)
    by_gain = [(r["feature"], r["xgb_gain_importance"]) for r in sdata["features_by_gain"]]
    by_shap = [(r["feature"], r["mean_abs_shap"]) for r in sdata["features_by_shap"]]

    W, H = 2200, 1080
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(FONT_BOLD, 28)
    f_tick = get_font(FONT_REG, 22)
    f_val = get_font(FONT_BOLD, 19)

    def _draw_panel(rows, x_left, x_right, max_x, title, xlab, fmt_str, col_fn):
        top, bottom = 75, 955
        pw, ph = x_right - x_left, bottom - top
        tb = draw.textbbox((0, 0), title, font=f_title)
        draw.text((int(x_left + pw / 2 - (tb[2] - tb[0]) / 2), 20), title, font=f_title, fill=(10, 10, 10))

        for step in range(6):
            v = step * (max_x / 5.0)
            x = int(x_left + (v / max_x) * pw)
            draw.line([(x, top), (x, bottom)], fill=(220, 226, 234), width=2)
            s = f"{v:.2f}" if max_x <= 1.0 else f"{v:.1f}"
            sb = draw.textbbox((0, 0), s, font=f_tick)
            draw.text((int(x - (sb[2] - sb[0]) / 2), bottom + 12), s, font=f_tick, fill=(15, 15, 15))
        draw.rectangle([x_left, top, x_right, bottom], outline=(40, 40, 40), width=3)

        rh = ph / len(rows)
        bh = int(rh * 0.62)
        for idx, (feat, val) in enumerate(rows):
            cy = top + (idx + 0.5) * rh
            y0, y1 = int(cy - bh / 2), int(cy + bh / 2)
            x1 = int(x_left + (val / max_x) * pw)
            draw.rectangle([x_left, y0, x1, y1], fill=col_fn(feat), outline=(30, 30, 30), width=1)
            fb = draw.textbbox((0, 0), feat, font=f_tick)
            draw.text((x_left - (fb[2] - fb[0]) - 12, int(cy - 11)), feat, font=f_tick, fill=(15, 15, 15))
            draw.text((x1 + 8, int(cy - 10)), fmt_str.format(val), font=f_val, fill=(15, 15, 15))
        xb = draw.textbbox((0, 0), xlab, font=f_title)
        draw.text((int(x_left + pw / 2 - (xb[2] - xb[0]) / 2), bottom + 58), xlab, font=f_title, fill=(10, 10, 10))

    def _color_feat(feat):
        if feat in ("humidity_pct", "temp_c", "wind_speed_kmh"):
            return (2, 132, 199)
        if feat in ("elevation", "cumulative_seasonal_rain"):
            return (5, 150, 105)
        return (100, 116, 139)

    _draw_panel(by_gain, 320, 1010, 0.50, "(a) XGBoost Split Gain Importance (Proportion)", "Split Gain Proportion (0.00 to 0.50)", "{:.4f}", _color_feat)
    _draw_panel(by_shap, 1380, 2090, 2.50, "(b) Exact TreeSHAP Magnitude (pred_contribs)", "Mean |SHAP Value| (Log-Odds Units)", "{:.3f}", _color_feat)

    # Shared compact legend at bottom-right inside panel b whitespace
    lx0, ly0, lx1, ly1 = 1620, 740, 2070, 910
    draw.rectangle([lx0, ly0, lx1, ly1], fill=(248, 250, 252), outline=(148, 163, 184), width=2)
    for k, (lc, lt) in enumerate([
        ((2, 132, 199), "Atmospheric (RH, Temp, Wind)"),
        ((5, 150, 105), "Elevation & Seasonal Rain"),
        ((100, 116, 139), "Lags, Coords & Calendar"),
    ]):
        ry = ly0 + 18 + k * 48
        draw.rectangle([lx0 + 16, ry + 4, lx0 + 40, ry + 26], fill=lc, outline=(30, 30, 30), width=1)
        draw.text((lx0 + 52, ry), lt, font=f_tick, fill=(15, 15, 15))

    img.save(OUT_DIR / "fig3_feature_importance_shap.png", dpi=(300, 300))
    print("Saved fig3_feature_importance_shap.png")


if __name__ == "__main__":
    make_fig1_common_ablation()
    make_fig2_confusion_matrix()
    make_fig3_gain_and_shap()
