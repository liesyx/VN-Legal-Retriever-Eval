"""Biểu đồ + báo cáo HTML cho thí nghiệm viết lại câu hỏi (kaggle/legal_rag_rewrite.ipynb).

Mỗi hàm vẽ một hình PNG và trả về đường dẫn. Màu theo biến thể là cố định (không đổi khi bớt biến thể), một trục y
mỗi hình, nhãn chữ màu xám đậm, lưới nhạt. report_html gộp hình + bảng vào một file HTML tự chứa (ảnh base64).
"""
from __future__ import annotations

import base64
import html
from pathlib import Path

import numpy as np

LABEL = {"original": "Câu gốc", "qwen_base": "Qwen gốc (chưa fine-tune)", "qwen_ft": "Qwen fine-tune (LoRA)",
         "api": "API, prompt n8n", "editor_title": "Tiêu đề biên tập viên (trần)"}
COLOR = {"original": "#257de0", "qwen_base": "#f47230", "qwen_ft": "#00b894", "api": "#f2a600", "editor_title": "#ee7fac"}
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
POS, NEG, MID = "#257de0", "#f47230", "#cfcfcf"          # cặp phân kỳ: tăng / giảm / không đổi
DEPTH_NAME = lambda d: "Hybrid (production)" if not d else f"Hybrid + rerank {d}"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 13,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "font.size": 11, "legend.frameon": False,
        "legend.labelcolor": INK2, "lines.linewidth": 2})
    return plt


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def plot_loss(log_history: list[dict], path, title="Loss khi fine-tune") -> Path:
    """log_history của transformers Trainer: loss theo bước (train) + eval_loss mỗi epoch."""
    plt = _plt()
    tr = [(h["step"], h["loss"]) for h in log_history if "loss" in h and "step" in h]
    ev = [(h["step"], h["eval_loss"], h.get("epoch")) for h in log_history if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(8, 4))
    if tr:
        ax.plot(*zip(*tr), color=COLOR["original"], label="train (mỗi 20 bước)")
    if ev:
        s, v, e = zip(*ev)
        ax.plot(s, v, color=COLOR["qwen_base"], marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
                label="validation (cuối mỗi epoch)")
        for x, y, ep in ev:
            ax.annotate(f"epoch {ep:.0f}: {y:.3f}", (x, y), textcoords="offset points", xytext=(0, -18),
                        ha="center", color=INK2, fontsize=9)
    ax.set(title=title, xlabel="bước huấn luyện", ylabel="loss (cross-entropy trên phần tiêu đề)")
    ax.legend(loc="upper right")
    return _save(fig, path)


def plot_dev_checkpoints(dev_pick, refs: dict, path, metric="ndcg_at_10_dev") -> Path:
    """dev_pick: DataFrame (source, ndcg_at_10_dev) của từng checkpoint; refs: {biến thể: nDCG dev} để so (đường ngang)."""
    plt = _plt()
    ck = dev_pick[dev_pick.adapter != "-"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = np.arange(len(ck))
    ax.plot(xs, ck[metric], color=COLOR["qwen_ft"], marker="o", markersize=9, markeredgecolor=SURFACE, markeredgewidth=2,
            label=LABEL["qwen_ft"])
    best = int(ck[metric].idxmax())
    ax.annotate(f"chọn: {ck[metric][best]:.4f}", (best, ck[metric][best]), textcoords="offset points", xytext=(10, 0),
                ha="left", va="center", color=INK, fontsize=10, fontweight="bold")
    vals = list(ck[metric]) + [v for v in refs.values() if v is not None]
    pad = (max(vals) - min(vals)) * 0.15 or 0.01
    ax.set_ylim(min(vals) - pad, max(vals) + pad)
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.06  # ~ một dòng chữ cỡ 9 trên trục cao 4 inch
    placed = []  # đẩy nhãn ra xa nhau khi hai đường ngang quá gần
    for k, v in sorted(((k, v) for k, v in refs.items() if v is not None), key=lambda kv: kv[1]):
        ax.axhline(v, color=COLOR[k], linewidth=1.5, linestyle=(0, (4, 3)))
        y = max(v, placed[-1] + gap) if placed else v
        placed.append(y)
        ax.text(len(ck) - 0.5, y, f" {LABEL[k]} {v:.4f}", va="center", ha="left", color=INK2, fontsize=9)
    ax.set_xticks(xs, [f"epoch {i + 1}" for i in xs])
    ax.set_xlim(-0.5, len(ck) - 0.5)
    ax.set(title="Chọn checkpoint trên DEV (nDCG@10 của bộ tìm, hybrid)", ylabel="nDCG@10 (dev)")
    return _save(fig, path)


def plot_ndcg_ci(res, path, metric="ndcg_at_10") -> Path:
    """res: DataFrame (variant, depth, ndcg_at_10, ndcg_at_10_ci_low, ndcg_at_10_ci_high). Mỗi cấu hình một ô."""
    plt = _plt()
    depths = sorted(res.depth.unique())
    variants = [v for v in LABEL if v in set(res.variant)]
    fig, axes = plt.subplots(1, len(depths), figsize=(6.2 * len(depths), 0.62 * len(variants) + 1.6), sharex=True, squeeze=False)
    hi = float(res[f"{metric}_ci_high"].max())
    for ax, d in zip(axes[0], depths):
        r = res[res.depth == d].set_index("variant")
        ys = np.arange(len(variants))[::-1]
        for y, v in zip(ys, variants):
            m, lo, up = r.loc[v, metric], r.loc[v, f"{metric}_ci_low"], r.loc[v, f"{metric}_ci_high"]
            ax.barh(y, m, height=0.56, color=COLOR[v], edgecolor=SURFACE, linewidth=2)
            ax.plot([lo, up], [y, y], color=INK, linewidth=1.5)
            ax.plot([lo, lo], [y - 0.12, y + 0.12], color=INK, linewidth=1.5)
            ax.plot([up, up], [y - 0.12, y + 0.12], color=INK, linewidth=1.5)
            ax.text(up + hi * 0.015, y, f"{m:.3f}", va="center", color=INK, fontsize=10)
        ax.set_yticks(ys, [LABEL[v] for v in variants])
        ax.set_xlim(0, hi * 1.15)
        ax.grid(axis="y", visible=False)
        ax.set(title=DEPTH_NAME(d), xlabel="nDCG@10 trên TEST (thanh đen: khoảng tin cậy 95%)")
    for ax in axes[0][1:]:
        ax.tick_params(labelleft=False)
    return _save(fig, path)


def plot_diffs(cmp, path) -> Path:
    """cmp: bảng rewrite.compare (+ cột depth). Mỗi dòng: chênh lệch A − B, khoảng tin cậy 95%, ghi rõ có ý nghĩa hay không."""
    plt = _plt()
    c = cmp.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(c) + 1.4))
    ys = np.arange(len(c))[::-1]
    span = max(abs(c.ci_low.min()), abs(c.ci_high.max()), 0.01)
    for y, r in zip(ys, c.itertuples()):
        col = POS if r.diff > 0 else NEG
        ax.plot([r.ci_low, r.ci_high], [y, y], color=col, linewidth=2.5, solid_capstyle="round")
        ax.plot(r.diff, y, "o", markersize=9, color=col, markeredgecolor=SURFACE, markeredgewidth=2)
        tag = "có ý nghĩa" if r.significant else "không có ý nghĩa"
        ax.text(span * 1.08, y, f"{r.diff:+.4f}  ·  p(Holm) {r.p_holm:.3f}  ·  {tag}", va="center", color=INK2, fontsize=9)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(ys, [f"{LABEL[r.a].split(' (')[0]} − {LABEL[r.b].split(' (')[0]} · {DEPTH_NAME(r.depth).split(' (')[0]}"
                       for r in c.itertuples()])
    ax.set_xlim(-span * 1.05, span * 1.05)
    ax.grid(axis="y", visible=False)
    ax.set(title="Chênh lệch nDCG@10 trên TEST (A − B, ghép cặp từng câu)",
           xlabel="chênh lệch nDCG@10 (chấm: trung bình; vạch: khoảng tin cậy 95% bootstrap)")
    return _save(fig, path)


def plot_hitk(res, path, ks=(1, 3, 5, 10)) -> Path:
    """Tỉ lệ có ít nhất một Điều đúng trong top-k, mỗi cấu hình một ô."""
    plt = _plt()
    depths = sorted(res.depth.unique())
    variants = [v for v in LABEL if v in set(res.variant)]
    fig, axes = plt.subplots(1, len(depths), figsize=(6 * len(depths), 4.2), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], depths):
        r = res[res.depth == d].set_index("variant")
        for v in variants:
            ys = [r.loc[v, f"hit_at_{k}"] for k in ks]
            ax.plot(ks, ys, color=COLOR[v], marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=LABEL[v])
        ax.set_xticks(ks)
        ax.set(title=DEPTH_NAME(d), xlabel="k (số Điều đầu danh sách)")
    axes[0][0].set_ylabel("Hit@k trên TEST")
    axes[0][-1].legend(loc="lower right", fontsize=9)
    return _save(fig, path)


def plot_domains(rows_a: list[dict], rows_b: list[dict], path, a="qwen_ft", b="original", min_n=10, top=14) -> Path:
    """Chênh lệch nDCG@10 (a − b) theo lĩnh vực (chỉ lĩnh vực có >= min_n câu)."""
    plt = _plt()
    vb = {r["item_id"]: r["ndcg@10"] for r in rows_b}
    by = {}
    for r in rows_a:
        if r["item_id"] in vb:
            by.setdefault(r["lv_name"] or "khác", []).append(r["ndcg@10"] - vb[r["item_id"]])
    items = sorted(((k, float(np.mean(v)), len(v)) for k, v in by.items() if len(v) >= min_n), key=lambda x: -x[2])[:top]
    items.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(9, 0.42 * max(len(items), 1) + 1.5))
    if not items:
        ax.text(0.5, 0.5, f"không lĩnh vực nào có ≥ {min_n} câu", ha="center", va="center", color=INK2, transform=ax.transAxes)
    span = max([abs(m) for _, m, _ in items] + [0.01])
    for y, (k, m, n) in enumerate(items):
        ax.barh(y, m, height=0.6, color=POS if m > 1e-9 else NEG if m < -1e-9 else MID, edgecolor=SURFACE, linewidth=2)
        ax.text(m + (span * 0.03 if m >= 0 else -span * 0.03), y, f"{m:+.3f} (n={n})", va="center",
                ha="left" if m >= 0 else "right", color=INK2, fontsize=9)
    ax.set_yticks(range(len(items)), [k[:42] for k, _, _ in items])
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_xlim(-span * 1.45, span * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set(title=f"{LABEL[a]} − {LABEL[b]} theo lĩnh vực (hybrid, TEST)", xlabel="chênh lệch nDCG@10 trung bình")
    return _save(fig, path)


def plot_latency(stats: dict, path) -> Path:
    """Độ trễ viết lại một câu (giây, p50 và p95) theo nguồn. Không vẽ tiêu đề biên tập viên (không tốn gì)."""
    plt = _plt()
    srcs = [s for s in ("qwen_base", "qwen_ft", "api") if s in stats and stats[s]]
    fig, ax = plt.subplots(figsize=(8, 0.8 * max(len(srcs), 1) + 1.5))
    ys = np.arange(len(srcs))[::-1]
    top = 0.0
    for y, s in zip(ys, srcs):
        st = stats[s]
        p50 = (st.get("latency_b1") or {}).get("p50_s", st.get("latency_p50_s", 0))
        p95 = (st.get("latency_b1") or {}).get("p95_s", st.get("latency_p95_s", 0))
        ax.barh(y, p50, height=0.55, color=COLOR[s], edgecolor=SURFACE, linewidth=2)
        ax.plot([p50, p95], [y, y], color=INK, linewidth=1.5)
        ax.plot([p95, p95], [y - 0.12, y + 0.12], color=INK, linewidth=1.5)
        ax.text(p95, y, f"  p50 {p50:.2f}s · p95 {p95:.2f}s", va="center", color=INK2, fontsize=9)
        top = max(top, p95)
    ax.set_yticks(ys, [LABEL[s] for s in srcs])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, top * 1.45 or 1)
    ax.set(title="Thời gian viết lại một câu hỏi", xlabel="giây / câu (thanh: p50; vạch đến p95)")
    return _save(fig, path)


def _table(df, floatfmt="{:.4f}") -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(
        f"<td>{html.escape(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v))}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def report_html(title: str, intro: str, sections: list[tuple]) -> str:
    """sections: [(tiêu đề, đoạn giải thích, ảnh PNG | DataFrame | None)] -> một trang HTML tự chứa."""
    parts = []
    for h, text, obj in sections:
        parts.append(f"<h2>{html.escape(h)}</h2>")
        if text:
            parts.append(f"<p>{html.escape(text)}</p>")
        if obj is None:
            continue
        if isinstance(obj, (str, Path)) and str(obj).endswith(".png"):
            b64 = base64.b64encode(Path(obj).read_bytes()).decode()
            parts.append(f'<img alt="{html.escape(h)}" src="data:image/png;base64,{b64}">')
        else:
            parts.append(_table(obj))
    css = ("body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#191919}"
           "h1{font-size:26px}h2{font-size:19px;margin-top:36px}p{color:#444;line-height:1.5}img{max-width:100%}"
           "table{border-collapse:collapse;font-size:13px;margin:8px 0}td,th{border-bottom:1px solid #e6e6e6;padding:5px 10px;"
           "text-align:left}th{color:#666;font-weight:600}")
    return (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{css}</style>'
            f"</head><body><h1>{html.escape(title)}</h1><p>{html.escape(intro)}</p>{''.join(parts)}</body></html>")
