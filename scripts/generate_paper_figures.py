from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = PROJECT_ROOT / "results" / "benchmark_v2"
FIG_DIR = RES_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "figure.dpi": 220,
})


def make_fig1_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 3.55))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, subtitle: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.6, color="#374151")

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", color: str = "#374151") -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.42", lw=1.45, color=color),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", va="bottom", fontsize=7.8, color=color, fontweight="bold")

    # Offline enrichment box at bottom left
    box(0.18, 0.20, 3.25, 0.95, "Предварительное обогащение", "Описания и примеры запросов (рус., англ.)\nоднократно при индексации, без утечки теста", "#FEF3C7", "#D97706")

    # Main online pipeline
    box(0.18, 2.18, 1.65, 1.15, "Запрос $q$", "Русский или англ.\nперефраз", "#EFF6FF", "#2563EB")
    box(2.22, 2.18, 2.48, 1.15, "Стадия 1: Первичный отбор", "Фильтруемое слияние рангов\n(BM25 и Qwen3-Embedding-4B)\n20 кандидатов", "#ECFDF5", "#059669")
    box(5.08, 2.18, 2.24, 1.15, "Стадия 2: Переранжирование", "Qwen3-Reranker-4B или\nJina-Reranker-v3\nоценки $p(t\\mid q)$", "#F5F3FF", "#7C3AED")
    box(7.70, 2.18, 2.68, 1.15, "Конформный порог $C_\\alpha(q)$", "Калибровка $\\hat{q}$ (уровень $1-\\alpha$)\nОтбор: $1 - p(t\\mid q) \\leq \\hat{q}$", "#FFF1F2", "#E11D48")

    # Two outputs on bottom right
    box(5.15, 0.20, 2.38, 0.95, "Ранний отказ ($k = 0$)", "$C_\\alpha(q) = \\varnothing$, ответ без схем\n(0 токенов описаний функций)", "#F3F4F6", "#4B5563")
    box(7.85, 0.20, 2.53, 0.95, "Вызов языковой модели", "Передача только $C_\\alpha(q)$ ($k=1..8$)\nВыбор функции и аргументов", "#DCFCE7", "#15803D")

    arrow(1.83, 2.75, 2.22, 2.75)
    arrow(4.70, 2.75, 5.08, 2.75, "20")
    arrow(7.32, 2.75, 7.70, 2.75, "$p_i$")
    arrow(3.35, 1.15, 3.45, 2.18, "", "#B45309")
    ax.text(3.56, 1.66, "индекс", ha="left", va="center", fontsize=7.9, color="#B45309", fontweight="bold")
    arrow(8.30, 2.18, 6.75, 1.15, "", "#4B5563")
    ax.text(7.22, 1.78, "$C_\\alpha = \\varnothing$", ha="right", va="center", fontsize=8.3, color="#4B5563", fontweight="bold")
    arrow(9.12, 2.18, 9.12, 1.15, "", "#15803D")
    ax.text(9.26, 1.68, "$C_\\alpha \\neq \\varnothing$", ha="left", va="center", fontsize=8.3, color="#15803D", fontweight="bold")

    ax.set_title("Двухстадийный конформный маршрутизатор инструментов для языкового агента", fontsize=10.8, fontweight="bold", pad=6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2_recall_comparison(out_path: Path) -> None:
    base_df = pd.read_csv(RES_DIR / "router_benchmark_summary.csv")
    sota_df = pd.read_csv(RES_DIR / "sota_router_benchmark_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.15))
    ks = [1, 2, 4, 8, 16]

    # Panel A: ru_n150 (cross-lingual + large catalog N=150)
    ax = axes[0]
    series_a = [
        ("BM25 (исходный)", base_df[(base_df["benchmark"] == "ru_n150") & (base_df["method"] == "bm25")], "--", "#6B7280", "s"),
        ("Наивное слияние рангов (исх.)", base_df[(base_df["benchmark"] == "ru_n150") & (base_df["method"] == "hybrid")], ":", "#DC2626", "x"),
        ("Фильтруемое слияние рангов (исх.)", sota_df[(sota_df["benchmark"] == "ru_n150") & (sota_df["catalog"] == "raw") & (sota_df["method"] == "bge_zg_hybrid")], "-.", "#EA580C", "^"),
        ("BGE-M3 (исходный)", base_df[(base_df["benchmark"] == "ru_n150") & (base_df["method"] == "semantic")], "-", "#2563EB", "o"),
        ("Qwen3-Reranker-4B (исходный)", sota_df[(sota_df["benchmark"] == "ru_n150") & (sota_df["catalog"] == "raw") & (sota_df["method"] == "qwen3_rerank")], "-", "#7C3AED", "D"),
        ("Qwen3-Reranker-4B (обогащ.)", sota_df[(sota_df["benchmark"] == "ru_n150") & (sota_df["catalog"] == "enriched_bi") & (sota_df["method"] == "qwen3_rerank")], "-", "#059669", "o"),
    ]
    for label, sub, ls, col, mk in series_a:
        sub = sub.sort_values("k")
        if not sub.empty:
            ax.plot(sub["k"], sub["recall"] * 100, linestyle=ls, color=col, marker=mk, linewidth=1.85, markersize=5.2, label=label)
    ax.set_title("А. Межъязыковая подвыборка (русские запросы, N = 150)")
    ax.set_xlabel("Размер короткого списка k")
    ax.set_ylabel("Полнота отбора на k позициях, %")
    ax.set_xticks(ks)
    ax.set_ylim(10, 104)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, fontsize=7.6)

    # Panel B: hard_n30 (Hard Negatives N=30)
    ax = axes[1]
    series_b = [
        ("BM25 (исходный)", base_df[(base_df["benchmark"] == "hard_n30") & (base_df["method"] == "bm25")], "--", "#6B7280", "s"),
        ("BGE-M3 (исходный)", base_df[(base_df["benchmark"] == "hard_n30") & (base_df["method"] == "semantic")], ":", "#2563EB", "o"),
        ("BGE-Reranker-v2-m3 (обогащ.)", sota_df[(sota_df["benchmark"] == "hard_n30") & (sota_df["catalog"] == "enriched_bi") & (sota_df["method"] == "bge_zg_rerank")], "-.", "#EA580C", "^"),
        ("Jina-Reranker-v3 (списочный, обогащ.)", sota_df[(sota_df["benchmark"] == "hard_n30") & (sota_df["catalog"] == "enriched_bi") & (sota_df["method"] == "jina_v3_listwise")], "-", "#DB2777", "P"),
        ("Qwen3-Reranker-4B (обогащ.)", sota_df[(sota_df["benchmark"] == "hard_n30") & (sota_df["catalog"] == "enriched_bi") & (sota_df["method"] == "qwen3_rerank")], "-", "#059669", "D"),
    ]
    for label, sub, ls, col, mk in series_b:
        sub = sub.sort_values("k")
        if not sub.empty:
            ax.plot(sub["k"], sub["recall"] * 100, linestyle=ls, color=col, marker=mk, linewidth=1.85, markersize=5.2, label=label)
    ax.set_title("Б. Семантически близкие отвлекающие функции (N = 30)")
    ax.set_xlabel("Размер короткого списка k")
    ax.set_ylabel("Полнота отбора на k позициях, %")
    ax.set_xticks(ks)
    ax.set_ylim(60, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, fontsize=7.6)

    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig3_conformal(out_path: Path) -> None:
    df = pd.read_csv(RES_DIR / "conformal_risk_coverage.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.10))

    configs = [
        ("Близкие функции, англ. (N = 30)", "hard_n30", "#2563EB", "o"),
        ("Близкие функции, рус. (N = 30)", "ru_hard_n30", "#7C3AED", "s"),
        ("Крупный каталог, рус. (N = 150)", "ru_n150", "#059669", "D"),
    ]

    # Panel A: Target coverage vs Empirical test recall
    ax = axes[0]
    h_guar, = ax.plot([75, 96], [75, 96], linestyle="--", color="#9CA3AF", linewidth=1.4, label="Гарантия покрытия (факт. = 1 − α, панель А)")
    cfg_handles = []
    for label, bname, col, mk in configs:
        sub = df[(df["benchmark"] == bname) & (df["catalog"] == "enriched_bi") & (df["router"] == "qwen3_rerank")].sort_values("target_coverage")
        if not sub.empty:
            h, = ax.plot(sub["target_coverage"] * 100, sub["empirical_recall"] * 100, color=col, marker=mk, linewidth=2.0, label=label)
            cfg_handles.append(h)
    ax.set_title("А. Конформная калибровка: целевое и фактическое покрытие", fontsize=10.0)
    ax.set_xlabel("Целевой уровень покрытия (1 − α), %")
    ax.set_ylabel("Фактическая полнота на тесте, %")
    ax.set_xlim(74, 96.5)
    ax.set_ylim(78, 101)
    ax.grid(True, alpha=0.3)

    # Panel B: Avg k and Abstention F1 vs (1 - alpha) — full unclipped y-range, zero legend overlap!
    ax = axes[1]
    ax2 = ax.twinx()
    for label, bname, col, mk in configs:
        sub = df[(df["benchmark"] == bname) & (df["catalog"] == "enriched_bi") & (df["router"] == "qwen3_rerank")].sort_values("target_coverage")
        if not sub.empty:
            ax.plot(sub["target_coverage"] * 100, sub["avg_k"], color=col, marker=mk, linewidth=2.0)
            ax2.plot(sub["target_coverage"] * 100, sub["abstention_f1"] * 100, color=col, linestyle=":", marker=mk, markersize=4.5, alpha=0.85)
    h_fix = ax.axhline(4.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Фиксированный список (k = 4, панель Б)")
    h_dot = plt.Line2D([0], [0], color="#374151", linestyle=":", linewidth=1.8, label="Пунктир на панели Б: F-мера раннего отказа")
    ax.set_title("Б. Размер списка (сплошные) и F-мера отказа (пунктир)", fontsize=10.0)
    ax.set_xlabel("Целевой уровень покрытия (1 − α), %")
    ax.set_ylabel("Среднее число инструментов (k)")
    ax2.set_ylabel("F-мера раннего отказа, %")
    ax.set_ylim(0.5, 9.0)
    ax2.set_ylim(0, 95)
    ax.grid(True, alpha=0.3)

    handles = cfg_handles + [h_guar, h_fix, h_dot]
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=7.8)

    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2.2)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig4_pareto_e2e(out_path: Path) -> None:
    e2e_dir = RES_DIR / "e2e"
    tags = [
        ("Близкие функции, англ. (N = 30)", "hard_n30"),
        ("Близкие функции, рус. (N = 30)", "ru_hard_n30"),
        ("Крупный каталог, рус. (N = 150)", "ru_n150"),
    ]
    present = [(title, tag, e2e_dir / f"e2e_summary_{tag}.csv") for title, tag in tags if (e2e_dir / f"e2e_summary_{tag}.csv").exists()]
    if not present:
        print("No E2E summaries found yet; skipping fig4.")
        return

    fig, axes = plt.subplots(1, len(present), figsize=(4.2 * len(present), 3.7), sharey=True)
    if len(present) == 1:
        axes = [axes]

    style_map = {
        "all_tools": ("Полный каталог", "#374151", "s"),
        "raw|bm25:4": ("BM25 исходный (k = 4)", "#DC2626", "X"),
        "enriched_bi|bm25:4": ("BM25 обогащённый (k = 4)", "#EA580C", "^"),
        "enriched_bi|qwen3_rerank:4": ("Qwen3-Reranker-4B (k = 4)", "#2563EB", "o"),
        "enriched_bi|jina_v3_listwise:4": ("Jina-Reranker-v3 (k = 4)", "#DB2777", "P"),
        "enriched_bi__qwen3_rerank__conformal:8:adaptive": ("Конформный отбор (α = 0,10)", "#059669", "*"),
    }

    for ax, (title, tag, csv_path) in zip(axes, present):
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            spec = str(row["spec"])
            label, col, mk = style_map.get(spec, (spec, "#6B7280", "o"))
            ms = 13 if mk == "*" else 7.8
            x = float(row["avg_api_prompt_tokens"])
            y = float(row["accuracy"]) * 100
            ax.scatter([x], [y], color=col, marker=mk, s=ms**2, label=label, zorder=4)
            use_arrow = False
            if spec == "enriched_bi__qwen3_rerank__conformal:8:adaptive":
                offset = (4, 11)
            elif spec == "enriched_bi|jina_v3_listwise:4":
                offset = (36, 13)
                use_arrow = True
            elif spec == "enriched_bi|qwen3_rerank:4":
                if tag == "hard_n30":
                    offset = (52, -3)
                    use_arrow = True
                else:
                    offset = (38, -14)
            elif spec == "enriched_bi|bm25:4":
                if tag == "hard_n30":
                    offset = (-36, -24)
                    use_arrow = True
                elif tag == "ru_n150":
                    offset = (-12, -25)
                else:
                    offset = (-30, -22)
            elif spec == "raw|bm25:4":
                if tag == "hard_n30":
                    offset = (28, -32)
                    use_arrow = True
                else:
                    offset = (0, 11)
            else:
                offset = (-10, -26)
            y_str = f"{y:.1f}".replace(".", ",")
            kw = dict(arrowprops=dict(arrowstyle="-", lw=0.65, color=col, alpha=0.55)) if use_arrow else {}
            ax.annotate(
                f"{y_str}%\n({int(round(x))} т.)",
                (x, y),
                textcoords="offset points",
                xytext=offset,
                ha="center",
                fontsize=7.3,
                color=col,
                fontweight="bold",
                **kw,
            )
        ax.set_xscale("log")
        ax.set_xlim(380, 12000 if tag != "ru_n150" else 65000)
        ax.set_title(title, fontsize=10.0)
        ax.set_xlabel("Средние входные токены модели (лог. шкала)")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_ylim(28, 94)

    axes[0].set_ylabel("Итоговая точность решений, %")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), frameon=True)
    fig.suptitle("Парето-фронт: итоговая точность языковой модели и средние входные токены", fontsize=10.8, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_architecture(FIG_DIR / "fig1_pipeline_arch.png")
    make_fig2_recall_comparison(FIG_DIR / "fig2_recall_comparison.png")
    make_fig3_conformal(FIG_DIR / "fig3_conformal_risk_coverage.png")
    make_fig4_pareto_e2e(FIG_DIR / "fig4_pareto_e2e_tokens.png")
    print("Generated figures in", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
