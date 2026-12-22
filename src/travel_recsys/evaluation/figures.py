import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from travel_recsys.config import REPORTS, ROOT
from travel_recsys.models.content_based import GENERALITY_WEIGHT, load_city_data

FIGURES = ROOT / "docs" / "figures"
DPI = 200
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
BLUE = "#257de0"
ORANGE = "#f47230"
OTHER = "#c8c8c8"
LABEL_BACKGROUND = {"facecolor": "white", "edgecolor": "none", "pad": 2}
LATIN_AMERICA = {
    "MX", "GT", "HN", "SV", "NI", "CR", "PA", "CU", "DO", "PR",
    "CO", "VE", "EC", "PE", "BO", "CL", "AR", "UY", "PY", "BR",
}
IBERIA = {"ES", "PT"}
REGION_STYLES = [
    ("Rest of the world", OTHER, 10),
    ("Latin America", BLUE, 16),
    ("Spain and Portugal", ORANGE, 22),
]


def style(ax):
    """Recessive axes: no top or right border, light grey lines, muted tick labels."""
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def add_title(ax, title, subtitle):
    """Bold title with a one-line explanation underneath, aligned left."""
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED)


def tradeoff_figure(generality):
    """Coverage against relevance for each generality weight, over all quiz lists."""
    quiz = generality[generality["group"] == "quiz"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(quiz["distinct_cities"], quiz["mean_match"], color=BLUE, linewidth=2, zorder=2)
    ax.scatter(
        quiz["distinct_cities"], quiz["mean_match"],
        s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3,
    )
    for _, row in quiz.iterrows():
        chosen = row["generality_weight"] == GENERALITY_WEIGHT
        ax.annotate(
            f"λ = {row['generality_weight']:g}" + ("  (chosen)" if chosen else ""),
            (row["distinct_cities"], row["mean_match"]),
            xytext=(8, 6), textcoords="offset points", fontsize=9,
            color=TEXT if chosen else MUTED, fontweight="bold" if chosen else "normal",
        )
    margin = 0.03
    ax.set_xlim(quiz["distinct_cities"].min() - 35, quiz["distinct_cities"].max() + 50)
    ax.set_ylim(quiz["mean_match"].min() - margin, quiz["mean_match"].max() + margin)
    ax.set_xlabel("Distinct cities recommended across all quiz answers")
    ax.set_ylabel("Average activity match")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    add_title(ax, "More variety costs little relevance, up to λ = 0.5",
              "Each point is one value of the generality weight λ, over 128 quiz lists")
    fig.tight_layout()
    return fig


def auc_figure(accuracy):
    """AUC of each activity label against the hand labels, with random as reference."""
    labels = accuracy[accuracy["label"] != "all"].sort_values("auc")
    overall = accuracy.loc[accuracy["label"] == "all", "auc"].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(labels["label"], labels["auc"], height=0.62, color=BLUE, zorder=2)
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.text(
        0.5, len(labels) - 0.35, "random", fontsize=8.5, color=MUTED,
        ha="center", va="bottom", zorder=4, bbox=LABEL_BACKGROUND,
    )
    for y, value in enumerate(labels["auc"]):
        ax.text(
            value + 0.012, y, f"{value:.2f}", va="center", fontsize=8.5, color=TEXT,
            zorder=4, bbox=LABEL_BACKGROUND,
        )
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.6, len(labels) + 0.2)
    ax.set_xlabel("AUC against hand labels")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT, labelsize=9.5)
    add_title(ax, "Tags rank concrete features well, template topics barely",
              f"Probability that a city labelled 1 outranks one labelled 0 (36 cities, average {overall:.2f})")
    fig.tight_layout()
    return fig


def embedding_figure(cities, embeddings):
    """Two-dimensional t-SNE map of the city embeddings, highlighting Spanish- and Portuguese-speaking cities."""
    coords = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(embeddings)
    region = np.select(
        [cities["country_code"].isin(LATIN_AMERICA), cities["country_code"].isin(IBERIA)],
        ["Latin America", "Spain and Portugal"],
        default="Rest of the world",
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, color, size in REGION_STYLES:
        mask = region == name
        ax.scatter(
            coords[mask, 0], coords[mask, 1], s=size, color=color,
            edgecolor="white", linewidth=0.4, label=f"{name} ({mask.sum()})",
        )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False, fontsize=9, markerscale=1.6)
    for text in legend.get_texts():
        text.set_color(TEXT)
    add_title(ax, "Spanish and Portuguese cities sit with Latin America, not with Europe",
              f"t-SNE map of {len(cities):,} city embeddings; distances between groups are not meaningful")
    fig.tight_layout()
    return fig


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    cities, embeddings = load_city_data()
    figures = {
        "tuning_tradeoff.png": tradeoff_figure(pd.read_csv(REPORTS / "tuning_generality.csv")),
        "tag_auc.png": auc_figure(pd.read_csv(REPORTS / "gold_tag_accuracy.csv")),
        "embedding_map.png": embedding_figure(cities, embeddings),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / name, dpi=DPI)
        plt.close(fig)
        print(f"saved {FIGURES / name}")


if __name__ == "__main__":
    main()
