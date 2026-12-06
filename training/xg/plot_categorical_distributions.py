"""Rozkład cech kategorycznych w końcowym zbiorze wejściowym modelu xG.

Rysuje po jednym poziomym wykresie słupkowym dla każdej cechy
kategorycznej z shots_model_input.csv (liczba strzałów na kategorię,
z udziałem procentowym przy końcu słupka).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SHOTS_PATH = Path("data/processed/shots_model_input.csv")
OUTPUT_DIR = Path("data/processed/figures")

CATEGORICAL_COLUMNS = [
    "shot_body_part",
    "shot_type",
    "shot_technique",
    "play_pattern",
]

BAR_COLOR = "#257de0"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e7e7e7"


def format_count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def format_share(share: float) -> str:
    if share < 0.1:
        return "<0,1%"
    return f"{share:.1f}".replace(".", ",") + "%"


def plot_column(ax, counts: pd.Series, total: int, column: str) -> None:
    counts = counts.sort_values(ascending=True)
    positions = range(len(counts))

    ax.barh(positions, counts.values, height=0.6, color=BAR_COLOR, zorder=2)

    ax.set_yticks(list(positions))
    ax.set_yticklabels(counts.index, color=TEXT_PRIMARY, fontsize=9)
    ax.set_title(column, family="monospace", fontsize=10,
                 color=TEXT_PRIMARY, loc="left")

    max_count = counts.max()
    for position, count in zip(positions, counts.values):
        label = f"{format_count(count)} ({format_share(100 * count / total)})"
        ax.text(count + max_count * 0.015, position, label,
                va="center", ha="left", fontsize=8, color=TEXT_SECONDARY)

    # Miejsce na etykiety przy najdłuższym słupku.
    ax.set_xlim(0, max_count * 1.38)
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: format_count(int(value)))
    )
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)


def main() -> None:
    shots = pd.read_csv(SHOTS_PATH)
    total = len(shots)

    figure, axes = plt.subplots(
        2, 2, figsize=(11, 7.5),
        gridspec_kw={"height_ratios": [1, 2.1]},
    )

    for ax, column in zip(axes.flat, CATEGORICAL_COLUMNS):
        plot_column(ax, shots[column].value_counts(), total, column)

    for ax in axes[1]:
        ax.set_xlabel("Liczba strzałów", color=TEXT_SECONDARY, fontsize=9)

    figure.tight_layout(h_pad=2.0, w_pad=3.0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = OUTPUT_DIR / f"categorical_distributions.{extension}"
        figure.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Zapisano: {path}")

    summary = build_goal_summary(shots)
    summary_path = OUTPUT_DIR / "categorical_goal_rates.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Zapisano: {summary_path}")

    print(f"Liczba strzałów: {total}")


def distance_to_goal_m(shots: pd.DataFrame) -> pd.Series:
    """Odległość od środka bramki w metrach.

    To samo liniowe odwzorowanie co w api/app/services/coordinate_transform.py:
    boisko StatsBomb 120 x 80 jednostek -> 105 x 68 m. Skale osi są różne
    (0,875 i 0,85 m na jednostkę), więc odległość trzeba policzyć dla każdego
    strzału osobno, a nie przeskalować gotową medianę.
    """
    dx = (120.0 - shots["x"]) * (105.0 / 120.0)
    dy = (40.0 - shots["y"]) * (68.0 / 80.0)
    return (dx ** 2 + dy ** 2) ** 0.5


def build_goal_summary(shots: pd.DataFrame) -> pd.DataFrame:
    """Liczba strzałów, bramek i skuteczność dla każdej kategorii."""
    shots = shots.assign(distance_to_goal_m=distance_to_goal_m(shots))
    total = len(shots)
    rows = []
    for column in CATEGORICAL_COLUMNS:
        grouped = (
            shots.groupby(column)
            .agg(
                shots=("is_goal", "size"),
                goals=("is_goal", "sum"),
                median_distance_to_goal=("distance_to_goal", "median"),
                median_distance_to_goal_m=("distance_to_goal_m", "median"),
            )
            .sort_values("shots", ascending=False)
            .reset_index()
            .rename(columns={column: "category"})
        )
        grouped.insert(0, "feature", column)
        grouped["share_of_shots"] = grouped["shots"] / total
        grouped["goal_rate"] = grouped["goals"] / grouped["shots"]
        rows.append(grouped)

    summary = pd.concat(rows, ignore_index=True)
    return summary[[
        "feature", "category", "shots", "share_of_shots",
        "goals", "goal_rate", "median_distance_to_goal",
        "median_distance_to_goal_m",
    ]].round({"share_of_shots": 4, "goal_rate": 4,
              "median_distance_to_goal": 1,
              "median_distance_to_goal_m": 1})


if __name__ == "__main__":
    main()
