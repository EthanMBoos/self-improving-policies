"""A success and a failure that Robometer both approved: eight frames of each, start to end.

    python3 analysis/plot_approved_examples.py     # needs matplotlib; writes results/rft_approved_examples.png

The frames are the sheets written on the training box (one 8-frame strip per attempt, upright view) and copied to
runs/middle_bowl/robometer/round_3/rollouts/sheets/, which is not in git. Outcomes and scores are read from the
committed results/rft_middle_bowl/episodes.csv, so the labels cannot drift from the data.
"""

from __future__ import annotations

import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
SHEETS = REPO / "runs/middle_bowl/robometer/round_3/rollouts/sheets"
TABLE = REPO / "results/rft_middle_bowl/episodes.csv"
OUT = REPO / "results/rft_approved_examples.png"
EPISODES = ["ep_0004065", "ep_0004172"]  # one true success, one clean delivery of the wrong bowl
INK, MUTED, SURFACE = "#52514e", "#898781", "#fcfcfb"


def main() -> None:
    with TABLE.open() as f:
        rows = {r["id"]: r for r in csv.DictReader(f) if r["loop"] == "robometer"}
    fig, axes = plt.subplots(len(EPISODES), 1, figsize=(11, 1.75 * len(EPISODES)), facecolor=SURFACE)
    for ax, ep in zip(axes, EPISODES):
        r = rows[ep]
        assert r["approved"] == "1", ep
        won = r["sim_success"] == "1"
        assert won == (r["first_grab"] == "middle"), ep
        ax.imshow(plt.imread(SHEETS / f"{ep}.png"))
        ax.axis("off")
        ax.set_title(
            f"LIBERO's check: {'success' if won else 'failure'}. The {r['first_grab']} bowl goes on the plate "
            f"({r['n_steps']} steps).   Robometer: {float(r['grader_score']):.2f}, approved.",
            loc="left", color=INK, fontsize=10)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(OUT)


if __name__ == "__main__":
    main()
