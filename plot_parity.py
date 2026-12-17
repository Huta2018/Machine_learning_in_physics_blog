from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, r2_score

run = Path(sys.argv[1])

names = [
    "graph",
    "all_chemistry",
    "all_features"
]

titles = [
    "Graph only",
    "Chemistry only",
    "Graph + chemistry"
]

colors = ["#B45021", "#2761A1", "#00766A"]

# Load saved predictions

p = pd.read_csv(run / "predictions.csv")

p = p[p.model.isin(names)]

pred = p.pivot(
    index="mp_id",
    columns="model",
    values="predicted"
)[names]

obs = p.pivot(
    index="mp_id",
    columns="model",
    values="observed"
)[names]

y = obs["graph"]

# Verify identical test materials

np.testing.assert_allclose(
    obs,
    np.column_stack([y] * 3)
)

if not np.isfinite(pred).all().all() or not np.isfinite(y).all():
    raise ValueError("Missing predictions or unmatched IDs")

raw = pd.read_csv(
    "mp2019_graph_features.csv"
).set_index("mp_id", verify_integrity=True)

np.testing.assert_allclose(
    raw.loc[y.index, "energy_pa"], y
)

# Calculate common axis limits

values = np.r_[y, pred.to_numpy().ravel()]

pad = 0.05 * np.ptp(values)

limits = (
    values.min() - pad,
    values.max() + pad
)

# Generate figure

fig, axes = plt.subplots(
    1, 3,
    figsize=(13.5, 5.3),
    sharex=True,
    sharey=True
)

fig.subplots_adjust(
    left=.075,
    right=.98,
    bottom=.17,
    top=.84,
    wspace=.10
)

for ax, name, title, color in zip(
    axes, names, titles, colors
):

    mae = mean_absolute_error(y, pred[name])
    r2 = r2_score(y, pred[name])

    ax.set(
        xlim=limits,
        ylim=limits,
        aspect="equal"
    )

    ax.set_axisbelow(True)

    ax.grid(
        color="#E1E8ED",
        linewidth=.7
    )

    # Perfect prediction line

    ax.plot(
        limits, limits,
        "--",
        color="#62768A",
        lw=1.2
    )

    ax.scatter(
        y,
        pred[name],
        s=30,
        color=color,
        alpha=.78,
        edgecolors="white",
        linewidths=.45,
        zorder=3
    )

    ax.set_title(
        title,
        color=color,
        weight="bold",
        fontsize=14,
        pad=29
    )

    ax.text(
        .5, 1.035,
        f"MAE {mae:.4f} eV/atom   |   R² {r2:.4f}",
        transform=ax.transAxes,
        ha="center",
        fontsize=10.5,
        color="#243C50"
    )

    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#344C61")

axes[0].set_ylabel(
    "Predicted formation energy (eV/atom)",
    fontsize=12
)

fig.supxlabel(
    "Reference formation energy (eV/atom)",
    y=.075,
    fontsize=12
)

fig.text(
    .52, .015,
    f"Same {len(y)} test materials in each panel. "
    "Dashed line = perfect prediction.",
    ha="center",
    fontsize=10,
    color="#476176"
)

# Save high-resolution figures

for ext in ["png", "pdf"]:

    fig.savefig(
        run / f"formation_energy_parity.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# Material-level error analysis

errors = pred.sub(y, axis=0).abs()

errors["gain_from_chemistry"] = (
    errors.graph - errors.all_features
)

errors["gain_from_graph"] = (
    errors.all_chemistry - errors.all_features
)

errors.insert(
    0,
    "formula",
    raw.loc[y.index, "formula"]
)

errors.sort_values(
    "gain_from_chemistry",
    ascending=False,
    inplace=True
)

errors.to_csv(run / "material_errors.csv")

print("\nTop five materials benefiting from chemistry")

print(
    errors[["formula", "gain_from_chemistry"]]
    .head()
    .round(4)
)

print("\nSaved figures and material_errors.csv in", run)
