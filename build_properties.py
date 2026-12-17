import warnings

import numpy as np
import pandas as pd
from pymatgen.core import Element

from build_composition import SYMBOLS, composition_features

GRAPH = [
    "n_nodes", "n_edges",
    "avg_degree", "std_degree",
    "avg_clustering", "density"
]

PROPS = {
    "atomic_number": "Z",
    "atomic_mass": "atomic_mass",
    "electronegativity": "X",
    "atomic_radius": "atomic_radius",
    "first_ionization": "ionization_energy",
}

STATS = ["mean", "std", "min", "max", "coverage"]


def summarize(weights, values):

    used = weights > 0
    w, v = weights[used], values[used]

    known = np.isfinite(v)

    if not known.all():
        return [np.nan] * 4 + [w[known].sum()]

    mean = w @ v
    std = np.sqrt(w @ ((v - mean) ** 2))

    return [mean, std, v.min(), v.max(), 1.0]


def property_features(comp):

    x = comp[
        ["x_" + s for s in SYMBOLS]
    ].to_numpy(float)

    np.testing.assert_allclose(x.sum(axis=1), 1.0)

    elements = [Element(s) for s in SYMBOLS]

    blocks = []

    for name, attr in PROPS.items():

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)

            values = np.array(
                [getattr(e, attr) for e in elements],
                dtype=float
            )

        rows = [summarize(w, values) for w in x]

        cols = [f"{name}_{stat}" for stat in STATS]

        blocks.append(
            pd.DataFrame(rows, index=comp.index, columns=cols)
        )

    return pd.concat(blocks, axis=1)


if __name__ == "__main__":

    raw = pd.read_csv("mp2019_graph_features.csv")
    raw = raw.set_index("mp_id", verify_integrity=True)

    comp = pd.read_csv("_runs/mp2019_composition_v1.csv")
    comp = comp.set_index("mp_id", verify_integrity=True)

    if raw.index.hasnans or set(raw.index) != set(comp.index):
        raise ValueError("Material IDs do not match")

    comp = comp.loc[raw.index]

    expected = composition_features(raw["formula"])

    pd.testing.assert_frame_equal(
        comp, expected,
        check_dtype=False,
        check_exact=False,
        atol=1e-12,
        rtol=1e-10
    )

    props = property_features(comp)

    X = pd.concat(
        [raw[GRAPH], comp, props],
        axis=1
    )

    X.to_csv("_runs/mp2019_features_v1.csv")

    print("New properties", props.shape)
    print("All features", X.shape)

    print("Rows with missing properties",
          props.isna().any(axis=1).sum())

    print(raw["formula"].iloc[0],
          props.filter(regex="_mean$").iloc[0])
