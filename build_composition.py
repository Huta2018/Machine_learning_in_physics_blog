from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

SYMBOLS = [Element.from_Z(z).symbol for z in range(1, 119)]

def composition_features(formulas):
    rows = [
        Composition(f, strict=True).get_el_amt_dict()
        for f in formulas
    ]

    counts = pd.DataFrame(
        rows, index=formulas.index
    ).fillna(0)

    if not set(counts).issubset(SYMBOLS):
        raise ValueError("Unknown element in formula")

    counts = counts.reindex(columns=SYMBOLS, fill_value=0)

    fractions = counts.div(counts.sum(axis=1), axis=0)

    np.testing.assert_allclose(fractions.sum(axis=1), 1.0)

    present = counts.gt(0).astype("uint8")

    return pd.concat([
        present.add_prefix("has_"),
        fractions.add_prefix("x_")
    ], axis=1)


if __name__ == "__main__":

    df = pd.read_csv(
        "mp2019_graph_features.csv"
    ).set_index("mp_id", verify_integrity=True)

    if df.empty or df.index.hasnans or df["formula"].isna().any():
        raise ValueError("Missing material ID or formula")

    features = composition_features(df["formula"])

    out = Path("_runs/mp2019_composition_v1.csv")
    out.parent.mkdir(exist_ok=True)

    features.to_csv(out)

    print("Feature shape:", features.shape)
    print("Elements observed:",
          int(features.filter(like="has_").any().sum()))

    print(features.iloc[0].loc[lambda row: row > 0])
    print("Saved", out)
