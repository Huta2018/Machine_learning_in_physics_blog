import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score

from build_properties import GRAPH, PROPS, STATS, SYMBOLS


# ==========================================
# 1. Configuration and feature definitions
# ==========================================

SEED = 42

H = ["has_" + s for s in SYMBOLS]
F = ["x_" + s for s in SYMBOLS]
P = [f"{p}_{s}" for p in PROPS for s in STATS]

INPUTS = {
    "graph": GRAPH,
    "presence": H,
    "graph_presence": GRAPH + H,
    "fractions": F,
    "properties": P,
    "graph_fractions": GRAPH + F,
    "chemistry": F + P,
    "graph_chemistry": GRAPH + F + P,
    "all_chemistry": H + F + P,
    "all_features": GRAPH + H + F + P,
}


# ==========================================
# 2. PyTorch neural network architecture
# ==========================================

class EnergyMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.register_buffer("fill", torch.zeros(input_dim))
        self.register_buffer("center", torch.zeros(input_dim))
        self.register_buffer("scale", torch.ones(input_dim))

        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.SiLU(),
            nn.Dropout(0.1),

            nn.Linear(64, 32),
            nn.SiLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        x = torch.where(torch.isnan(x), self.fill, x)

        x = (x - self.center) / self.scale

        return self.layers(x).squeeze(-1)


# ==========================================
# 3. Model training
# ==========================================

def fit(x, y, device):

    torch.manual_seed(SEED)

    model = EnergyMLP(x.shape[1])

    # Calculate preprocessing statistics
    # using training data only

    med = pd.DataFrame(x).median().fillna(0).to_numpy(
        dtype=np.float32
    )

    clean = np.where(
        np.isnan(x), med, x
    ).astype(np.float64)

    sd = clean.std(axis=0)

    model.fill.copy_(torch.from_numpy(med))

    model.center.copy_(
        torch.from_numpy(clean.mean(axis=0))
    )

    model.scale.copy_(
        torch.from_numpy(np.where(sd > 1e-7, sd, 1.0))
    )

    model.to(device)

    dataset = TensorDataset(
        torch.from_numpy(x),
        torch.tensor(y, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.002,
        weight_decay=0.01
    )

    criterion = nn.SmoothL1Loss(beta=0.25)

    epochs = 100

    model.train()

    for epoch in range(epochs):

        for xb, yb in loader:

            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)

            predictions = model(xb)

            loss = criterion(predictions, yb)

            loss.backward()

            optimizer.step()

    return model.eval()


# ==========================================
# 4. Load data and run experiments
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--grouped",
        action="store_true"
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(INPUTS),
        default=list(INPUTS)
    )

    args = parser.parse_args()

    if len(set(args.models)) != len(args.models):
        parser.error("Please list each model only once")

    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable. Use --device cpu")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu")

    torch.set_num_threads(1)

    # Original dataset containing formation energy

    raw = pd.read_csv(
        "mp2019_graph_features.csv"
    ).set_index("mp_id", verify_integrity=True)

    # Previously generated feature dataset

    X = pd.read_csv(
        "_runs/mp2019_features_v1.csv"
    ).set_index("mp_id", verify_integrity=True)

    if raw.index.hasnans or set(X.index) != set(raw.index):
        raise ValueError("Material IDs do not match")

    X = X.loc[raw.index, INPUTS["all_features"]]

    y = raw["energy_pa"].to_numpy(float)

    if not np.isfinite(y).all() or np.isinf(X.to_numpy()).any():
        raise ValueError("Invalid target or feature values")

    np.testing.assert_allclose(X[GRAPH], raw[GRAPH])

    np.testing.assert_allclose(
        X[F].sum(axis=1), 1.0
    )

    np.testing.assert_array_equal(
        X[H].to_numpy(),
        X[F].to_numpy() > 0
    )

    print("Total materials:", len(X))
    print("Total features:", X.shape[1])
    print("Device:", args.device)

    # ==========================================
    # 5. Train and test splitting
    # ==========================================

    ids = np.arange(len(X))

    if args.grouped:

        systems = [
            "-".join(
                sorted(
                    s for s, v in zip(SYMBOLS, row) if v
                )
            )
            for row in X[H].to_numpy()
        ]

        splits = list(
            GroupKFold(5).split(ids, groups=systems)
        )

    else:

        splits = [
            train_test_split(
                ids,
                test_size=0.1,
                random_state=SEED
            )
        ]

    # ==========================================
    # 6. Create output directory
    # ==========================================

    mode = "grouped" if args.grouped else "random"

    out = Path("_runs") / (
        mode + datetime.now().strftime("-%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    scores = []
    predictions = []

    print("Saving results in", out)

    # ==========================================
    # 7. Train and evaluate each model
    # ==========================================

    for name in args.models:

        cols = INPUTS[name]

        x = X[cols].to_numpy(dtype=np.float32)

        print(f"\nTraining {name}")
        print("Input dimensions:", len(cols))

        for fold, (tr, te) in enumerate(splits):

            model = fit(
                x[tr],
                y[tr],
                args.device
            )

            with torch.no_grad():

                test_tensor = torch.from_numpy(
                    x[te]
                ).to(args.device)

                pred = model(test_tensor).cpu().numpy()

            mae = mean_absolute_error(y[te], pred)

            r2 = r2_score(y[te], pred)

            print(f"MAE = {mae:.4f} eV/atom")
            print(f"R²  = {r2:.4f}")

            scores.append([
                name, len(cols), fold,
                len(tr), len(te), mae, r2
            ])

            predictions.append(
                pd.DataFrame({
                    "mp_id": X.index[te],
                    "model": name,
                    "fold": fold,
                    "observed": y[te],
                    "predicted": pred,
                    "abs_error": abs(y[te] - pred)
                })
            )

            # Save trained model and preprocessing

            torch.save(
                {
                    "columns": cols,
                    "state": model.cpu().state_dict(),
                    "seed": SEED,
                    "torch": str(torch.__version__),
                    "device": args.device
                },
                out / f"{name}_{fold}.pt"
            )

    # ==========================================
    # 8. Save performance comparison
    # ==========================================

    table = pd.DataFrame(
        scores,
        columns=[
            "model", "inputs", "fold",
            "train", "test", "mae", "r2"
        ]
    )

    table.to_csv(out / "scores.csv", index=False)

    pd.concat(predictions).to_csv(
        out / "predictions.csv",
        index=False
    )

    summary = (
        table.groupby(["model", "inputs"])[["mae", "r2"]]
        .mean()
        .sort_values("mae")
    )

    summary.to_csv(out / "summary.csv")

    print("\nFinal model comparison")
    print(summary.round(4))

    print("\nResults saved in", out)


if __name__ == "__main__":
    main()
