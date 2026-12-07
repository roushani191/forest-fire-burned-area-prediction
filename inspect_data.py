from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "forestfires.csv"
OUTPUTS = ROOT / "outputs"


def main():
    df = pd.read_csv(DATA_FILE)
    OUTPUTS.mkdir(exist_ok=True)

    print("Dataset shape:", df.shape)
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    print("\nMissing cells:", df.isna().sum().sum())
    print("Rows with zero recorded area:", (df["area"] == 0).sum())
    print("\nBurned-area summary in hectares:")
    print(df["area"].describe())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].hist(df["area"], bins=30)
    axes[0].set(title="Original burned area", xlabel="Hectares", ylabel="Records")

    axes[1].hist(np.log1p(df["area"]), bins=25)
    axes[1].set(title="Log-transformed burned area",
                xlabel="log(1 + area)", ylabel="Records")

    fig.tight_layout()
    fig.savefig(OUTPUTS / "area_distribution.png", dpi=150)
    plt.close(fig)

    print("\nSaved outputs/area_distribution.png")


if __name__ == "__main__":
    main()