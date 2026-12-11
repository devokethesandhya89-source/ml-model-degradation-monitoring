
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

INPUT_PATH = Path("reports/time_window_metrics.csv")
OUTPUT_PATH = Path("reports/monthly_f1_degradation.png")


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Results not found: {INPUT_PATH}. "
            "Run evaluate_time_windows.py first."
        )

    metrics = pd.read_csv(INPUT_PATH)

    metrics["window"] = pd.to_datetime(
        metrics["window"], errors="coerce"
    )
    metrics = metrics.dropna(
        subset=["window", "f1_score"]
    ).sort_values("window")

    if metrics.empty:
        raise ValueError("No valid monthly metrics found.")

    plt.figure(figsize=(12, 5))

    plt.plot(
        metrics["window"],
        metrics["f1_score"],
        marker="o",
        label="Monthly F1-score",
    )

    plt.title("Monthly ML Model Performance")
    plt.xlabel("Month")
    plt.ylabel("F1-score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )
    plt.savefig(OUTPUT_PATH, dpi=150)
    plt.show()

    print(f"Chart saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

