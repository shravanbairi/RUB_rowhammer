#!/usr/bin/env python3

import csv
from pathlib import Path

import matplotlib.pyplot as plt


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = (
    BASE_DIR
    / "results"
    / "4bit"
    / "median_redundancy"
    / "all_layers"
)

SUMMARY_FILE = RESULTS_DIR / "summary.csv"

PLOT_DIR = RESULTS_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_ACCURACY = 90.89


# ---------------------------------------------------------
# LOAD SUMMARY CSV
# ---------------------------------------------------------

if not SUMMARY_FILE.exists():
    raise FileNotFoundError(
        f"Cannot find summary file: {SUMMARY_FILE}"
    )

results = []

with open(SUMMARY_FILE, "r", newline="") as file:
    reader = csv.DictReader(file)

    required_columns = [
        "probability",
        "probability_percent",
        "replicas",
        "accuracy_mean",
        "accuracy_std",
        "observed_ber_mean",
        "post_median_code_error_rate_mean",
        "post_median_residual_ber_mean",
    ]

    missing = [
        column for column in required_columns
        if column not in (reader.fieldnames or [])
    ]

    if missing:
        raise ValueError(
            f"Missing columns in summary.csv: {missing}"
        )

    for row in reader:
        results.append({
            "probability": float(row["probability"]),
            "probability_percent": float(row["probability_percent"]),
            "replicas": int(row["replicas"]),
            "accuracy_mean": float(row["accuracy_mean"]),
            "accuracy_std": float(row["accuracy_std"]),
            "observed_ber": float(row["observed_ber_mean"]),
            "code_error": float(
                row["post_median_code_error_rate_mean"]
            ),
            "residual_ber": float(
                row["post_median_residual_ber_mean"]
            ),
        })


if not results:
    raise ValueError("summary.csv contains no experiment results.")


probabilities = sorted({
    row["probability"] for row in results
})

replica_counts = sorted({
    row["replicas"] for row in results
})


def save_figure(fig, filename):
    """Save each figure as PDF and high-resolution PNG."""

    pdf_path = PLOT_DIR / f"{filename}.pdf"
    png_path = PLOT_DIR / f"{filename}.png"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")


# ---------------------------------------------------------
# FIGURE 1: ACCURACY VS BIT-FLIP PROBABILITY
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

for replicas in replica_counts:

    subset = sorted(
        [
            row for row in results
            if row["replicas"] == replicas
        ],
        key=lambda row: row["probability"]
    )

    x = [row["probability_percent"] for row in subset]
    y = [row["accuracy_mean"] for row in subset]
    errors = [row["accuracy_std"] for row in subset]

    ax.errorbar(
        x,
        y,
        yerr=errors,
        marker="o",
        capsize=4,
        linewidth=2,
        label=f"{replicas} copies"
    )

ax.axhline(
    CLEAN_ACCURACY,
    linestyle="--",
    linewidth=1.5,
    label="Clean QNN baseline (90.89%)"
)

ax.set_xlabel("Bit-flip probability (%)")
ax.set_ylabel("Test accuracy (%)")
ax.set_title("VGG3: Accuracy under Median Redundancy")
ax.set_xticks(
    [p * 100 for p in probabilities]
)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

save_figure(
    fig,
    "01_accuracy_vs_bit_flip_probability"
)


# ---------------------------------------------------------
# FIGURE 2: RESIDUAL WEIGHT CODE ERROR
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

for replicas in replica_counts:

    subset = sorted(
        [
            row for row in results
            if row["replicas"] == replicas
        ],
        key=lambda row: row["probability"]
    )

    x = [row["probability_percent"] for row in subset]
    y = [
        max(row["code_error"] * 100, 1e-8)
        for row in subset
    ]

    ax.plot(
        x,
        y,
        marker="o",
        linewidth=2,
        label=f"{replicas} copies"
    )

ax.set_xlabel("Bit-flip probability (%)")
ax.set_ylabel("Residual weight-code error rate (%)")
ax.set_title("Residual Weight-Code Errors after Median Reconstruction")
ax.set_yscale("log")
ax.set_xticks(
    [p * 100 for p in probabilities]
)
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()

save_figure(
    fig,
    "02_residual_weight_code_error"
)


# ---------------------------------------------------------
# FIGURE 3: BER BEFORE AND AFTER MEDIAN
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

# Use the r=1 results as the reference input BER.
# This avoids counting the same replica BER multiple times.

input_ber = {}

for row in results:
    if row["replicas"] == 1:
        input_ber[row["probability"]] = (
            row["observed_ber"] * 100
        )

ax.plot(
    [p * 100 for p in probabilities],
    [input_ber[p] for p in probabilities],
    marker="o",
    linewidth=2.5,
    linestyle="--",
    label="Before median (input BER)"
)

for replicas in replica_counts:

    subset = sorted(
        [
            row for row in results
            if row["replicas"] == replicas
        ],
        key=lambda row: row["probability"]
    )

    x = [row["probability_percent"] for row in subset]
    y = [
        row["residual_ber"] * 100
        for row in subset
    ]

    ax.plot(
        x,
        y,
        marker="o",
        linewidth=2,
        label=f"After median, r={replicas}"
    )

ax.set_xlabel("Configured bit-flip probability (%)")
ax.set_ylabel("Bit-error rate (%)")
ax.set_title("Bit-Error Rate Before and After Median Reconstruction")
ax.set_xticks(
    [p * 100 for p in probabilities]
)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

save_figure(
    fig,
    "03_bit_error_rate_before_after_median"
)


# ---------------------------------------------------------
# FIGURE 4: ACCURACY AT 5% BER
# ---------------------------------------------------------

target_probability = 0.05

selected = sorted(
    [
        row for row in results
        if abs(row["probability"] - target_probability) < 1e-9
    ],
    key=lambda row: row["replicas"]
)

if selected:

    x = [row["replicas"] for row in selected]
    y = [row["accuracy_mean"] for row in selected]
    errors = [row["accuracy_std"] for row in selected]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.errorbar(
        x,
        y,
        yerr=errors,
        marker="o",
        capsize=5,
        linewidth=2.5
    )

    ax.axhline(
        CLEAN_ACCURACY,
        linestyle="--",
        linewidth=1.5,
        label="Clean QNN baseline (90.89%)"
    )

    ax.set_xlabel("Number of redundant copies")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(
        "VGG3 Accuracy at 5% Bit-Flip Probability"
    )
    ax.set_xticks(x)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    save_figure(
        fig,
        "04_accuracy_at_5_percent_ber"
    )

    # Export the selected comparison as CSV.
    comparison_file = (
        PLOT_DIR / "comparison_at_5_percent.csv"
    )

    with open(
        comparison_file,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "replicas",
            "accuracy_mean_percent",
            "accuracy_std_percent",
            "observed_ber_percent",
            "residual_code_error_percent",
            "residual_ber_percent",
        ])

        for row in selected:
            writer.writerow([
                row["replicas"],
                row["accuracy_mean"],
                row["accuracy_std"],
                row["observed_ber"] * 100,
                row["code_error"] * 100,
                row["residual_ber"] * 100,
            ])

    print(f"Saved: {comparison_file}")

else:
    print(
        "WARNING: No results found for 5% BER. "
        "Figure 4 was skipped."
    )


# ---------------------------------------------------------
# COMPLETION
# ---------------------------------------------------------

print("\n========================================")
print("PLOTTING COMPLETED")
print("========================================")
print(f"Input:  {SUMMARY_FILE}")
print(f"Output: {PLOT_DIR}")
print("Formats: PDF and PNG (300 DPI)")