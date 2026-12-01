import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from Row_hammer_RUB.VGG7.VGG7.vgg7 import VGG7


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT = BASE_DIR / "vgg7_cifar10_augmented.pt"
RESULTS_DIR = BASE_DIR / "bernoulli_vgg7_conv1"

BATCH_SIZE = 128
WORKERS = 2

# Fault probabilities expressed as percentages.
INJECTION_LEVELS = [0, 0.5, 1, 2.5, 5, 10, 15, 20]

# 20 independent experimental trials.
SEEDS = [
    7, 21, 42, 100, 123,
    256, 512, 777, 999, 1024,
    1337, 2024, 2025, 3141, 4096,
    5000, 6789, 8192, 9001, 12345
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. CIFAR-10 test dataset
# ============================================================

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
])


def get_test_loader():

    test_dataset = datasets.CIFAR10(
        root=str(BASE_DIR / "data"),
        train=False,
        download=True,
        transform=test_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=WORKERS
    )

    return test_loader


# ============================================================
# 3. Load original trained VGG7
# ============================================================

def load_model():

    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT}"
        )

    model = VGG7(num_classes=10).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    return model


# ============================================================
# 4. Measure test accuracy
# ============================================================

def evaluate(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


# ============================================================
# 5. Bernoulli weight fault injection
# ============================================================

def run_bernoulli_experiment(model, test_loader):

    layer = model.conv1

    # Preserve the original trained weights.
    original_weights = layer.weight.detach().clone()

    results = []

    print("\nStarting Conv1 Bernoulli experiment")
    print("----------------------------------------")

    for probability_percent in INJECTION_LEVELS:

        probability = probability_percent / 100.0

        for trial, seed in enumerate(SEEDS, start=1):

            # Restore original weights before every trial.
            with torch.no_grad():
                layer.weight.copy_(original_weights)

            # Independent, reproducible random generator.
            generator = torch.Generator(device=DEVICE)
            generator.manual_seed(seed)

            # Bernoulli mask:
            # 1 = keep weight
            # 0 = force weight to zero
            with torch.no_grad():

                random_values = torch.rand(
                    layer.weight.shape,
                    device=DEVICE,
                    generator=generator
                )

                mask = random_values >= probability

                layer.weight.mul_(mask)

            # Measure the percentage of weights injected with faults.
            injected_zeros = (~mask).sum().item()
            total_weights = mask.numel()

            actual_zero_percentage = (
                100.0 * injected_zeros / total_weights
            )

            # Evaluate corrupted model.
            accuracy = evaluate(model, test_loader)

            results.append({
                "Layer": "Conv1",
                "Injection_Probability": probability_percent,
                "Trial": trial,
                "Seed": seed,
                "Actual_Zero_Percentage": actual_zero_percentage,
                "Test_Accuracy": accuracy
            })

            print(
                f"Probability: {probability_percent:5.1f}% | "
                f"Trial: {trial:02d}/20 | "
                f"Seed: {seed:5d} | "
                f"Actual zeros: {actual_zero_percentage:6.2f}% | "
                f"Accuracy: {accuracy:6.2f}%"
            )

    # Restore original weights after the experiment.
    with torch.no_grad():
        layer.weight.copy_(original_weights)

    return results


# ============================================================
# 6. Calculate mean and standard deviation
# ============================================================

def calculate_statistics(results):

    grouped = defaultdict(list)

    for row in results:

        probability = row["Injection_Probability"]

        grouped[probability].append(row)

    summary = []

    for probability, trials in sorted(grouped.items()):

        accuracies = [
            row["Test_Accuracy"]
            for row in trials
        ]

        actual_zeros = [
            row["Actual_Zero_Percentage"]
            for row in trials
        ]

        summary.append({
            "Injection_Probability": probability,
            "Mean_Actual_Zeros": mean(actual_zeros),
            "Std_Actual_Zeros": stdev(actual_zeros),
            "Mean_Accuracy": mean(accuracies),
            "Std_Accuracy": stdev(accuracies)
        })

    return summary


# ============================================================
# 7. Save CSV results
# ============================================================

def save_results(results, summary):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = RESULTS_DIR / "bernoulli_raw_results.csv"

    with open(raw_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    summary_path = RESULTS_DIR / "bernoulli_summary.csv"

    with open(summary_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\nCSV files saved:")
    print(raw_path)
    print(summary_path)


# ============================================================
# 8. Generate accuracy plot
# ============================================================

def plot_results(summary):

    probabilities = [
        row["Injection_Probability"]
        for row in summary
    ]

    accuracies = [
        row["Mean_Accuracy"]
        for row in summary
    ]

    deviations = [
        row["Std_Accuracy"]
        for row in summary
    ]

    plt.figure(figsize=(9, 6))

    plt.errorbar(
        probabilities,
        accuracies,
        yerr=deviations,
        marker="o",
        capsize=4,
        label="VGG7 Conv1"
    )

    plt.xlabel("Bernoulli Fault Probability (%)")
    plt.ylabel("Test Accuracy (%)")

    plt.title("VGG7 CIFAR-10: Bernoulli Weight Fault Injection")

    plt.xlim(0, 20)
    plt.ylim(0, 100)

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "conv1_bernoulli.svg",
        format="svg"
    )

    plt.savefig(
        RESULTS_DIR / "conv1_bernoulli.pdf",
        format="pdf"
    )

    plt.close()

    print("\nPlots saved:")
    print(RESULTS_DIR / "conv1_bernoulli.svg")
    print(RESULTS_DIR / "conv1_bernoulli.pdf")


# ============================================================
# 9. Main
# ============================================================

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT)
    print("Loading CIFAR-10 test dataset...")

    test_loader = get_test_loader()

    print("Loading trained VGG7...")
    model = load_model()

    # Baseline accuracy without injected faults.
    baseline_accuracy = evaluate(model, test_loader)

    print("\nBaseline Test Accuracy:", f"{baseline_accuracy:.2f}%")

    # Run Bernoulli experiments on Conv1.
    results = run_bernoulli_experiment(
        model,
        test_loader
    )

    # Calculate statistics.
    summary = calculate_statistics(results)

    # Save CSV files.
    save_results(results, summary)

    # Generate plots.
    plot_results(summary)

    print("\nFinal Summary")
    print("----------------------------------------")

    for row in summary:

        print(
            f"Fault probability: "
            f"{row['Injection_Probability']:5.1f}% | "
            f"Accuracy: {row['Mean_Accuracy']:6.2f}% "
            f"+/- {row['Std_Accuracy']:.2f}%"
        )

    print("\nBernoulli experiment completed.")


if __name__ == "__main__":
    main()
