import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import torch
import torch.nn.utils.prune as prune
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from Row_hammer_RUB.VGG7.VGG7.vgg7 import VGG7


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

CHECKPOINT = Path("vgg7_fashionmnist.pt")
RESULTS_DIR = Path("vgg7_pruning_conv1")

BATCH_SIZE = 128
WORKERS = 2

PRUNING_LEVELS = [0, 10, 20]

SEEDS = [
    7, 21, 42, 100, 123,
    256, 512, 777, 999, 1024,
    1337, 2024, 2025, 3141, 4096,
    5000, 6789, 8192, 9001, 12345
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# 2. Load Fashion-MNIST test dataset
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

test_dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=WORKERS
)


# --------------------------------------------------
# 3. Load original trained model
# --------------------------------------------------

def load_model():

    model = VGG7(num_classes=10)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model = model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# 4. Measure accuracy
# --------------------------------------------------

def evaluate(model):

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


# --------------------------------------------------
# 5. Prune Conv1
# --------------------------------------------------

def prune_conv1(model, percentage, seed):

    if percentage == 0:
        return 0.0

    torch.manual_seed(seed)

    prune.random_unstructured(
        model.conv1,
        name="weight",
        amount=percentage / 100.0
    )

    # Count the weights selected for pruning
    mask = model.conv1.weight_mask

    zero_percentage = (
        (mask == 0).sum().item() / mask.numel()
    ) * 100

    # Make pruning permanent
    prune.remove(model.conv1, "weight")

    return zero_percentage


# --------------------------------------------------
# 6. Run experiment
# --------------------------------------------------

def run_experiment():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print(f"Device: {DEVICE}")
    print("\nEvaluating original model...")

    baseline_model = load_model()
    baseline_accuracy = evaluate(baseline_model)

    print(f"Baseline accuracy: {baseline_accuracy:.2f}%")

    results.append({
        "layer": "conv1",
        "pruning_percentage": 0,
        "seed": 0,
        "actual_zero_percentage": 0.0,
        "accuracy": baseline_accuracy
    })

    for percentage in PRUNING_LEVELS:

        if percentage == 0:
            continue

        print(f"\nPruning Conv1: {percentage}%")

        for seed in SEEDS:

            # Always start from original trained weights
            model = load_model()

            actual_zero_percentage = prune_conv1(
                model,
                percentage,
                seed
            )

            accuracy = evaluate(model)

            results.append({
                "layer": "conv1",
                "pruning_percentage": percentage,
                "seed": seed,
                "actual_zero_percentage": actual_zero_percentage,
                "accuracy": accuracy
            })

            print(
                f"Seed {seed}: "
                f"Pruned {actual_zero_percentage:.2f}% | "
                f"Accuracy: {accuracy:.2f}%"
            )

            del model

    return results


# --------------------------------------------------
# 7. Save CSV results
# --------------------------------------------------

def save_results(results):

    raw_file = RESULTS_DIR / "conv1_raw_results.csv"

    with open(raw_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    summary = []

    for percentage in PRUNING_LEVELS:

        accuracies = [
            row["accuracy"]
            for row in results
            if row["pruning_percentage"] == percentage
        ]

        summary.append({
            "pruning_percentage": percentage,
            "mean_accuracy": mean(accuracies),
            "std_accuracy": (
                stdev(accuracies)
                if len(accuracies) > 1
                else 0.0
            )
        })

    summary_file = RESULTS_DIR / "conv1_summary.csv"

    with open(summary_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary)

    return summary


# --------------------------------------------------
# 8. Plot results
# --------------------------------------------------

def plot_results(summary):

    percentages = [
        row["pruning_percentage"] for row in summary
    ]

    accuracies = [
        row["mean_accuracy"] for row in summary
    ]

    errors = [
        row["std_accuracy"] for row in summary
    ]

    plt.figure(figsize=(8, 5))

    plt.errorbar(
        percentages,
        accuracies,
        yerr=errors,
        marker="o",
        capsize=5
    )

    plt.xlabel("Conv1 Pruning Percentage (%)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("VGG7 - Conv1 Random Pruning")
    plt.xticks(percentages)
    plt.ylim(0, 100)
    plt.grid(True)

    plt.savefig(
        RESULTS_DIR / "conv1_pruning.svg",
        format="svg",
        bbox_inches="tight"
    )

    plt.savefig(
        RESULTS_DIR / "conv1_pruning.pdf",
        format="pdf",
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# 9. Main
# --------------------------------------------------

if __name__ == "__main__":

    results = run_experiment()

    summary = save_results(results)

    plot_results(summary)

    print("\nFinal Results")
    print("--------------------------------")

    for row in summary:

        print(
            f"Pruning: {row['pruning_percentage']:>2}% | "
            f"Accuracy: {row['mean_accuracy']:.2f}% | "
            f"Std: {row['std_accuracy']:.2f}%"
        )

    print(f"\nResults saved in: {RESULTS_DIR}")