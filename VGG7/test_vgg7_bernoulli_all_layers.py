
import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from Row_hammer_RUB.VGG7.VGG7.vgg7 import VGG7


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT = BASE_DIR / "vgg7_cifar10_augmented.pt"
DATA_DIR = BASE_DIR / "data"

RESULTS_DIR = BASE_DIR / "bernoulli_vgg7_all_layers"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 128
WORKERS = 2

# Bernoulli fault probabilities, in percentage
FAULT_LEVELS = [0, 0.5, 1, 2.5, 5, 10, 15, 20]

# Repeated experiments for statistical reliability
SEEDS = [
    7, 21, 42, 100, 123,
    256, 512, 777, 999, 1024,
    1337, 2024, 2025, 3141, 4096,
    5000, 6789, 8192, 9001, 12345
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {DEVICE}")


# ============================================================
# 2. CIFAR-10 test dataset
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )
])

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)


# ============================================================
# 3. Load trained VGG7 model
# ============================================================

model = VGG7(num_classes=10).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

print("VGG7 checkpoint loaded successfully.")


# ============================================================
# 4. Identify all weight layers
# ============================================================

layers = {
    "Conv1": model.conv1,
    "Conv2": model.conv2,
    "Conv3": model.conv3,
    "Conv4": model.conv4,
    "Conv5": model.conv5,
    "Conv6": model.conv6,
    "FC1": model.fc1,
    "FC2": model.fc2
}


# ============================================================
# 5. Final test accuracy
# ============================================================

def measure_accuracy(model, loader):

    correct = 0
    total = 0

    model.eval()

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


# ============================================================
# 6. Baseline accuracy
# ============================================================

print("\nMeasuring baseline accuracy...")

baseline_accuracy = measure_accuracy(model, test_loader)

print(f"Baseline final test accuracy: {baseline_accuracy:.2f}%")


# ============================================================
# 7. Bernoulli fault injection experiment
# ============================================================

raw_csv = RESULTS_DIR / "bernoulli_all_layers_raw.csv"

raw_fields = [
    "Layer",
    "Fault_Probability_Percent",
    "Trial",
    "Seed",
    "Injected_Zero_Percentage",
    "Final_Test_Accuracy"
]

all_results = []

total_trials = len(layers) * len(FAULT_LEVELS) * len(SEEDS)
completed_trials = 0

print("\nStarting Bernoulli fault injection experiments...")
print(f"Layers: {len(layers)}")
print(f"Fault levels: {FAULT_LEVELS}")
print(f"Seeds per level: {len(SEEDS)}")
print(f"Total trials: {total_trials}")


with open(raw_csv, "w", newline="") as file:

    writer = csv.DictWriter(file, fieldnames=raw_fields)
    writer.writeheader()

    # --------------------------------------------------------
    # Test each layer independently
    # --------------------------------------------------------

    for layer_name, layer in layers.items():

        print("\n" + "=" * 60)
        print(f"Testing layer: {layer_name}")
        print("=" * 60)

        # Preserve the original trained weights
        original_weights = layer.weight.detach().clone()

        number_of_weights = original_weights.numel()

        for fault_percent in FAULT_LEVELS:

            probability = fault_percent / 100.0

            print(
                f"\n{layer_name}: "
                f"Fault probability = {fault_percent}%"
            )

            for trial, seed in enumerate(SEEDS, start=1):

                # Always restore the original trained weights
                with torch.no_grad():
                    layer.weight.copy_(original_weights)

                # Reproducible random generator
                generator = torch.Generator(device=DEVICE)
                generator.manual_seed(seed)

                # Generate independent Bernoulli fault mask
                random_values = torch.rand(
                    original_weights.shape,
                    device=DEVICE,
                    generator=generator
                )

                # True = keep weight
                # False = inject zero fault
                keep_mask = random_values >= probability

                # Apply faults to this layer only
                with torch.no_grad():
                    layer.weight.copy_(
                        original_weights * keep_mask
                    )

                injected_count = (~keep_mask).sum().item()

                injected_percentage = (
                    100.0 * injected_count / number_of_weights
                )

                # Measure final network accuracy
                accuracy = measure_accuracy(model, test_loader)

                result = {
                    "Layer": layer_name,
                    "Fault_Probability_Percent": fault_percent,
                    "Trial": trial,
                    "Seed": seed,
                    "Injected_Zero_Percentage": injected_percentage,
                    "Final_Test_Accuracy": accuracy
                }

                all_results.append(result)
                writer.writerow(result)

                # Save progress after every trial
                file.flush()

                completed_trials += 1

                print(
                    f"Trial {trial}/{len(SEEDS)} | "
                    f"Accuracy: {accuracy:.2f}% | "
                    f"Progress: {completed_trials}/{total_trials}"
                )

        # Restore the original weights before moving to next layer
        with torch.no_grad():
            layer.weight.copy_(original_weights)

        print(f"Finished {layer_name}.")


# ============================================================
# 8. Calculate mean and standard deviation
# ============================================================

summary = []

for layer_name in layers:

    for fault_percent in FAULT_LEVELS:

        accuracies = [
            row["Final_Test_Accuracy"]
            for row in all_results
            if row["Layer"] == layer_name
            and row["Fault_Probability_Percent"] == fault_percent
        ]

        mean_accuracy = statistics.mean(accuracies)

        std_accuracy = (
            statistics.stdev(accuracies)
            if len(accuracies) > 1
            else 0.0
        )

        summary.append({
            "Layer": layer_name,
            "Fault_Probability_Percent": fault_percent,
            "Mean_Accuracy": mean_accuracy,
            "Std_Accuracy": std_accuracy
        })


summary_csv = RESULTS_DIR / "bernoulli_all_layers_summary.csv"

with open(summary_csv, "w", newline="") as file:

    fields = [
        "Layer",
        "Fault_Probability_Percent",
        "Mean_Accuracy",
        "Std_Accuracy"
    ]

    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary)


# ============================================================
# 9. Combined plot: all layers
# ============================================================

plt.figure(figsize=(11, 7))

for layer_name in layers:

    layer_data = [
        row for row in summary
        if row["Layer"] == layer_name
    ]

    x = [
        row["Fault_Probability_Percent"]
        for row in layer_data
    ]

    y = [
        row["Mean_Accuracy"]
        for row in layer_data
    ]

    errors = [
        row["Std_Accuracy"]
        for row in layer_data
    ]

    plt.errorbar(
        x,
        y,
        yerr=errors,
        marker="o",
        capsize=3,
        label=layer_name
    )

plt.xlabel("Bernoulli Fault Probability (%)")
plt.ylabel("Final CIFAR-10 Test Accuracy (%)")
plt.title("VGG7: Layer-wise Bernoulli Weight Fault Injection")

plt.xlim(0, 20)
plt.ylim(0, 100)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "all_layers_accuracy.svg",
    format="svg"
)

plt.savefig(
    RESULTS_DIR / "all_layers_accuracy.pdf",
    format="pdf"
)

plt.close()


# ============================================================
# 10. Individual plots for each layer
# ============================================================

for layer_name in layers:

    layer_data = [
        row for row in summary
        if row["Layer"] == layer_name
    ]

    x = [
        row["Fault_Probability_Percent"]
        for row in layer_data
    ]

    y = [
        row["Mean_Accuracy"]
        for row in layer_data
    ]

    errors = [
        row["Std_Accuracy"]
        for row in layer_data
    ]

    plt.figure(figsize=(8, 5))

    plt.errorbar(
        x,
        y,
        yerr=errors,
        marker="o",
        capsize=4
    )

    plt.xlabel("Bernoulli Fault Probability (%)")
    plt.ylabel("Final CIFAR-10 Test Accuracy (%)")
    plt.title(f"VGG7 - {layer_name} Weight Fault Injection")

    plt.xlim(0, 20)
    plt.ylim(0, 100)

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{layer_name.lower()}_accuracy.svg",
        format="svg"
    )

    plt.close()


# ============================================================
# 11. Final report
# ============================================================

print("\n" + "=" * 60)
print("ALL EXPERIMENTS COMPLETED")
print("=" * 60)

print(f"Baseline accuracy: {baseline_accuracy:.2f}%")
print(f"Raw results: {raw_csv}")
print(f"Summary: {summary_csv}")
print(f"Plots saved in: {RESULTS_DIR}")