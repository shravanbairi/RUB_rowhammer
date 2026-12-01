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

TARGET_LAYER = "Conv1"          # the only layer that gets faults

RESULTS_DIR = BASE_DIR / "bernoulli_vgg7_conv1"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 1000               # inference only, so a bigger batch is fine
WORKERS = 2

# Dense fault sweep, in percent. 0 to 20 in steps of 0.25 = 81 points.
# Make STEP smaller for even more points, larger for a faster run.
MAX_FAULT = 20.0
STEP = 0.25
FAULT_LEVELS = [round(i * STEP, 4) for i in range(int(MAX_FAULT / STEP) + 1)]

# Repeated experiments per fault level (more seeds = smoother mean, narrower band)
SEEDS = [
    7, 21, 42, 100, 123,
    256, 512, 777, 999, 1024,
    1337, 2024, 2025, 3141, 4096,
    5000, 6789, 8192, 9001, 12345
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ============================================================
# 2. CIFAR-10 test set, cached on the device once
# ============================================================
# Loading the whole test set (10,000 images, ~120 MB) onto the GPU once
# avoids re-running the DataLoader for every trial, which is what makes a
# dense sweep (81 levels x 20 seeds) practical.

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

loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=WORKERS
)

images_list, labels_list = [], []
for images, labels in loader:
    images_list.append(images)
    labels_list.append(labels)

test_images = torch.cat(images_list).to(DEVICE)
test_labels = torch.cat(labels_list).to(DEVICE)
print(f"Cached {test_images.size(0)} test images on {DEVICE}")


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

layer = layers[TARGET_LAYER]


# ============================================================
# 4. Accuracy measurement (on the cached tensors)
# ============================================================

def measure_accuracy():
    correct = 0
    total = test_labels.size(0)

    with torch.inference_mode():
        for start in range(0, total, BATCH_SIZE):
            batch = test_images[start:start + BATCH_SIZE]
            targets = test_labels[start:start + BATCH_SIZE]
            predictions = model(batch).argmax(dim=1)
            correct += (predictions == targets).sum().item()

    return 100.0 * correct / total


print("\nMeasuring baseline accuracy...")
baseline_accuracy = measure_accuracy()
print(f"Baseline final test accuracy: {baseline_accuracy:.2f}%")


# ============================================================
# 5. Bernoulli fault injection on the target layer only
# ============================================================

raw_csv = RESULTS_DIR / f"bernoulli_{TARGET_LAYER.lower()}_raw.csv"

raw_fields = [
    "Layer",
    "Fault_Probability_Percent",
    "Trial",
    "Seed",
    "Injected_Zero_Percentage",
    "Final_Test_Accuracy"
]

all_results = []

total_trials = len(FAULT_LEVELS) * len(SEEDS)
completed_trials = 0

print(f"\nLayer under test: {TARGET_LAYER}")
print(f"Fault levels: {len(FAULT_LEVELS)} points from {FAULT_LEVELS[0]}% to {FAULT_LEVELS[-1]}%")
print(f"Seeds per level: {len(SEEDS)}")
print(f"Total trials: {total_trials}")

# Keep the original trained weights so every trial starts clean
original_weights = layer.weight.detach().clone()
number_of_weights = original_weights.numel()

with open(raw_csv, "w", newline="") as file:

    writer = csv.DictWriter(file, fieldnames=raw_fields)
    writer.writeheader()

    for fault_percent in FAULT_LEVELS:

        probability = fault_percent / 100.0
        level_accuracies = []

        for trial, seed in enumerate(SEEDS, start=1):

            # Restore the original trained weights
            with torch.no_grad():
                layer.weight.copy_(original_weights)

            # Reproducible random generator
            generator = torch.Generator(device=DEVICE)
            generator.manual_seed(seed)

            # Independent Bernoulli fault mask: True = keep, False = zero fault
            random_values = torch.rand(
                original_weights.shape,
                device=DEVICE,
                generator=generator
            )
            keep_mask = random_values >= probability

            with torch.no_grad():
                layer.weight.copy_(original_weights * keep_mask)

            injected_count = (~keep_mask).sum().item()
            injected_percentage = 100.0 * injected_count / number_of_weights

            accuracy = measure_accuracy()
            level_accuracies.append(accuracy)

            result = {
                "Layer": TARGET_LAYER,
                "Fault_Probability_Percent": fault_percent,
                "Trial": trial,
                "Seed": seed,
                "Injected_Zero_Percentage": injected_percentage,
                "Final_Test_Accuracy": accuracy
            }

            all_results.append(result)
            writer.writerow(result)
            completed_trials += 1

        # Save progress after every fault level
        file.flush()

        print(
            f"Fault {fault_percent:6.2f}% | "
            f"mean acc {statistics.mean(level_accuracies):6.2f}% | "
            f"progress {completed_trials}/{total_trials}"
        )

# Restore the original weights at the end
with torch.no_grad():
    layer.weight.copy_(original_weights)


# ============================================================
# 6. Mean and standard deviation per fault level
# ============================================================

summary = []

for fault_percent in FAULT_LEVELS:

    accuracies = [
        row["Final_Test_Accuracy"]
        for row in all_results
        if row["Fault_Probability_Percent"] == fault_percent
    ]

    summary.append({
        "Layer": TARGET_LAYER,
        "Fault_Probability_Percent": fault_percent,
        "Mean_Accuracy": statistics.mean(accuracies),
        "Std_Accuracy": statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
    })

summary_csv = RESULTS_DIR / f"bernoulli_{TARGET_LAYER.lower()}_summary.csv"

with open(summary_csv, "w", newline="") as file:
    fields = ["Layer", "Fault_Probability_Percent", "Mean_Accuracy", "Std_Accuracy"]
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary)


# ============================================================
# 7. Plot: smooth mean line with a shaded +/- 1 std band
# ============================================================
# The line is the measured mean, with no artificial smoothing. It looks
# smooth because there are many fault levels and many seeds per level.

x = [row["Fault_Probability_Percent"] for row in summary]
mean = [row["Mean_Accuracy"] for row in summary]
std = [row["Std_Accuracy"] for row in summary]

lower = [max(0.0, m - s) for m, s in zip(mean, std)]
upper = [min(100.0, m + s) for m, s in zip(mean, std)]

plt.figure(figsize=(9, 6))

plt.fill_between(x, lower, upper, alpha=0.25, label="±1 std over seeds")
plt.plot(x, mean, linewidth=2, label=f"{TARGET_LAYER} mean accuracy")
plt.axhline(baseline_accuracy, linestyle="--", linewidth=1,
            label=f"Baseline ({baseline_accuracy:.2f}%)")

plt.xlabel("Bernoulli Fault Probability (%)")
plt.ylabel("Final CIFAR-10 Test Accuracy (%)")
plt.title(f"VGG7: {TARGET_LAYER} Weight Fault Injection")

plt.xlim(0, MAX_FAULT)
plt.ylim(0, 100)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(RESULTS_DIR / f"{TARGET_LAYER.lower()}_accuracy.svg", format="svg")
plt.savefig(RESULTS_DIR / f"{TARGET_LAYER.lower()}_accuracy.pdf", format="pdf")
plt.savefig(RESULTS_DIR / f"{TARGET_LAYER.lower()}_accuracy.png", format="png", dpi=200)
plt.close()


# ============================================================
# 8. Final report
# ============================================================

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED")
print("=" * 60)
print(f"Baseline accuracy: {baseline_accuracy:.2f}%")
print(f"Raw results: {raw_csv}")
print(f"Summary: {summary_csv}")
print(f"Plots saved in: {RESULTS_DIR}")