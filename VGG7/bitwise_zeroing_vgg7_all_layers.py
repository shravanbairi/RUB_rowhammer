import csv
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from vgg7 import VGG7


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT = BASE_DIR / "vgg7_cifar10_augmented.pt"
DATA_DIR = BASE_DIR / "data"

RESULTS_DIR = BASE_DIR / "bitwise_zeroing_vgg7_all_layers"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 128
WORKERS = 2

NUM_BITS = 8  # simulated weight precision (uint8)

# Probability (in %) that each individual 1-bit of an 8-bit weight is cleared to 0.
# NOTE: this is per BIT, so a weight is hit far more often than in whole-weight
# zeroing. Adjust after you see the first runs.
FAULT_LEVELS = [0, 0.1, 0.5, 1, 2.5, 5, 10,12,14,16,18,20]

SEEDS = [
    7, 21, 42, 100, 123,
    256, 512, 777, 999, 1024,
    1337, 2024, 2025, 3141, 4096,
    5000, 6789, 8192, 9001, 12345
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. Bitwise zeroing (1 -> 0 only) on simulated 8-bit weights
# ============================================================

def quantize_uint8(w):
    """Per-tensor unsigned quantization to 0..255. Returns (q, mn, scale)."""
    mn, mx = w.min(), w.max()
    scale = ((mx - mn) / 255).clamp(min=1e-12)
    q = ((w - mn) / scale).round().clamp(0, 255).to(torch.uint8)
    return q, mn, scale


def dequantize_uint8(q, mn, scale):
    return q.float() * scale + mn


def zero_bits_8bit(w, p, generator):
    """
    Quantize w to uint8, clear each bit independently with probability p
    (a 0 bit stays 0, so only 1 -> 0 faults happen), dequantize.
    Returns (faulty_weights, number_of_weights_that_changed).
    """
    q, mn, scale = quantize_uint8(w)

    mask = torch.zeros_like(q)
    for i in range(NUM_BITS):
        hit = torch.rand(q.shape, device=w.device, generator=generator) < p
        mask |= hit.to(torch.uint8) << i

    q_faulty = q & ~mask
    changed = (q_faulty != q).sum().item()

    return dequantize_uint8(q_faulty, mn, scale), changed


def self_test():
    """Quick sanity checks. Run with:  python this_script.py --selftest"""
    g = torch.Generator(device=DEVICE)
    g.manual_seed(0)
    w = torch.randn(1000, device=DEVICE)

    # p = 0: only quantization error, at most half a quantization step
    out0, changed0 = zero_bits_8bit(w, 0.0, g)
    _, _, scale = quantize_uint8(w)
    max_err = (out0 - w).abs().max().item()
    print(f"p=0: changed={changed0}, max error={max_err:.6f}, half step={scale.item() / 2:.6f}")
    assert changed0 == 0
    assert max_err <= scale.item() / 2 + 1e-6

    # p = 1: every bit cleared -> every weight becomes the layer minimum
    out1, _ = zero_bits_8bit(w, 1.0, g)
    print(f"p=1: unique values={out1.unique().numel()}, min of w={w.min().item():.6f}, out={out1[0].item():.6f}")
    assert out1.unique().numel() == 1
    assert torch.isclose(out1[0], w.min(), atol=1e-5)

    print("Self-test passed.")


if "--selftest" in sys.argv:
    self_test()
    sys.exit(0)


print(f"Device: {DEVICE}")


# ============================================================
# 3. CIFAR-10 test dataset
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
# 4. Load trained VGG7 model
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
# 5. Layers and accuracy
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
# 6. Baselines: float32 and 8-bit quantized (no faults)
# ============================================================

print("\nMeasuring baseline accuracy (float32)...")
baseline_accuracy = measure_accuracy(model, test_loader)
print(f"Float32 baseline: {baseline_accuracy:.2f}%")

original_state = {
    name: layer.weight.detach().clone() for name, layer in layers.items()
}

# Quantize ALL layers to 8-bit, no faults, to see the cost of quantization alone
with torch.no_grad():
    for name, layer in layers.items():
        q, mn, scale = quantize_uint8(original_state[name])
        layer.weight.copy_(dequantize_uint8(q, mn, scale))

quantized_baseline = measure_accuracy(model, test_loader)
print(f"8-bit quantized baseline (all layers, no faults): {quantized_baseline:.2f}%")

with torch.no_grad():
    for name, layer in layers.items():
        layer.weight.copy_(original_state[name])


# ============================================================
# 7. Bitwise zeroing experiment
# ============================================================

raw_csv = RESULTS_DIR / "bitwise_zeroing_raw.csv"

raw_fields = [
    "Layer",
    "Bit_Fault_Probability_Percent",
    "Trial",
    "Seed",
    "Weights_Changed_Percentage",
    "Final_Test_Accuracy"
]

all_results = []

total_trials = len(layers) * len(FAULT_LEVELS) * len(SEEDS)
completed_trials = 0

print("\nStarting bitwise zeroing experiments...")
print(f"Layers: {len(layers)} | Fault levels: {FAULT_LEVELS} | Seeds: {len(SEEDS)}")
print(f"Total trials: {total_trials}")

with open(raw_csv, "w", newline="") as file:

    writer = csv.DictWriter(file, fieldnames=raw_fields)
    writer.writeheader()

    for layer_name, layer in layers.items():

        print("\n" + "=" * 60)
        print(f"Testing layer: {layer_name}")
        print("=" * 60)

        original_weights = original_state[layer_name]
        number_of_weights = original_weights.numel()

        for fault_percent in FAULT_LEVELS:

            probability = fault_percent / 100.0

            print(f"\n{layer_name}: bit fault probability = {fault_percent}%")

            for trial, seed in enumerate(SEEDS, start=1):

                generator = torch.Generator(device=DEVICE)
                generator.manual_seed(seed)

                # Faults are applied to a fresh copy of the ORIGINAL weights every trial
                with torch.no_grad():
                    faulty, changed = zero_bits_8bit(
                        original_weights, probability, generator
                    )
                    layer.weight.copy_(faulty)

                changed_percentage = 100.0 * changed / number_of_weights

                accuracy = measure_accuracy(model, test_loader)

                result = {
                    "Layer": layer_name,
                    "Bit_Fault_Probability_Percent": fault_percent,
                    "Trial": trial,
                    "Seed": seed,
                    "Weights_Changed_Percentage": changed_percentage,
                    "Final_Test_Accuracy": accuracy
                }

                all_results.append(result)
                writer.writerow(result)
                file.flush()

                completed_trials += 1

                print(
                    f"Trial {trial}/{len(SEEDS)} | "
                    f"Accuracy: {accuracy:.2f}% | "
                    f"Progress: {completed_trials}/{total_trials}"
                )

        # Restore original weights before the next layer
        with torch.no_grad():
            layer.weight.copy_(original_weights)

        print(f"Finished {layer_name}.")


# ============================================================
# 8. Mean and standard deviation
# ============================================================

summary = []

for layer_name in layers:
    for fault_percent in FAULT_LEVELS:

        accuracies = [
            row["Final_Test_Accuracy"]
            for row in all_results
            if row["Layer"] == layer_name
            and row["Bit_Fault_Probability_Percent"] == fault_percent
        ]

        summary.append({
            "Layer": layer_name,
            "Bit_Fault_Probability_Percent": fault_percent,
            "Mean_Accuracy": statistics.mean(accuracies),
            "Std_Accuracy": (
                statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
            )
        })

summary_csv = RESULTS_DIR / "bitwise_zeroing_summary.csv"

with open(summary_csv, "w", newline="") as file:
    fields = ["Layer", "Bit_Fault_Probability_Percent", "Mean_Accuracy", "Std_Accuracy"]
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary)


# ============================================================
# 9. Plots
# ============================================================

x_max = max(FAULT_LEVELS)

plt.figure(figsize=(11, 7))

for layer_name in layers:
    data = [row for row in summary if row["Layer"] == layer_name]
    plt.errorbar(
        [r["Bit_Fault_Probability_Percent"] for r in data],
        [r["Mean_Accuracy"] for r in data],
        yerr=[r["Std_Accuracy"] for r in data],
        marker="o",
        capsize=3,
        label=layer_name
    )

plt.axhline(quantized_baseline, linestyle="--", color="gray", label="8-bit baseline")
plt.xlabel("Bit Fault Probability, 1 -> 0 (%)")
plt.ylabel("Final CIFAR-10 Test Accuracy (%)")
plt.title("VGG7: Layer-wise Bitwise Zeroing (8-bit weights)")
plt.xlim(0, x_max)
plt.ylim(0, 100)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "all_layers_accuracy.svg", format="svg")
plt.savefig(RESULTS_DIR / "all_layers_accuracy.pdf", format="pdf")
plt.close()

for layer_name in layers:
    data = [row for row in summary if row["Layer"] == layer_name]

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        [r["Bit_Fault_Probability_Percent"] for r in data],
        [r["Mean_Accuracy"] for r in data],
        yerr=[r["Std_Accuracy"] for r in data],
        marker="o",
        capsize=4
    )
    plt.axhline(quantized_baseline, linestyle="--", color="gray")
    plt.xlabel("Bit Fault Probability, 1 -> 0 (%)")
    plt.ylabel("Final CIFAR-10 Test Accuracy (%)")
    plt.title(f"VGG7 - {layer_name} Bitwise Zeroing")
    plt.xlim(0, x_max)
    plt.ylim(0, 100)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{layer_name.lower()}_accuracy.svg", format="svg")
    plt.close()


# ============================================================
# 10. Final report
# ============================================================

print("\n" + "=" * 60)
print("ALL EXPERIMENTS COMPLETED")
print("=" * 60)
print(f"Float32 baseline:        {baseline_accuracy:.2f}%")
print(f"8-bit quantized baseline: {quantized_baseline:.2f}%")
print(f"Raw results: {raw_csv}")
print(f"Summary: {summary_csv}")
print(f"Plots saved in: {RESULTS_DIR}")