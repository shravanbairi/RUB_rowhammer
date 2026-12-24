"""
VGG3 on FashionMNIST: train, then per-layer 8-bit bitwise zeroing (1 -> 0 only).

Same method as bitwise_zeroing_vgg7_all_layers.py:
  quantize a layer's weights to uint8, clear each bit with probability p,
  dequantize, measure test accuracy, restore the original weights.

Put this file in ~/Row_hammer_RUB (next to the data/ folder) and run:
    python3 vgg3_bitwise.py              # trains if no checkpoint exists, then sweeps
    python3 vgg3_bitwise.py --retrain    # force retraining
"""
import csv
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
CHECKPOINT = BASE_DIR / "vgg3_fashionmnist.pt"

RESULTS_DIR = BASE_DIR / "results" / "bitwise_zeroing"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# training
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0005

# fault injection
NUM_BITS = 8
FAULT_LEVELS = [0, 0.1, 0.5, 1, 2.5, 5, 10, 12, 14, 16, 18, 20]   # % per bit
SEEDS = [
    7, 21, 42, 100, 123,
    256, 512, 777, 999, 1024,
    1337, 2024, 2025, 3141, 4096,
    5000, 6789, 8192, 9001, 12345
]

FMNIST_MEAN, FMNIST_STD = (0.2860,), (0.3530,)

print(f"Device: {DEVICE}")


# ============================================================
# 2. Model (ASSUMED architecture: 3 weight layers, VGG7 style)
# ============================================================

class VGG3(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)
        self.activation = nn.Hardtanh()

        self.fc1 = nn.Linear(128 * 7 * 7, num_classes, bias=False)

    def forward(self, x):
        x = self.pool(self.conv1(x))        # 28x28 -> 14x14
        x = self.activation(self.bn1(x))

        x = self.pool(self.conv2(x))        # 14x14 -> 7x7
        x = self.activation(self.bn2(x))

        x = torch.flatten(x, 1)
        return self.fc1(x)


# ============================================================
# 3. Data
# ============================================================

train_tf = transforms.Compose([
    transforms.RandomCrop(28, padding=2),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(FMNIST_MEAN, FMNIST_STD),
])
eval_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(FMNIST_MEAN, FMNIST_STD),
])

train_aug = datasets.FashionMNIST(root=DATA_DIR, train=True, download=True, transform=train_tf)
train_eval = datasets.FashionMNIST(root=DATA_DIR, train=True, download=True, transform=eval_tf)
test_set = datasets.FashionMNIST(root=DATA_DIR, train=False, download=True, transform=eval_tf)

split_gen = torch.Generator().manual_seed(42)
indices = torch.randperm(len(train_aug), generator=split_gen).tolist()

train_loader = DataLoader(Subset(train_aug, indices[:55000]), batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=2)
val_loader = DataLoader(Subset(train_eval, indices[55000:]), batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=2)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2,
                         pin_memory=(DEVICE.type == "cuda"))


def measure_accuracy(model, loader):
    correct, total = 0, 0
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            correct += (model(images).argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


# ============================================================
# 4. Training (only if needed)
# ============================================================

torch.manual_seed(42)
model = VGG3(num_classes=10).to(DEVICE)

if "--retrain" in sys.argv or not CHECKPOINT.exists():
    print("\nTraining VGG3 on FashionMNIST...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_acc = measure_accuracy(model, val_loader)
        print(f"Epoch {epoch:2d}/{EPOCHS} | val acc {val_acc:.2f} %")
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), CHECKPOINT)

    print(f"Best validation accuracy: {best_val:.2f} %  -> saved {CHECKPOINT.name}")

model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True))
model.eval()


# ============================================================
# 5. Bitwise zeroing (1 -> 0 only) on simulated 8-bit weights
# ============================================================

def quantize_uint8(w):
    mn, mx = w.min(), w.max()
    scale = ((mx - mn) / 255).clamp(min=1e-12)
    q = ((w - mn) / scale).round().clamp(0, 255).to(torch.uint8)
    return q, mn, scale


def dequantize_uint8(q, mn, scale):
    return q.float() * scale + mn


def zero_bits_8bit(w, p, generator):
    q, mn, scale = quantize_uint8(w)
    mask = torch.zeros_like(q)
    for i in range(NUM_BITS):
        hit = torch.rand(q.shape, device=w.device, generator=generator) < p
        mask |= hit.to(torch.uint8) << i
    q_faulty = q & ~mask
    changed = (q_faulty != q).sum().item()
    return dequantize_uint8(q_faulty, mn, scale), changed


# ============================================================
# 6. Baselines
# ============================================================

layers = {"Conv1": model.conv1, "Conv2": model.conv2, "FC1": model.fc1}

baseline_accuracy = measure_accuracy(model, test_loader)
print(f"\nFloat32 test accuracy: {baseline_accuracy:.2f} %")

original_state = {n: l.weight.detach().clone() for n, l in layers.items()}

with torch.no_grad():
    for n, l in layers.items():
        q, mn, scale = quantize_uint8(original_state[n])
        l.weight.copy_(dequantize_uint8(q, mn, scale))
quantized_baseline = measure_accuracy(model, test_loader)
print(f"8-bit quantized test accuracy (all layers, no faults): {quantized_baseline:.2f} %")

with torch.no_grad():
    for n, l in layers.items():
        l.weight.copy_(original_state[n])


# ============================================================
# 7. Sweep
# ============================================================

raw_csv = RESULTS_DIR / "bitwise_zeroing_raw.csv"
raw_fields = ["Layer", "Bit_Fault_Probability_Percent", "Trial", "Seed",
              "Weights_Changed_Percentage", "Final_Test_Accuracy"]

all_results = []
total_trials = len(layers) * len(FAULT_LEVELS) * len(SEEDS)
completed = 0
print(f"\nSweep: {len(layers)} layers x {len(FAULT_LEVELS)} levels x {len(SEEDS)} seeds = {total_trials} trials")

with open(raw_csv, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=raw_fields)
    writer.writeheader()

    for layer_name, layer in layers.items():
        print(f"\n=== {layer_name} ===")
        original_weights = original_state[layer_name]
        n_weights = original_weights.numel()

        for fault_percent in FAULT_LEVELS:
            probability = fault_percent / 100.0

            for trial, seed in enumerate(SEEDS, start=1):
                generator = torch.Generator(device=DEVICE)
                generator.manual_seed(seed)

                with torch.no_grad():
                    faulty, changed = zero_bits_8bit(original_weights, probability, generator)
                    layer.weight.copy_(faulty)

                accuracy = measure_accuracy(model, test_loader)

                row = {
                    "Layer": layer_name,
                    "Bit_Fault_Probability_Percent": fault_percent,
                    "Trial": trial,
                    "Seed": seed,
                    "Weights_Changed_Percentage": 100.0 * changed / n_weights,
                    "Final_Test_Accuracy": accuracy,
                }
                all_results.append(row)
                writer.writerow(row)
                file.flush()
                completed += 1

            print(f"{layer_name} @ {fault_percent}% per bit done ({completed}/{total_trials})")

        with torch.no_grad():
            layer.weight.copy_(original_weights)


# ============================================================
# 8. Summary and plot
# ============================================================

summary = []
for layer_name in layers:
    for fault_percent in FAULT_LEVELS:
        accs = [r["Final_Test_Accuracy"] for r in all_results
                if r["Layer"] == layer_name
                and r["Bit_Fault_Probability_Percent"] == fault_percent]
        summary.append({
            "Layer": layer_name,
            "Bit_Fault_Probability_Percent": fault_percent,
            "Mean_Accuracy": statistics.mean(accs),
            "Std_Accuracy": statistics.stdev(accs) if len(accs) > 1 else 0.0,
        })

summary_csv = RESULTS_DIR / "bitwise_zeroing_summary.csv"
with open(summary_csv, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=["Layer", "Bit_Fault_Probability_Percent",
                                              "Mean_Accuracy", "Std_Accuracy"])
    writer.writeheader()
    writer.writerows(summary)

plt.figure(figsize=(10, 6))
for layer_name in layers:
    data = [r for r in summary if r["Layer"] == layer_name]
    plt.errorbar([r["Bit_Fault_Probability_Percent"] for r in data],
                 [r["Mean_Accuracy"] for r in data],
                 yerr=[r["Std_Accuracy"] for r in data],
                 marker="o", capsize=3, label=layer_name)
plt.axhline(quantized_baseline, linestyle="--", color="gray", label="8-bit baseline")
plt.xlabel("Bit Fault Probability, 1 -> 0 (%)")
plt.ylabel("FashionMNIST Test Accuracy (%)")
plt.title("VGG3: Layer-wise Bitwise Zeroing (8-bit weights)")
plt.xlim(0, max(FAULT_LEVELS))
plt.ylim(0, 100)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "all_layers_accuracy.svg", format="svg")
plt.savefig(RESULTS_DIR / "all_layers_accuracy.pdf", format="pdf")
plt.close()

print("\n" + "=" * 50)
print("ALL EXPERIMENTS COMPLETED")
print("=" * 50)
print(f"Float32 baseline:         {baseline_accuracy:.2f} %")
print(f"8-bit quantized baseline: {quantized_baseline:.2f} %")
print(f"Results: {RESULTS_DIR}")