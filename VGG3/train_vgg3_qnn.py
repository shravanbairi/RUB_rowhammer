import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Import the repository's original quantised layers.
REPO_PYTHON = Path(__file__).resolve().parent.parent / "BNN-QNN-ErrorEvaluation" / "code" / "python"
sys.path.insert(0, str(REPO_PYTHON))

# Import torch before the CUDA extensions.
import quantization
from QuantizedNN import (
    QuantizedConv2d,
    QuantizedLinear,
    quantize,
    check_quantization,
)
import torch.nn.functional as F


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT = BASE_DIR / "vgg3_fashionmnist.pt"
DATA_DIR = BASE_DIR.parent / "data"

FMNIST_MEAN = (0.2860,)
FMNIST_STD = (0.3530,)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------
# Repository-compatible signed quantisation
# ------------------------------------------------------------

class RepositoryQuantisation:
    def __init__(self, bits):
        self.bits = bits

    def applyQuantization(self, tensor):
        x = tensor.detach().clone().contiguous().float()

        if not x.is_cuda:
            raise RuntimeError("Repository quantisation requires CUDA tensors.")

        x_min = x.min().item()
        x_max = x.max().item()

        # The CUDA extension divides by (max - min).
        if x_min == x_max:
            return torch.zeros_like(x)

        # unsigned_flag=0 selects signed offset-binary codes.
        return quantization.quantize(
            x, x_min, x_max, self.bits, 0
        )


# ------------------------------------------------------------
# Original FP32 VGG3 architecture
# ------------------------------------------------------------

class VGG3Float(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)
        self.activation = nn.Hardtanh()

        self.fc1 = nn.Linear(128 * 7 * 7, 10, bias=False)

    def forward(self, x):
        x = self.pool(self.conv1(x))
        x = self.activation(self.bn1(x))

        x = self.pool(self.conv2(x))
        x = self.activation(self.bn2(x))

        x = torch.flatten(x, 1)
        return self.fc1(x)


# ------------------------------------------------------------
# Same architecture, using repository QNN layers
# ------------------------------------------------------------
class FixedQuantizedLinear(QuantizedLinear):
    """
    Corrected version of the repository QuantizedLinear.
    Handles bias=False correctly without modifying the official source.
    """

    def forward(self, input):
        if check_quantization(
            self.quantize_train,
            self.quantize_eval,
            self.training
        ):
            quantized_weight = quantize(
                self.weight, self.quantization
            )
        else:
            quantized_weight = self.weight

        if self.error_model is not None:
            quantized_weight = self.error_model.applyErrorModel(
                quantized_weight
            )

        if self.bias is None:
            return F.linear(input, quantized_weight, None)

        if check_quantization(
            self.quantize_train,
            self.quantize_eval,
            self.training
        ):
            quantized_bias = quantize(
                self.bias, self.quantization
            )
        else:
            quantized_bias = self.bias

        if self.error_model is not None:
            quantized_bias = self.error_model.applyErrorModel(
                quantized_bias
            )

        return F.linear(input, quantized_weight, quantized_bias)

class VGG3QNN(nn.Module):
    def __init__(self, bits):
        super().__init__()

        qmethod = RepositoryQuantisation(bits)

        self.conv1 = QuantizedConv2d(
            1, 64, kernel_size=3, padding=1,
            bias=False, quantization=qmethod
        )
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = QuantizedConv2d(
            64, 128, kernel_size=3, padding=1,
            bias=False, quantization=qmethod
        )
        self.bn2 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)
        self.activation = nn.Hardtanh()

        self.fc1 = FixedQuantizedLinear(
            128 * 7 * 7, 10,
            bias=False, quantization=qmethod
        )

        # Learnable output scale, following the repository's QNN design.
        self.scale = nn.Parameter(torch.tensor([1e-3]))

    def forward(self, x):
        x = self.pool(self.conv1(x))
        x = self.activation(self.bn1(x))

        x = self.pool(self.conv2(x))
        x = self.activation(self.bn2(x))

        x = torch.flatten(x, 1)
        x = self.fc1(x)

        return self.scale * x


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

def make_loaders(batch_size, workers, seed):
    train_transform = transforms.Compose([
        transforms.RandomCrop(28, padding=2),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(FMNIST_MEAN, FMNIST_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(FMNIST_MEAN, FMNIST_STD),
    ])

    train_aug = datasets.FashionMNIST(
        root=DATA_DIR, train=True, download=True,
        transform=train_transform
    )
    train_eval = datasets.FashionMNIST(
        root=DATA_DIR, train=True, download=True,
        transform=eval_transform
    )
    test_set = datasets.FashionMNIST(
        root=DATA_DIR, train=False, download=True,
        transform=eval_transform
    )

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(
        len(train_aug), generator=generator
    ).tolist()

    train_set = Subset(train_aug, indices[:55000])
    val_set = Subset(train_eval, indices[55000:])

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader


# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

@torch.inference_mode()
def evaluate(model, loader, device, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, default=4, choices=[2, 4, 8])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--scale-lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This experiment requires the repository CUDA extensions.")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    set_seed(args.seed)

    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Quantisation: signed {args.bits}-bit")
    print("Fault injection: DISABLED")

    output_dir = BASE_DIR / "results" / f"{args.bits}bit"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load the original pretrained FP32 checkpoint.
    checkpoint_state = torch.load(
        CHECKPOINT, map_location="cpu", weights_only=True
    )

    if isinstance(checkpoint_state, dict) and "state_dict" in checkpoint_state:
        checkpoint_state = checkpoint_state["state_dict"]

    fp32_model = VGG3Float().to(device)
    fp32_model.load_state_dict(checkpoint_state, strict=True)

    train_loader, val_loader, test_loader = make_loaders(
        args.batch_size, args.workers, args.seed
    )

    criterion = nn.CrossEntropyLoss()

    # Record the original FP32 baseline before QNN fine-tuning.
    fp32_test_loss, fp32_test_acc = evaluate(
        fp32_model, test_loader, device, criterion
    )
    print(
        f"\nOriginal FP32 test accuracy: {fp32_test_acc:.2f}% "
        f"| loss: {fp32_test_loss:.5f}"
    )

    # Initialise the QNN model and transfer all original parameters.
    qnn_model = VGG3QNN(args.bits).to(device)

    missing, unexpected = qnn_model.load_state_dict(
        checkpoint_state, strict=False
    )

    if missing != ["scale"] or unexpected:
        raise RuntimeError(
            f"Unexpected checkpoint transfer result. "
            f"Missing keys: {missing}; unexpected keys: {unexpected}"
        )

    print("Checkpoint transfer: successful")
    print("Transferred: conv1, bn1, conv2, bn2, fc1")
    print(f"New QNN output scale initial value: {qnn_model.scale.item():.6g}")

    # Separate learning rates: pretrained weights vs. output scale.
    scale_params = [qnn_model.scale]
    other_params = [
        p for name, p in qnn_model.named_parameters()
        if name != "scale"
    ]

    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": scale_params, "lr": args.scale_lr},
        ],
        weight_decay=1e-5
    )

    if args.smoke_test:
        qnn_model.train()
        images, labels = next(iter(train_loader))
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = qnn_model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite smoke-test loss: {loss.item()}")

        loss.backward()

        for name in ("conv1.weight", "conv2.weight", "fc1.weight", "scale"):
            parameter = dict(qnn_model.named_parameters())[name]
            if parameter.grad is None:
                raise RuntimeError(f"No gradient for {name}")
            if not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Non-finite gradient for {name}")

            print(
                f"{name}: gradient OK "
                f"(norm={parameter.grad.norm().item():.6g})"
            )

        optimizer.step()
        torch.cuda.synchronize()

        print(f"\nSmoke test passed. Batch loss: {loss.item():.5f}")
        print("No training checkpoint was saved.")
        return

    # Training configuration.
    config = vars(args).copy()
    config.update({
        "checkpoint": str(CHECKPOINT),
        "architecture": "original VGG3: 1-64-128-10",
        "quantisation": "repository signed offset-binary CUDA quantisation",
        "fault_injection": False,
        "training_method": "pretrained QNN fine-tuning with STE",
        "fp32_test_accuracy": fp32_test_acc,
        "device": torch.cuda.get_device_name(0),
    })

    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_val_acc = -1.0
    history_path = output_dir / "training_log.csv"

    with open(history_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=[
                "epoch", "train_loss", "val_loss", "val_accuracy",
                "weight_lr", "scale_lr", "scale_value"
            ]
        )
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            qnn_model.train()
            running_loss = 0.0
            samples = 0

            for batch_idx, (images, labels) in enumerate(train_loader, start=1):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                logits = qnn_model(images)
                loss = criterion(logits, labels)

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss at epoch {epoch}, batch {batch_idx}"
                    )

                loss.backward()
                optimizer.step()

                running_loss += loss.item() * labels.size(0)
                samples += labels.size(0)

            train_loss = running_loss / samples
            val_loss, val_acc = evaluate(
                qnn_model, val_loader, device, criterion
            )

            scheduler.step()

            weight_lr = optimizer.param_groups[0]["lr"]
            scale_lr = optimizer.param_groups[1]["lr"]
            scale_value = qnn_model.scale.item()

            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train loss {train_loss:.5f} | "
                f"val loss {val_loss:.5f} | "
                f"val acc {val_acc:.2f}% | "
                f"scale {scale_value:.6g}"
            )

            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "weight_lr": weight_lr,
                "scale_lr": scale_lr,
                "scale_value": scale_value,
            })
            csvfile.flush()

            if val_acc > best_val_acc:
                best_val_acc = val_acc

                torch.save({
                    "model_state_dict": qnn_model.state_dict(),
                    "bits": args.bits,
                    "epoch": epoch,
                    "best_val_accuracy": best_val_acc,
                    "fp32_test_accuracy": fp32_test_acc,
                    "config": config,
                }, output_dir / "best_model.pt")

                print("  Saved new best checkpoint.")

    # Save the final epoch separately.
    torch.save({
        "model_state_dict": qnn_model.state_dict(),
        "bits": args.bits,
        "epochs": args.epochs,
        "best_val_accuracy": best_val_acc,
        "config": config,
    }, output_dir / "final_model.pt")

    # Evaluate the best checkpoint on the held-out test set.
    best_checkpoint = torch.load(
        output_dir / "best_model.pt",
        map_location=device,
        weights_only=False
    )
    qnn_model.load_state_dict(best_checkpoint["model_state_dict"])

    qnn_test_loss, qnn_test_acc = evaluate(
        qnn_model, test_loader, device, criterion
    )

    summary = {
        "bits": args.bits,
        "fp32_test_accuracy": fp32_test_acc,
        "qnn_test_accuracy": qnn_test_acc,
        "qnn_test_loss": qnn_test_loss,
        "best_validation_accuracy": best_val_acc,
        "best_epoch": best_checkpoint["epoch"],
        "accuracy_difference_percentage_points": qnn_test_acc - fp32_test_acc,
    }

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n========== FINAL RESULTS ==========")
    print(f"FP32 test accuracy: {fp32_test_acc:.2f}%")
    print(f"{args.bits}-bit QNN test accuracy: {qnn_test_acc:.2f}%")
    print(f"Difference: {qnn_test_acc - fp32_test_acc:+.2f} percentage points")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Best epoch: {best_checkpoint['epoch']}")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()
