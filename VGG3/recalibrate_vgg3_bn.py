import json
from pathlib import Path

import torch
import torch.nn as nn

from train_vgg3_qnn import VGG3QNN, make_loaders


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "bn_recalibration"

BITS_LIST = [4, 8]


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def load_model(bits):
    path = RESULTS_DIR / f"{bits}bit" / "best_model.pt"

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False,
    )

    model = VGG3QNN(bits).to(DEVICE)
    model.load_state_dict(extract_state_dict(checkpoint), strict=False)
    model.eval()

    return model, path


def evaluate(model, loader):
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss(reduction="sum")

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            logits = model(images)
            total_loss += criterion(logits, labels).item()

            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()

    return {
        "accuracy": 100.0 * correct / total,
        "loss": total_loss / total,
        "samples": total,
    }


def get_bn_stats(model):
    results = {}

    for name in ("bn1", "bn2"):
        bn = getattr(model, name)

        results[name] = {
            "running_mean_mean": bn.running_mean.mean().item(),
            "running_var_mean": bn.running_var.mean().item(),
            "running_var_min": bn.running_var.min().item(),
            "running_var_max": bn.running_var.max().item(),
            "num_batches_tracked": bn.num_batches_tracked.item(),
        }

    return results


def recalibrate_batchnorm(model, train_loader):
    bn_layers = [
        module
        for module in model.modules()
        if isinstance(module, nn.BatchNorm2d)
    ]

    if not bn_layers:
        raise RuntimeError("No BatchNorm2d layers found.")

    # Reset the running statistics and use cumulative batch averaging.
    original_momenta = [bn.momentum for bn in bn_layers]

    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None

    # Training mode is required for BatchNorm to update its statistics.
    # Gradients remain disabled, so model weights are not trained.
    model.train()

    batches = 0

    with torch.no_grad():
        for images, _ in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            model(images)
            batches += 1

    # Restore original BatchNorm momentum settings.
    for bn, momentum in zip(bn_layers, original_momenta):
        bn.momentum = momentum

    model.eval()

    return batches


def main():
    if DEVICE.type != "cuda":
        raise RuntimeError("CUDA is unavailable. Check your virtual environment.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")
    print("Loading training and validation data...")

    train_loader, val_loader, _ = make_loaders(
        batch_size=128,
        workers=2,
        seed=42,
    )

    all_results = {}

    for bits in BITS_LIST:
        print("\n" + "=" * 70)
        print(f"{bits}-BIT MODEL")
        print("=" * 70)

        model, checkpoint_path = load_model(bits)

        print(f"Original checkpoint: {checkpoint_path}")

        # Baseline evaluation using the original stored BN statistics.
        original_metrics = evaluate(model, val_loader)
        original_bn_stats = get_bn_stats(model)

        print("\nBEFORE RECALIBRATION")
        print(f"Accuracy: {original_metrics['accuracy']:.2f}%")
        print(f"Loss:     {original_metrics['loss']:.6f}")
        print(f"BN stats: {original_bn_stats}")

        # Recalculate BatchNorm statistics using training data.
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        batches = recalibrate_batchnorm(model, train_loader)

        # Evaluate with the recalibrated statistics.
        recalibrated_metrics = evaluate(model, val_loader)
        recalibrated_bn_stats = get_bn_stats(model)

        print("\nAFTER RECALIBRATION")
        print(f"Calibration batches: {batches}")
        print(f"Accuracy: {recalibrated_metrics['accuracy']:.2f}%")
        print(f"Loss:     {recalibrated_metrics['loss']:.6f}")
        print(f"BN stats: {recalibrated_bn_stats}")

        accuracy_change = (
            recalibrated_metrics["accuracy"] - original_metrics["accuracy"]
        )

        loss_change = (
            recalibrated_metrics["loss"] - original_metrics["loss"]
        )

        print("\nCHANGE")
        print(f"Accuracy change: {accuracy_change:+.2f} percentage points")
        print(f"Loss change:     {loss_change:+.6f}")

        # Save separately. Never overwrite the original best checkpoint.
        output_path = OUTPUT_DIR / f"vgg3_{bits}bit_bn_recalibrated.pt"

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "bits": bits,
                "source_checkpoint": str(checkpoint_path),
                "calibration_batches": batches,
                "original_metrics": original_metrics,
                "recalibrated_metrics": recalibrated_metrics,
                "original_bn_stats": original_bn_stats,
                "recalibrated_bn_stats": recalibrated_bn_stats,
            },
            output_path,
        )

        print(f"\nSaved recalibrated checkpoint: {output_path}")

        all_results[str(bits)] = {
            "source_checkpoint": str(checkpoint_path),
            "output_checkpoint": str(output_path),
            "calibration_batches": batches,
            "original_metrics": original_metrics,
            "recalibrated_metrics": recalibrated_metrics,
            "accuracy_change_percentage_points": accuracy_change,
            "loss_change": loss_change,
            "original_bn_stats": original_bn_stats,
            "recalibrated_bn_stats": recalibrated_bn_stats,
        }

        del model
        torch.cuda.empty_cache()

    summary_path = OUTPUT_DIR / "summary.json"

    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)

    for bits in BITS_LIST:
        result = all_results[str(bits)]

        before = result["original_metrics"]["accuracy"]
        after = result["recalibrated_metrics"]["accuracy"]
        change = result["accuracy_change_percentage_points"]

        print(
            f"{bits}-bit: "
            f"{before:.2f}% -> {after:.2f}% "
            f"({change:+.2f} pp)"
        )

    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
