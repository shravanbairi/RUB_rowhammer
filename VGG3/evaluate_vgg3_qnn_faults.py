import argparse
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

# Import the existing VGG3 QNN implementation.
from train_vgg3_qnn import VGG3QNN, make_loaders

# Import the official CUDA fault-injection extension.
import quantizationFI


BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT = (
    BASE_DIR / "results" / "4bit" / "best_model.pt"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "4bit"
    / "fault_injection"
)

BITS = 4

FAULT_LEVELS = [
    0.00,
    0.01,
    0.02,
    0.03,
    0.05,
    0.10,
    0.15,
    0.20,
]

LAYERS = ["conv1", "conv2", "fc1"]


# ------------------------------------------------------------
# Persistent repository-based bit-flip injection
# ------------------------------------------------------------

class PersistentBitFlipErrorModel:
    """
    Inject faults once into quantised weights and retain the
    corrupted codes for all subsequent inference batches.

    The official CUDA kernel controls its own random seed.
    """

    def __init__(self, probability, bits):
        self.probability = probability
        self.bits = bits

        self.cached_codes = None
        self.flipped_bits = 0
        self.total_bits = 0

    def applyErrorModel(self, signed_codes):

        # Return the same corrupted weights on subsequent batches.
        if self.cached_codes is not None:
            return self.cached_codes

        if not signed_codes.is_cuda:
            raise RuntimeError("Fault injection requires CUDA.")

        if not signed_codes.is_floating_point():
            raise TypeError("Quantised codes must be floating point.")

        codes = signed_codes.detach().clone().contiguous().float()

        offset = 2 ** (self.bits - 1)
        q_min = -offset
        q_max = offset - 1

        if not torch.equal(codes, codes.round()):
            raise ValueError("Non-integer quantisation codes detected.")

        if torch.any(codes < q_min) or torch.any(codes > q_max):
            raise ValueError("Quantisation codes outside signed range.")

        unsigned_codes = (codes + offset).contiguous()

        # Preserve the original codes because the CUDA extension
        # may modify its input tensor in place.
        original_unsigned = unsigned_codes.clone()

        if self.probability == 0:
            corrupted_unsigned = unsigned_codes.clone()
        else:
            corrupted_unsigned = quantizationFI.bfi_8bit(
                unsigned_codes,
                self.probability,
                self.probability,
                self.bits,
            )

        # Count changes against the preserved original codes.
        xor_values = (
            original_unsigned.to(torch.int64)
            ^ corrupted_unsigned.to(torch.int64)
        )

        changed = torch.zeros_like(xor_values)

        for bit in range(self.bits):
            changed += (xor_values >> bit) & 1

        self.flipped_bits = int(changed.sum().item())
        self.total_bits = codes.numel() * self.bits

        # Convert back to signed offset-binary representation.
        corrupted_signed = corrupted_unsigned - offset

        self.cached_codes = corrupted_signed.detach()

        return self.cached_codes


# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

@torch.inference_mode()
def evaluate(model, loader, device, max_batches=None):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):

        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return {
        "loss": total_loss / total,
        "accuracy": 100.0 * correct / total,
        "samples": total,
    }


# ------------------------------------------------------------
# Model construction
# ------------------------------------------------------------

def build_model(checkpoint_state, device, probability, scope):

    model = VGG3QNN(BITS).to(device)

    model.load_state_dict(checkpoint_state, strict=True)

    error_models = {}

    for layer_name in LAYERS:

        if scope == "all" or scope == layer_name:

            error_model = PersistentBitFlipErrorModel(
                probability=probability,
                bits=BITS,
            )

            getattr(model, layer_name).error_model = error_model

            error_models[layer_name] = error_model

        else:
            getattr(model, layer_name).error_model = None

    return model, error_models


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Persistent bit-flip evaluation of VGG3 4-bit QNN."
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=10,
        help="Independent fault-injection trials per probability."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--scope",
        choices=["all", "conv1", "conv2", "fc1"],
        default="all",
        help="Inject faults into all layers or one selected layer."
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit batches for a quick smoke test."
    )

    parser.add_argument(
        "--probabilities",
        type=float,
        nargs="+",
        default=FAULT_LEVELS,
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    if args.trials < 1:
        raise ValueError("--trials must be at least 1.")

    for p in args.probabilities:
        if not 0 <= p <= 1:
            raise ValueError(f"Invalid fault probability: {p}")

    device = torch.device("cuda")

    print("=" * 65)
    print("VGG3 4-BIT QNN: PERSISTENT FAULT-INJECTION EVALUATION")
    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Checkpoint:", CHECKPOINT)
    print("Fault scope:", args.scope)
    print("Trials per probability:", args.trials)
    print("Fault probabilities:", args.probabilities)

    # Load best clean QNN checkpoint.
    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("bits") != BITS:
        raise RuntimeError("Checkpoint is not a 4-bit QNN.")

    checkpoint_state = checkpoint["model_state_dict"]

    print("Best checkpoint epoch:", checkpoint["epoch"])
    print(
        "Best validation accuracy:",
        checkpoint["best_val_accuracy"],
    )

    # Load the original test set.
    _, _, test_loader = make_loaders(
        args.batch_size,
        args.workers,
        seed=42,
    )

    output_dir = OUTPUT_DIR / (
        "all_layers" if args.scope == "all" else args.scope
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Record experiment configuration.
    config = {
        "architecture": "VGG3",
        "dataset": "FashionMNIST",
        "quantisation": "4-bit signed offset-binary",
        "fault_injection": "repository CUDA bfi_8bit",
        "fault_model": "independent symmetric 0-to-1 and 1-to-0",
        "injection_persistence": "once per layer per trial",
        "scope": args.scope,
        "trials_per_probability": args.trials,
        "probabilities": args.probabilities,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_best_validation_accuracy":
            checkpoint["best_val_accuracy"],
        "random_seed_control":
            "CUDA extension generates its own random seed; "
            "PyTorch seed does not control injection.",
        "max_batches": args.max_batches,
    }

    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    results = []

    # --------------------------------------------------------
    # Evaluate each fault probability
    # --------------------------------------------------------

    for probability in args.probabilities:

        print("\n" + "=" * 65)
        print(f"FAULT PROBABILITY: {probability * 100:.2f}%")
        print("=" * 65)

        for trial in range(1, args.trials + 1):

            model, error_models = build_model(
                checkpoint_state,
                device,
                probability,
                args.scope,
            )

            metrics = evaluate(
                model,
                test_loader,
                device,
                args.max_batches,
            )

            torch.cuda.synchronize()

            total_flipped = sum(
                em.flipped_bits for em in error_models.values()
            )

            total_bits = sum(
                em.total_bits for em in error_models.values()
            )

            observed_ber = (
                total_flipped / total_bits
                if total_bits > 0 else 0.0
            )

            row = {
                "scope": args.scope,
                "probability": probability,
                "probability_percent": probability * 100,
                "trial": trial,
                "loss": metrics["loss"],
                "accuracy": metrics["accuracy"],
                "samples": metrics["samples"],
                "flipped_bits": total_flipped,
                "total_bits": total_bits,
                "observed_ber": observed_ber,
            }

            # Per-layer injection statistics.
            for layer_name in LAYERS:

                if layer_name in error_models:
                    em = error_models[layer_name]

                    row[f"{layer_name}_flipped_bits"] = (
                        em.flipped_bits
                    )

                    row[f"{layer_name}_total_bits"] = (
                        em.total_bits
                    )

                else:
                    row[f"{layer_name}_flipped_bits"] = 0
                    row[f"{layer_name}_total_bits"] = 0

            results.append(row)

            print(
                f"Trial {trial:02d}/{args.trials} | "
                f"Loss: {metrics['loss']:.5f} | "
                f"Accuracy: {metrics['accuracy']:.2f}% | "
                f"Observed BER: {observed_ber:.5f} | "
                f"Flipped bits: {total_flipped}/{total_bits}"
            )

            del model
            del error_models
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Save trial-level results
    # --------------------------------------------------------

    results_path = output_dir / "trial_results.csv"

    fieldnames = list(results[0].keys())

    with open(results_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------------
    # Aggregate mean and standard deviation
    # --------------------------------------------------------

    grouped = defaultdict(list)

    for row in results:
        grouped[row["probability"]].append(row)

    summary_rows = []

    print("\n" + "=" * 75)
    print("AGGREGATED RESULTS")
    print("=" * 75)

    print(
        f"{'Fault %':>10} "
        f"{'Accuracy mean':>16} "
        f"{'Accuracy std':>14} "
        f"{'Loss mean':>12} "
        f"{'Observed BER':>14}"
    )

    for probability in args.probabilities:

        rows = grouped[probability]

        accuracies = [r["accuracy"] for r in rows]
        losses = [r["loss"] for r in rows]
        bers = [r["observed_ber"] for r in rows]

        accuracy_mean = float(np.mean(accuracies))
        accuracy_std = float(np.std(accuracies, ddof=1)) if len(rows) > 1 else 0.0

        loss_mean = float(np.mean(losses))
        loss_std = float(np.std(losses, ddof=1)) if len(rows) > 1 else 0.0

        ber_mean = float(np.mean(bers))

        summary_row = {
            "probability": probability,
            "probability_percent": probability * 100,
            "trials": len(rows),
            "accuracy_mean": accuracy_mean,
            "accuracy_std": accuracy_std,
            "loss_mean": loss_mean,
            "loss_std": loss_std,
            "observed_ber_mean": ber_mean,
        }

        summary_rows.append(summary_row)

        print(
            f"{probability * 100:9.2f}% "
            f"{accuracy_mean:14.2f}% "
            f"{accuracy_std:13.3f} "
            f"{loss_mean:12.5f} "
            f"{ber_mean:14.6f}"
        )

    summary_path = output_dir / "summary.csv"

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Save JSON summary.
    with open(output_dir / "summary.json", "w") as f:
        json.dump(
            {
                "config": config,
                "results": summary_rows,
            },
            f,
            indent=2,
        )

    print("\nResults saved to:", output_dir)
    print("Trial results:", results_path)
    print("Aggregated results:", summary_path)


if __name__ == "__main__":
    main()
