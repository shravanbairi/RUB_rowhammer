import argparse
import csv
import json
import time
from pathlib import Path
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn

import quantizationFI

from train_vgg3_qnn import VGG3QNN, make_loaders


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

BITS = 4
OFFSET = 2 ** (BITS - 1)

CHECKPOINT = (
    BASE_DIR
    / "results"
    / "4bit"
    / "best_model.pt"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "4bit"
    / "median_redundancy"
)

LAYERS = ["conv1", "conv2", "fc1"]

DEFAULT_PROBABILITIES = [
    0.00,
    0.01,
    0.02,
    0.05,
    0.10,
    0.20,
]

DEFAULT_REPLICAS = [1, 3, 5, 7, 9]


# ============================================================
# MEDIAN REDUNDANCY ERROR MODEL
# ============================================================

class PersistentMedianRedundancyErrorModel:
    """
    Median redundancy using the repository CUDA bit-flip kernel.

    For each quantised weight tensor:

        1. Convert signed codes to unsigned offset-binary codes.
        2. Create r independent copies.
        3. Inject independent bit flips into each copy.
        4. Calculate the element-wise median.
        5. Convert the median back to signed codes.
        6. Cache the result for persistent inference corruption.

    The median is calculated in the integer-code domain.
    """

    def __init__(self, probability, bits, replicas):

        if replicas < 1 or replicas % 2 == 0:
            raise ValueError(
                "Replica count must be a positive odd integer."
            )

        if not 0 <= probability <= 1:
            raise ValueError("Invalid bit-flip probability.")

        self.probability = probability
        self.bits = bits
        self.replicas = replicas
        self.offset = 2 ** (bits - 1)

        self.cached_codes = None

        # Pre-median statistics.
        self.flipped_bits = 0
        self.total_bits = 0
        self.changed_codes = 0
        self.total_codes = 0

        # Post-median statistics.
        self.residual_changed_codes = 0
        self.residual_flipped_bits = 0
        self.residual_total_bits = 0

        # Numerical reconstruction error.
        self.mean_absolute_code_error = 0.0
        self.maximum_absolute_code_error = 0
        self.original_signed = None

        # Independence diagnostic.
        self.identical_replica_pairs = 0
        self.total_replica_pairs = 0

    def applyErrorModel(self, signed_codes):

        # Persistent corruption: do not inject again for later batches.
        if self.cached_codes is not None:
            return self.cached_codes

        if not signed_codes.is_cuda:
            raise RuntimeError(
                "Median redundancy requires CUDA tensors."
            )

        if not signed_codes.is_floating_point():
            raise TypeError(
                "Quantised weight codes must be floating point."
            )

        original_signed = (
            signed_codes.detach().clone().contiguous().float()
        )

        self.original_signed = original_signed.clone()

        q_min = -self.offset
        q_max = self.offset - 1

        if not torch.equal(
            original_signed,
            original_signed.round()
        ):
            raise ValueError(
                "Non-integer quantisation codes detected."
            )

        if (
            torch.any(original_signed < q_min)
            or torch.any(original_signed > q_max)
        ):
            raise ValueError(
                "Quantisation codes outside signed range."
            )

        original_unsigned = (
            original_signed + self.offset
        ).contiguous()

        corrupted_replicas = []

        # ----------------------------------------------------
        # Generate independently corrupted replicas
        # ----------------------------------------------------

        for replica_idx in range(self.replicas):

            replica = original_unsigned.clone().contiguous()

            if self.probability == 0:

                corrupted = replica.clone()

            else:

                # The repository CUDA kernel uses a time-based
                # nanosecond seed. Separate calls in time.
                time.sleep(0.001)

                corrupted = quantizationFI.bfi_8bit(
                    replica,
                    self.probability,
                    self.probability,
                    self.bits,
                )

                # The extension may modify its input in place.
                corrupted = corrupted.clone()

            corrupted_replicas.append(corrupted)

        # ----------------------------------------------------
        # Calculate pre-median fault statistics
        # ----------------------------------------------------

        replica_masks = []

        for corrupted in corrupted_replicas:

            xor_values = (
                original_unsigned.to(torch.int64)
                ^ corrupted.to(torch.int64)
            )

            replica_masks.append(xor_values.clone())

            for bit in range(self.bits):

                self.flipped_bits += int(
                    ((xor_values >> bit) & 1).sum().item()
                )

            self.changed_codes += int(
                (xor_values != 0).sum().item()
            )

        self.total_codes = original_signed.numel()

        self.total_bits = (
            self.total_codes * self.bits * self.replicas
        )

        # ----------------------------------------------------
        # Check for identical replica corruption patterns
        # ----------------------------------------------------

        for i, j in combinations(
            range(self.replicas), 2
        ):

            self.total_replica_pairs += 1

            if torch.equal(
                replica_masks[i],
                replica_masks[j]
            ):
                self.identical_replica_pairs += 1

        # ----------------------------------------------------
        # Element-wise median reconstruction
        # ----------------------------------------------------

        # Shape:
        # (replicas, number of weights)
        #
        # Median is computed independently for every weight.

        stacked = torch.stack(
            corrupted_replicas,
            dim=0
        )

        median_unsigned = torch.median(
            stacked,
            dim=0
        ).values

        # Convert reconstructed values back to signed codes.
        median_signed = median_unsigned - self.offset

        # ----------------------------------------------------
        # Post-median residual error statistics
        # ----------------------------------------------------

        residual = (
            median_signed.to(torch.int64)
            - original_signed.to(torch.int64)
        )

        residual_xor = (
            median_unsigned.to(torch.int64)
            ^ original_unsigned.to(torch.int64)
        )

        self.residual_changed_codes = int(
            (residual != 0).sum().item()
        )

        absolute_residual = residual.abs()

        self.mean_absolute_code_error = float(
            absolute_residual.float().mean().item()
        )

        self.maximum_absolute_code_error = int(
            absolute_residual.max().item()
        )

        for bit in range(self.bits):

            self.residual_flipped_bits += int(
                ((residual_xor >> bit) & 1).sum().item()
            )

        self.residual_total_bits = (
            self.total_codes * self.bits
        )

        # Cache the median weights for all inference batches.
        self.cached_codes = median_signed.detach()

        return self.cached_codes

    def statistics(self):

        pre_ber = (
            self.flipped_bits / self.total_bits
            if self.total_bits else 0.0
        )

        pre_code_error_rate = (
            self.changed_codes
            / (self.total_codes * self.replicas)
            if self.total_codes else 0.0
        )

        residual_code_error_rate = (
            self.residual_changed_codes / self.total_codes
            if self.total_codes else 0.0
        )

        residual_ber = (
            self.residual_flipped_bits
            / self.residual_total_bits
            if self.residual_total_bits else 0.0
        )

        return {
            "flipped_bits": self.flipped_bits,
            "total_bits": self.total_bits,
            "observed_ber": pre_ber,

            "changed_codes": self.changed_codes,
            "total_replica_codes":
                self.total_codes * self.replicas,
            "pre_median_code_error_rate":
                pre_code_error_rate,

            "residual_changed_codes":
                self.residual_changed_codes,
            "residual_total_codes":
                self.total_codes,
            "post_median_code_error_rate":
                residual_code_error_rate,

            "residual_flipped_bits":
                self.residual_flipped_bits,
            "residual_total_bits":
                self.residual_total_bits,
            "post_median_residual_ber":
                residual_ber,

            "identical_replica_pairs":
                self.identical_replica_pairs,
            "total_replica_pairs":
                self.total_replica_pairs,

            "mean_absolute_code_error":
                self.mean_absolute_code_error,
            "maximum_absolute_code_error":
                self.maximum_absolute_code_error,
        }


# ============================================================
# EVALUATION
# ============================================================

@torch.inference_mode()
def evaluate(model, loader, device, max_batches=None):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):

        if (
            max_batches is not None
            and batch_idx >= max_batches
        ):
            break

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        logits = model(images)

        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)

        correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()

        total += labels.size(0)

    if total == 0:
        raise RuntimeError("No evaluation samples processed.")

    return {
        "loss": total_loss / total,
        "accuracy": 100.0 * correct / total,
        "samples": total,
    }


# ============================================================
# MODEL CONSTRUCTION
# ============================================================

def build_model(
    checkpoint_state,
    device,
    probability,
    scope,
    replicas,
):

    model = VGG3QNN(BITS).to(device)

    model.load_state_dict(
        checkpoint_state,
        strict=True
    )

    error_models = {}

    for layer_name in LAYERS:

        if scope == "all" or scope == layer_name:

            error_model = (
                PersistentMedianRedundancyErrorModel(
                    probability=probability,
                    bits=BITS,
                    replicas=replicas,
                )
            )

            getattr(
                model,
                layer_name
            ).error_model = error_model

            error_models[layer_name] = error_model

        else:

            getattr(
                model,
                layer_name
            ).error_model = None

    return model, error_models


# ============================================================
# STATISTICS AGGREGATION
# ============================================================

def aggregate_results(results, probabilities, replicas):

    grouped = defaultdict(list)

    for row in results:

        key = (
            row["probability"],
            row["replicas"],
        )

        grouped[key].append(row)

    summary_rows = []

    print("\n" + "=" * 105)
    print("MEDIAN REDUNDANCY AGGREGATED RESULTS")
    print("=" * 105)

    print(
        f"{'BER':>8} "
        f"{'Copies':>8} "
        f"{'Accuracy':>12} "
        f"{'Acc Std':>10} "
        f"{'Loss':>12} "
        f"{'Pre BER':>12} "
        f"{'Residual':>12}"
    )

    for probability in probabilities:

        for replica_count in replicas:

            rows = grouped[
                (probability, replica_count)
            ]

            if not rows:
                continue

            accuracies = [
                row["accuracy"] for row in rows
            ]

            losses = [
                row["loss"] for row in rows
            ]

            bers = [
                row["observed_ber"] for row in rows
            ]

            residual_rates = [
                row["post_median_code_error_rate"]
                for row in rows
            ]

            accuracy_mean = float(
                np.mean(accuracies)
            )

            accuracy_std = float(
                np.std(accuracies, ddof=1)
            ) if len(rows) > 1 else 0.0

            loss_mean = float(
                np.mean(losses)
            )

            loss_std = float(
                np.std(losses, ddof=1)
            ) if len(rows) > 1 else 0.0

            ber_mean = float(
                np.mean(bers)
            )

            residual_mean = float(
                np.mean(residual_rates)
            )

            summary = {
                "probability": probability,
                "probability_percent":
                    probability * 100,

                "replicas": replica_count,
                "trials": len(rows),

                "accuracy_mean": accuracy_mean,
                "accuracy_std": accuracy_std,

                "loss_mean": loss_mean,
                "loss_std": loss_std,

                "observed_ber_mean": ber_mean,

                "post_median_code_error_rate_mean":
                    residual_mean,

                "post_median_residual_ber_mean":
                    float(np.mean([
                        row["post_median_residual_ber"]
                        for row in rows
                    ])),
            }

            summary_rows.append(summary)

            print(
                f"{probability * 100:7.2f}% "
                f"{replica_count:8d} "
                f"{accuracy_mean:11.2f}% "
                f"{accuracy_std:10.3f} "
                f"{loss_mean:12.5f} "
                f"{ber_mean:12.5f} "
                f"{residual_mean:12.5f}"
            )

    return summary_rows


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "VGG3 QNN median redundancy "
            "fault-tolerance evaluation."
        )
    )

    parser.add_argument(
        "--bits",
        type=int,
        choices=[4, 8],
        default=4,
        help="Quantisation bit width.",
    )

    parser.add_argument(
        "--scope",
        choices=["all", "conv1", "conv2", "fc1"],
        default="all",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--replicas",
        type=int,
        nargs="+",
        default=DEFAULT_REPLICAS,
    )

    parser.add_argument(
        "--probabilities",
        type=float,
        nargs="+",
        default=DEFAULT_PROBABILITIES,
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
        "--max-batches",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    global BITS, OFFSET, CHECKPOINT, OUTPUT_DIR

    BITS = args.bits
    OFFSET = 2 ** (BITS - 1)

    CHECKPOINT = (
        BASE_DIR / "results"
        / f"{BITS}bit" / "best_model.pt"
    )

    OUTPUT_DIR = (
        BASE_DIR / "results"
        / f"{BITS}bit" / "median_redundancy"
    )

    # --------------------------------------------------------
    # Validate arguments
    # --------------------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    if args.trials < 1:
        raise ValueError("--trials must be positive.")

    for r in args.replicas:

        if r < 1 or r % 2 == 0:
            raise ValueError(
                "All replica counts must be positive odd integers."
            )

    for p in args.probabilities:

        if not 0 <= p <= 1:
            raise ValueError(
                f"Invalid probability: {p}"
            )

    device = torch.device("cuda")

    print("=" * 85)
    print(f"VGG3 {BITS}-BIT QNN: MEDIAN REDUNDANCY EXPERIMENT")
    print("=" * 85)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Checkpoint:", CHECKPOINT)

    print("Scope:", args.scope)
    print("Trials:", args.trials)
    print("Replica counts:", args.replicas)
    print("Probabilities:", args.probabilities)

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("bits") != BITS:
        raise RuntimeError(
            f"Checkpoint bit-width mismatch: expected {BITS}-bit, "
            f"found {checkpoint.get('bits')}."
        )

    checkpoint_state = checkpoint["model_state_dict"]

    print(
        "Checkpoint epoch:",
        checkpoint["epoch"]
    )

    print(
        "Best validation accuracy:",
        checkpoint["best_val_accuracy"]
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    _, _, test_loader = make_loaders(
        args.batch_size,
        args.workers,
        seed=42,
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output_dir = (
        OUTPUT_DIR
        / (
            "all_layers"
            if args.scope == "all"
            else args.scope
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {
        "architecture": "VGG3",
        "dataset": "FashionMNIST",
        "quantisation": f"{BITS}-bit signed offset-binary",

        "fault_injection":
            "Official repository quantizationFI.bfi_8bit",

        "fault_model":
            "Independent symmetric bit flips",

        "redundancy_method":
            "Element-wise median of independently corrupted copies",

        "scope": args.scope,
        "replicas": args.replicas,
        "probabilities": args.probabilities,
        "trials": args.trials,

        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": checkpoint["epoch"],

        "seed_method":
            "CUDA extension uses system-clock nanosecond seed; "
            "1 ms delay inserted between replica calls.",

        "persistence":
            "Median weights cached once per layer per trial.",

        "max_batches": args.max_batches,
    }

    with open(
        output_dir / "config.json",
        "w"
    ) as f:

        json.dump(
            config,
            f,
            indent=2
        )

    results = []

    # --------------------------------------------------------
    # Experiments
    # --------------------------------------------------------

    total_experiments = (
        len(args.probabilities)
        * len(args.replicas)
        * args.trials
    )

    experiment_number = 0

    for probability in args.probabilities:

        for replica_count in args.replicas:

            print("\n" + "=" * 85)

            print(
                f"Probability: {probability * 100:.2f}% | "
                f"Replicas: {replica_count}"
            )

            print("=" * 85)

            for trial in range(1, args.trials + 1):

                experiment_number += 1

                model, error_models = build_model(
                    checkpoint_state,
                    device,
                    probability,
                    args.scope,
                    replica_count,
                )

                metrics = evaluate(
                    model,
                    test_loader,
                    device,
                    args.max_batches,
                )

                torch.cuda.synchronize()

                # ------------------------------------------------
                # Combine statistics across selected layers
                # ------------------------------------------------

                total_flipped = 0
                total_bits = 0

                total_changed_codes = 0
                total_replica_codes = 0

                total_residual_codes = 0
                total_weight_codes = 0

                total_residual_flips = 0
                total_residual_bits = 0

                total_identical_pairs = 0
                total_replica_pairs = 0

                total_abs_code_error = 0
                maximum_code_error = 0

                layer_statistics = {}

                for layer_name, em in error_models.items():

                    stats = em.statistics()

                    layer_statistics[layer_name] = stats

                    total_flipped += stats["flipped_bits"]
                    total_bits += stats["total_bits"]

                    total_changed_codes += (
                        stats["changed_codes"]
                    )

                    total_replica_codes += (
                        stats["total_replica_codes"]
                    )

                    total_residual_codes += (
                        stats["residual_changed_codes"]
                    )

                    total_weight_codes += (
                        stats["residual_total_codes"]
                    )

                    total_residual_flips += (
                        stats["residual_flipped_bits"]
                    )

                    total_residual_bits += (
                        stats["residual_total_bits"]
                    )

                    total_identical_pairs += (
                        stats["identical_replica_pairs"]
                    )

                    total_replica_pairs += (
                        stats["total_replica_pairs"]
                    )

                    # Aggregate numerical error weighted by
                    # the number of parameters in each layer.
                    total_abs_code_error += (
                        stats["mean_absolute_code_error"]
                        * stats["residual_total_codes"]
                    )

                    maximum_code_error = max(
                        maximum_code_error,
                        stats["maximum_absolute_code_error"]
                    )

                observed_ber = (
                    total_flipped / total_bits
                    if total_bits else 0.0
                )

                pre_code_error_rate = (
                    total_changed_codes / total_replica_codes
                    if total_replica_codes else 0.0
                )

                post_code_error_rate = (
                    total_residual_codes / total_weight_codes
                    if total_weight_codes else 0.0
                )

                post_residual_ber = (
                    total_residual_flips / total_residual_bits
                    if total_residual_bits else 0.0
                )

                row = {
                    "scope": args.scope,

                    "probability": probability,
                    "probability_percent":
                        probability * 100,

                    "replicas": replica_count,
                    "trial": trial,

                    "loss": metrics["loss"],
                    "accuracy": metrics["accuracy"],
                    "samples": metrics["samples"],

                    "flipped_bits": total_flipped,
                    "total_bits": total_bits,
                    "observed_ber": observed_ber,

                    "pre_median_changed_codes":
                        total_changed_codes,

                    "pre_median_code_error_rate":
                        pre_code_error_rate,

                    "post_median_changed_codes":
                        total_residual_codes,

                    "post_median_total_codes":
                        total_weight_codes,

                    "post_median_code_error_rate":
                        post_code_error_rate,

                    "post_median_residual_flips":
                        total_residual_flips,

                    "post_median_residual_ber":
                        post_residual_ber,

                    "mean_absolute_code_error": (
                        total_abs_code_error / total_weight_codes
                        if total_weight_codes else 0.0
                    ),

                    "maximum_absolute_code_error":
                        maximum_code_error,

                    "identical_replica_pairs":
                        total_identical_pairs,

                    "total_replica_pairs":
                        total_replica_pairs,
                }

                # Per-layer metrics.
                for layer_name, stats in layer_statistics.items():

                    row[f"{layer_name}_observed_ber"] = (
                        stats["observed_ber"]
                    )

                    row[
                        f"{layer_name}_post_median_code_error_rate"
                    ] = (
                        stats["post_median_code_error_rate"]
                    )

                    row[f"{layer_name}_flipped_bits"] = (
                        stats["flipped_bits"]
                    )

                    row[f"{layer_name}_mean_absolute_code_error"] = (
                        stats["mean_absolute_code_error"]
                    )

                    row[f"{layer_name}_maximum_absolute_code_error"] = (
                        stats["maximum_absolute_code_error"]
                    )

                    row[f"{layer_name}_residual_changed_codes"] = (
                        stats["residual_changed_codes"]
                    )

                results.append(row)

                print(
                    f"[{experiment_number}/{total_experiments}] "
                    f"Trial {trial:02d}/{args.trials} | "
                    f"Accuracy: {metrics['accuracy']:.2f}% | "
                    f"Loss: {metrics['loss']:.5f} | "
                    f"Pre-median BER: {observed_ber:.5f} | "
                    f"Residual code error: "
                    f"{post_code_error_rate:.5f}"
                )

                del model
                del error_models

                torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Save trial-level CSV
    # --------------------------------------------------------

    trial_path = output_dir / "trial_results.csv"

    with open(
        trial_path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------------
    # Aggregate results
    # --------------------------------------------------------

    summary_rows = aggregate_results(
        results,
        args.probabilities,
        args.replicas,
    )

    summary_path = output_dir / "summary.csv"

    with open(
        summary_path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summary_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    with open(
        output_dir / "summary.json",
        "w"
    ) as f:

        json.dump(
            {
                "config": config,
                "results": summary_rows,
            },
            f,
            indent=2
        )

    print("\n" + "=" * 85)
    print("EXPERIMENT COMPLETED")
    print("=" * 85)

    print("Output directory:", output_dir)
    print("Trial results:", trial_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()