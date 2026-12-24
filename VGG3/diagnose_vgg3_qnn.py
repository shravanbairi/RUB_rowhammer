import json
from pathlib import Path

import torch

from train_vgg3_qnn import VGG3QNN, make_loaders


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
BITS_LIST = [2, 4, 8]


class RunningStats:
    """Accumulate distribution statistics without storing all activations."""

    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.total_sq = 0.0
        self.minimum = float("inf")
        self.maximum = float("-inf")

    def update(self, tensor):
        x = tensor.detach().to(torch.float64)
        self.count += x.numel()
        self.total += x.sum().item()
        self.total_sq += (x * x).sum().item()
        self.minimum = min(self.minimum, x.min().item())
        self.maximum = max(self.maximum, x.max().item())

    def result(self):
        if self.count == 0:
            return {}

        mean = self.total / self.count
        variance = max(self.total_sq / self.count - mean**2, 0.0)

        return {
            "count": self.count,
            "mean": mean,
            "std": variance**0.5,
            "min": self.minimum,
            "max": self.maximum,
        }


def get_state_dict(checkpoint):
    """Support either a raw state_dict or a checkpoint dictionary."""
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def load_model(bits):
    checkpoint_path = RESULTS_DIR / f"{bits}bit" / "best_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model = VGG3QNN(bits).to(DEVICE)
    state_dict = get_state_dict(checkpoint)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    # The scale parameter may be stored in the checkpoint, so report all
    # missing/unexpected keys rather than silently ignoring them.
    if missing or unexpected:
        print(f"  Missing keys: {missing}")
        print(f"  Unexpected keys: {unexpected}")

    model.eval()
    return model, checkpoint_path


def get_quantised_weight_stats(model):
    results = {}

    for layer_name in ("conv1", "conv2", "fc1"):
        layer = getattr(model, layer_name)

        # Apply the same repository CUDA quantiser used by the QNN forward.
        with torch.no_grad():
            qweight = layer.quantization.applyQuantization(layer.weight)

        flat = qweight.detach().flatten()
        unique_values, counts = torch.unique(
            flat, return_counts=True, sorted=True
        )

        histogram = {
            str(int(value.item())): int(count.item())
            for value, count in zip(unique_values, counts)
        }

        results[layer_name] = {
            "shape": list(qweight.shape),
            "min": float(flat.min().item()),
            "max": float(flat.max().item()),
            "mean": float(flat.mean().item()),
            "std": float(flat.std(unbiased=False).item()),
            "unique_code_count": int(unique_values.numel()),
            "histogram": histogram,
        }

    return results


def get_batchnorm_stats(model):
    results = {}

    for layer_name in ("bn1", "bn2"):
        bn = getattr(model, layer_name)

        results[layer_name] = {
            "running_mean_mean": float(bn.running_mean.mean().item()),
            "running_mean_std": float(
                bn.running_mean.std(unbiased=False).item()
            ),
            "running_var_mean": float(bn.running_var.mean().item()),
            "running_var_min": float(bn.running_var.min().item()),
            "running_var_max": float(bn.running_var.max().item()),
            "weight_mean": float(bn.weight.mean().item()),
            "weight_std": float(bn.weight.std(unbiased=False).item()),
            "bias_mean": float(bn.bias.mean().item()),
            "bias_std": float(bn.bias.std(unbiased=False).item()),
        }

    return results


def evaluate_with_hooks(model, val_loader):
    stats = {}
    activation_call_count = {"activation": 0}
    hooks = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            if isinstance(output, torch.Tensor):
                if name not in stats:
                    stats[name] = RunningStats()
                stats[name].update(output)
        return hook

    # Outputs before the following pooling / activation operations.
    for name in ("conv1", "bn1", "conv2", "bn2", "fc1"):
        module = getattr(model, name)
        hooks.append(module.register_forward_hook(make_hook(name)))

    # The same Hardtanh module is called twice in this architecture.
    def activation_hook(_module, _inputs, output):
        call_number = (activation_call_count["activation"] % 2) + 1
        activation_call_count["activation"] += 1
        name = f"hardtanh_{call_number}"

        if isinstance(output, torch.Tensor):
            if name not in stats:
                stats[name] = RunningStats()
            stats[name].update(output)

    hooks.append(model.activation.register_forward_hook(activation_hook))

    # Capture the final scaled model output (the logits).
    hooks.append(model.register_forward_hook(make_hook("model_output")))

    correct = 0
    total = 0
    total_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")

    model.eval()

    with torch.inference_mode():
        for images, labels in val_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            logits = model(images)
            total_loss += criterion(logits, labels).item()

            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()

    for hook in hooks:
        hook.remove()

    activation_stats = {
        name: value.result()
        for name, value in stats.items()
    }

    return {
        "validation_accuracy_percent": 100.0 * correct / total,
        "validation_loss": total_loss / total,
        "validation_samples": total,
        "activation_stats": activation_stats,
    }


def main():
    if DEVICE.type != "cuda":
        raise RuntimeError(
            "CUDA is not available. Activate the correct environment "
            "and check that PyTorch can see your GPU."
        )

    print(f"Device: {DEVICE}")
    print("Loading the existing validation data...")

    _, val_loader, _ = make_loaders(
        batch_size=128,
        workers=2,
        seed=42,
    )

    all_results = {}

    for bits in BITS_LIST:
        print("\n" + "=" * 72)
        print(f"DIAGNOSTICS: {bits}-BIT VGG3 QNN")
        print("=" * 72)

        model, checkpoint_path = load_model(bits)
        print(f"Checkpoint: {checkpoint_path}")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        if isinstance(checkpoint, dict):
            for key in ("epoch", "best_val_accuracy", "val_accuracy"):
                if key in checkpoint:
                    print(f"Checkpoint {key}: {checkpoint[key]}")

        print("\nQuantised weight-code distributions:")
        weight_stats = get_quantised_weight_stats(model)

        for layer_name, values in weight_stats.items():
            print(f"\n{layer_name}:")
            print(f"  Shape: {values['shape']}")
            print(
                f"  Code range: {values['min']} to {values['max']}"
            )
            print(f"  Mean: {values['mean']:.6f}")
            print(f"  Std: {values['std']:.6f}")
            print(f"  Unique codes: {values['unique_code_count']}")
            print(f"  Histogram: {values['histogram']}")

        print("\nBatchNorm running statistics:")
        bn_stats = get_batchnorm_stats(model)

        for layer_name, values in bn_stats.items():
            print(f"\n{layer_name}:")
            for key, value in values.items():
                print(f"  {key}: {value:.6f}")

        print("\nEvaluating on the validation set and measuring activations...")
        evaluation = evaluate_with_hooks(model, val_loader)

        print(
            f"\nValidation accuracy: "
            f"{evaluation['validation_accuracy_percent']:.2f}%"
        )
        print(f"Validation loss: {evaluation['validation_loss']:.6f}")

        print("\nActivation distributions:")
        for name, values in evaluation["activation_stats"].items():
            print(f"\n{name}:")
            for key, value in values.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.6f}")
                else:
                    print(f"  {key}: {value}")

        all_results[str(bits)] = {
            "checkpoint": str(checkpoint_path),
            "quantised_weights": weight_stats,
            "batchnorm": bn_stats,
            "evaluation": evaluation,
        }

        del model
        torch.cuda.empty_cache()

    output_path = RESULTS_DIR / "qnn_distribution_diagnostics.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 72)
    print("DIAGNOSTICS COMPLETE")
    print(f"Full results saved to: {output_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
