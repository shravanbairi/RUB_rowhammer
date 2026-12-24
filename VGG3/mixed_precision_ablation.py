import csv
from pathlib import Path

import torch

from train_vgg3_qnn import (
    VGG3QNN,
    RepositoryQuantisation,
    make_loaders,
)

DEVICE = torch.device("cuda")
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "mixed_precision_ablation"

LAYERS = ["conv1", "conv2", "fc1"]


def get_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def load_model(base_bits):
    checkpoint_path = (
        RESULTS_DIR / f"{base_bits}bit" / "best_model.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model = VGG3QNN(base_bits).to(DEVICE)
    model.load_state_dict(get_state_dict(checkpoint), strict=False)
    model.eval()

    return model


def evaluate(model, loader):
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    criterion = torch.nn.CrossEntropyLoss(reduction="sum")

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
    }


def set_layer_precisions(model, precisions):
    for layer_name, bits in precisions.items():
        layer = getattr(model, layer_name)

        # Give each layer its own quantisation object.
        # This prevents changing one layer from changing the others.
        layer.quantization = RepositoryQuantisation(bits)


def run_experiment(base_bits, precisions, name, val_loader):
    model = load_model(base_bits)

    set_layer_precisions(model, precisions)

    metrics = evaluate(model, val_loader)

    print(
        f"{name:25s} | "
        f"Base={base_bits}-bit | "
        f"Conv1={precisions['conv1']} "
        f"Conv2={precisions['conv2']} "
        f"FC1={precisions['fc1']} | "
        f"Accuracy={metrics['accuracy']:.2f}% | "
        f"Loss={metrics['loss']:.6f}"
    )

    result = {
        "experiment": name,
        "base_checkpoint_bits": base_bits,
        "conv1_bits": precisions["conv1"],
        "conv2_bits": precisions["conv2"],
        "fc1_bits": precisions["fc1"],
        "accuracy": metrics["accuracy"],
        "loss": metrics["loss"],
    }

    del model
    torch.cuda.empty_cache()

    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    _, val_loader, _ = make_loaders(
        batch_size=128,
        workers=2,
        seed=42,
    )

    experiments = [
        # 8-bit checkpoint experiments
        (8, {"conv1": 8, "conv2": 8, "fc1": 8}, "8bit_baseline"),
        (8, {"conv1": 4, "conv2": 8, "fc1": 8}, "8bit_conv1_to_4"),
        (8, {"conv1": 8, "conv2": 4, "fc1": 8}, "8bit_conv2_to_4"),
        (8, {"conv1": 8, "conv2": 8, "fc1": 4}, "8bit_fc1_to_4"),
        (8, {"conv1": 4, "conv2": 4, "fc1": 4}, "8bit_all_to_4"),

        # 4-bit checkpoint experiments
        (4, {"conv1": 4, "conv2": 4, "fc1": 4}, "4bit_baseline"),
        (4, {"conv1": 8, "conv2": 4, "fc1": 4}, "4bit_conv1_to_8"),
        (4, {"conv1": 4, "conv2": 8, "fc1": 4}, "4bit_conv2_to_8"),
        (4, {"conv1": 4, "conv2": 4, "fc1": 8}, "4bit_fc1_to_8"),
    ]

    results = []

    print("\nMIXED-PRECISION LAYER ABLATION")
    print("=" * 105)

    for base_bits, precisions, name in experiments:
        result = run_experiment(
            base_bits,
            precisions,
            name,
            val_loader,
        )
        results.append(result)

    csv_path = OUTPUT_DIR / "results.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 105)
    print(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    main()
