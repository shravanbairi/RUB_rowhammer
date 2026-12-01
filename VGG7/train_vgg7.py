import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from Row_hammer_RUB.VGG7.VGG7.vgg7 import VGG7


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0005

CHECKPOINT = BASE_DIR / "vgg7_cifar10_augmented.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# --------------------------------------------------
# 2. Data preprocessing
# --------------------------------------------------

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# Augmentation applied only to training images
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
])

# No augmentation for validation or testing
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
])


# --------------------------------------------------
# 3. Load CIFAR-10
# --------------------------------------------------

train_aug_dataset = datasets.CIFAR10(
    root=str(BASE_DIR / "data"),
    train=True,
    download=True,
    transform=train_transform
)

train_eval_dataset = datasets.CIFAR10(
    root=str(BASE_DIR / "data"),
    train=True,
    download=True,
    transform=eval_transform
)

test_dataset = datasets.CIFAR10(
    root=str(BASE_DIR / "data"),
    train=False,
    download=True,
    transform=eval_transform
)


# --------------------------------------------------
# 4. Create training and validation split
# --------------------------------------------------

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(train_aug_dataset),
    generator=generator
).tolist()

train_indices = indices[:45000]
val_indices = indices[45000:]

train_dataset = Subset(
    train_aug_dataset,
    train_indices
)

val_dataset = Subset(
    train_eval_dataset,
    val_indices
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)


# --------------------------------------------------
# 5. Initialize model
# --------------------------------------------------

model = VGG7(num_classes=10).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)


# --------------------------------------------------
# 6. Training function
# --------------------------------------------------

def train():

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


# --------------------------------------------------
# 7. Evaluation function
# --------------------------------------------------

def evaluate(loader):

    model.eval()

    correct = 0
    total = 0
    total_loss = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100.0 * correct / total
    average_loss = total_loss / total

    return average_loss, accuracy


# --------------------------------------------------
# 8. Main training loop
# --------------------------------------------------

if __name__ == "__main__":

    best_val_accuracy = 0.0

    print("Device:", DEVICE)
    print("Starting improved VGG7 CIFAR-10 training...")
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Test images:", len(test_dataset))
    print()

    for epoch in range(EPOCHS):

        train_loss, train_accuracy = train()

        val_loss, val_accuracy = evaluate(val_loader)

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        # Save the best validation checkpoint
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                CHECKPOINT
            )

            print(
                f"  --> Best model saved "
                f"(Validation Accuracy: {best_val_accuracy:.2f}%)"
            )

    # --------------------------------------------------
    # 9. Evaluate best checkpoint on test set
    # --------------------------------------------------

    print("\nTraining completed.")

    model.load_state_dict(
        torch.load(
            CHECKPOINT,
            map_location=DEVICE,
            weights_only=True
        )
    )

    test_loss, test_accuracy = evaluate(test_loader)

    print("\nFinal Results")
    print("--------------------------------")
    print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Checkpoint: {CHECKPOINT}")