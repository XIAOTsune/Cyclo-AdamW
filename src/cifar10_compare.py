import json
import time

import torch
import torchvision
from torch import nn, optim
from torchvision import transforms

from cyclo_adamw import CycloAdamW

# Configuration
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42


def get_cifar10_loaders():
    print("Preparing Data...")
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    # Download to a temporary folder or check if exists in standard location
    # Assuming user might not have it, let's put it in ./data
    trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )

    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    return trainloader, testloader


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        if isinstance(optimizer, CycloAdamW):
            optimizer.step(loss=loss)
        else:
            optimizer.step()

        running_loss += loss.item() * targets.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / total
    acc = 100.0 * correct / total
    return avg_loss, acc


def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * targets.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / total
    acc = 100.0 * correct / total
    return avg_loss, acc


def run_experiment(name, optimizer_cls, optimizer_kwargs, trainloader, testloader):
    print(f"\n--- Starting Experiment: {name} ---")

    # Reset the model, shuffle and torchvision RNGs for each optimizer.
    torch.manual_seed(SEED)
    model = torchvision.models.resnet18(num_classes=10)
    # Modify for CIFAR-10 (32x32)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    model = model.to(DEVICE)

    optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "epoch_time": []}

    start_time_total = time.time()

    for epoch in range(EPOCHS):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, trainloader, optimizer, criterion)
        test_loss, test_acc = evaluate(model, testloader, criterion)
        t1 = time.time()

        epoch_time = t1 - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["epoch_time"].append(epoch_time)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}% | Time: {epoch_time:.2f}s"
        )

    total_time = time.time() - start_time_total
    print(f"Total Training Time for {name}: {total_time:.2f}s")

    return history


def main():
    trainloader, testloader = get_cifar10_loaders()

    # 1. Run AdamW
    adamw_kwargs = {"lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY}
    adamw_history = run_experiment("AdamW", optim.AdamW, adamw_kwargs, trainloader, testloader)

    # Consecutive batches are not paired observations of one fixed objective.
    cyclo_kwargs = {
        **adamw_kwargs,
        "gate": "fixed",
        "h_dl": 1e-8,
        "warmup_steps": 500,
        "response_strength": 0,
    }
    cyclo_history = run_experiment(
        "Cyclo-AdamW 2.2 (response off)", CycloAdamW, cyclo_kwargs, trainloader, testloader
    )

    results = {
        "config": {
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "torch": torch.__version__,
            "device": str(DEVICE),
            "AdamW": adamw_kwargs,
            "CycloAdamW_2.2": cyclo_kwargs,
        },
        "AdamW": adamw_history,
        "CycloAdamW_2.2": cyclo_history,
    }
    with open("comparison_results_2_2.json", "w") as f:
        json.dump(results, f, indent=4)
        print("Results saved to comparison_results_2_2.json")


if __name__ == "__main__":
    main()
