import os
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import wandb

from data import train_loader, val_loader, train_loader_aug, val_loader_aug
from model import BasicBlock, ResNet, ResNetSmall, BasicBlockSigmoid


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, device, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, device, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)

        output = model(data)
        loss = criterion(output, target)

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

    return total_loss / len(loader), correct / total


def build_optimizer(model, config):
    if config.optimizer == "adamw":
        return optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

    elif config.optimizer == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )

    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")


def main():
    wandb.init(project="NN-PJ2", group="part1-sweep")

    config = wandb.config

    set_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ResNet(block=BasicBlock).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = build_optimizer(model, config)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
    )

    best_acc = 0.0

    for epoch in range(config.epochs):
        train_loss, train_acc = train_one_epoch(
            model, device, train_loader, optimizer, criterion
        )

        val_loss, val_acc = evaluate(
            model, device, val_loader, criterion
        )

        scheduler.step()

        if val_acc > best_acc:
            os.makedirs("models", exist_ok=True)
            run_id = wandb.run.id  # Sweep 自动生成的 run ID
            save_path = f"models/part1_{run_id}.pth"
            torch.save(model.state_dict(), save_path)

        wandb.log({
            "epoch": epoch + 1,
            "train/loss": train_loss,
            "train/acc": train_acc,
            "val/loss": val_loss,
            "val/acc": val_acc,
            "best_acc": best_acc,
            "lr": optimizer.param_groups[0]["lr"],
        })

        print(
            f"Epoch {epoch+1}/{config.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f}"
        )

    wandb.finish()


def train():
    set_seed(42)
    EPOCHES = 20

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # model = ResNet(block=BasicBlock).to(device)
    # model = ResNetSmall(block=BasicBlock).to(device)
    model = ResNet(block=BasicBlockSigmoid).to(device)
    
    run_id = "sigmoid"

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=3e-3,
        weight_decay=1e-4,
    )   

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=100,
    )

    best_acc = 0.0

    for epoch in range(EPOCHES):
        train_loss, train_acc = train_one_epoch(
            model, device, train_loader_aug, optimizer, criterion
        )

        val_loss, val_acc = evaluate(
            model, device, val_loader_aug, criterion
        )

        scheduler.step()

        if val_acc > best_acc:
            os.makedirs("models", exist_ok=True)
            save_path = f"models/part1_{run_id}.pth"
            torch.save(model.state_dict(), save_path)


        print(
            f"Epoch {epoch+1}/{EPOCHES} | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f}"
        )


if __name__ == "__main__":
    # main()
    train()