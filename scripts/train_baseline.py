"""
Train the Phase 2 baseline: a small 3D CNN classifying LUNA16 candidate
patches as true nodule vs false positive.

Usage:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --epochs 30 --batch-size 16
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import CandidatePatchDataset
from src.model import build_model


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_labels, all_probs = [], []

    with torch.set_grad_enabled(is_train):
        for patches, labels in loader:
            patches, labels = patches.to(device), labels.to(device)
            logits = model(patches)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * patches.size(0)
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else float("nan")
    return avg_loss, auc, np.array(all_labels), np.array(all_probs)


def main():
    parser = argparse.ArgumentParser(description="Train baseline nodule candidate classifier")
    parser.add_argument("--data", type=Path, default=Path("data/processed/candidate_patches.npz"))
    parser.add_argument("--arch", choices=["simple", "densenet121"], default="simple")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path(f"models/{args.arch}.pt")

    if not args.data.exists():
        print(f"Missing {args.data}. Run scripts/build_candidate_dataset.py first.", file=sys.stderr)
        sys.exit(1)

    device = get_device()
    print(f"Using device: {device}")

    train_ds = CandidatePatchDataset(args.data, split="train", augment=True)
    val_ds = CandidatePatchDataset(args.data, split="val", augment=False)
    test_ds = CandidatePatchDataset(args.data, split="test", augment=False)
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # class weights to counter the residual imbalance after negative subsampling
    n_pos = int(train_ds.labels.sum())
    n_neg = len(train_ds) - n_pos
    class_weights = torch.tensor([1.0, n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    print(f"train class counts: neg={n_neg} pos={n_pos}, loss weights={class_weights.tolist()}")

    model = build_model(args.arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"arch={args.arch} params={n_params:,}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_val_auc = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_auc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_auc, _, _ = run_epoch(model, val_loader, criterion, device)
        print(
            f"epoch {epoch:3d}/{args.epochs}  "
            f"train_loss={train_loss:.4f} train_auc={train_auc:.4f}  "
            f"val_loss={val_loss:.4f} val_auc={val_auc:.4f}"
        )
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), args.out)

    print(f"\nBest val AUC: {best_val_auc:.4f} (checkpoint saved to {args.out})")

    model.load_state_dict(torch.load(args.out, map_location=device))
    test_loss, test_auc, test_labels, test_probs = run_epoch(model, test_loader, criterion, device)
    test_preds = (test_probs >= 0.5).astype(int)

    print(f"\nTest loss={test_loss:.4f} AUC={test_auc:.4f}")
    print("\nConfusion matrix (rows=true, cols=predicted, [neg,pos]):")
    print(confusion_matrix(test_labels, test_preds))
    print("\nClassification report:")
    print(classification_report(test_labels, test_preds, target_names=["false_positive", "nodule"]))


if __name__ == "__main__":
    main()
