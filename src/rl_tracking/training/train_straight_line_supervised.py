# Train a supervised DNN to select the correct hit from straight-line candidates.

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

from rl_tracking.models.pointer_network import PointerNetwork


class StraightLineDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame):
        super().__init__()
        self.df = dataframe
        self.states = np.stack(self.df["state"].values).astype(np.float32)
        self.candidate_features = np.stack(self.df["candidate_features"].values).astype(np.float32)
        self.candidate_mask = np.stack(self.df["candidate_mask"].values).astype(np.bool_)
        self.labels = self.df["action"].values.astype(np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        state = torch.from_numpy(self.states[idx])
        candidates = torch.from_numpy(self.candidate_features[idx])
        mask = torch.from_numpy(self.candidate_mask[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return state, candidates, mask, label


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for states, candidates, masks, labels in loader:
        states = states.to(device)
        candidates = candidates.to(device)
        masks = masks.to(device)
        labels = labels.to(device)

        scores = model(states, candidates, mask=masks)
        loss = F.cross_entropy(scores, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * states.size(0)
        preds = torch.argmax(scores, dim=1)
        total_correct += (preds == labels).sum().item()
        total_examples += states.size(0)

    return total_loss / total_examples, total_correct / total_examples


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for states, candidates, masks, labels in loader:
            states = states.to(device)
            candidates = candidates.to(device)
            masks = masks.to(device)
            labels = labels.to(device)
            scores = model(states, candidates, mask=masks)
            loss = F.cross_entropy(scores, labels)
            total_loss += loss.item() * states.size(0)
            preds = torch.argmax(scores, dim=1)
            total_correct += (preds == labels).sum().item()
            total_examples += states.size(0)
    return total_loss / total_examples, total_correct / total_examples


def main():
    parser = argparse.ArgumentParser(description="Train DNN on straight-line candidate dataset")
    parser.add_argument("--data", type=Path, required=True, help="Path to Parquet dataset")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--train-split", type=float, default=0.8)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    num_samples = len(df)
    train_end = int(num_samples * args.train_split)
    val_end = train_end + int(num_samples * args.val_split)

    df_train = df.iloc[:train_end]
    df_val = df.iloc[train_end:val_end]
    df_test = df.iloc[val_end:]

    train_dataset = StraightLineDataset(df_train)
    val_dataset = StraightLineDataset(df_val)
    test_dataset = StraightLineDataset(df_test)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, drop_last=False)

    state_dim = train_dataset.states.shape[1]
    hit_dim = train_dataset.candidate_features.shape[2]
    model = PointerNetwork(state_dim=state_dim, hit_dim=hit_dim, hidden_dim=args.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    device = torch.device(args.device)
    model.to(device)

    best_val_accuracy = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save(model.state_dict(), "straight_line_classifier.pt")
        print(
            f"Epoch {epoch:03d} | Train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"Val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

    model.load_state_dict(torch.load("straight_line_classifier.pt"))
    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"Test loss {test_loss:.4f} accuracy {test_acc:.4f}")


if __name__ == "__main__":
    main()

