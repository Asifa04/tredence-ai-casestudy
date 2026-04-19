"""
Self-Pruning Neural Network on CIFAR-10
========================================
Case Study Submission – Tredence AI Engineering Internship
Author: Syed Asifa

Description:
    Implements a feed-forward neural network with custom PrunableLinear layers.
    Each weight has a learnable gate (sigmoid-activated gate_scores).
    A sparsity regularization (L1 on gates) encourages gates to collapse to 0,
    effectively pruning weights during training itself.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np


# ─────────────────────────────────────────────
# Part 1: PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A custom linear layer augmented with learnable gate parameters.

    For each weight w_ij, a corresponding gate_score g_ij is learned.
    The gate is computed as: gate = sigmoid(gate_score) ∈ (0, 1)
    Pruned weight: pruned_w_ij = w_ij * gate_ij
    Forward:       output = input @ pruned_weight.T + bias

    Gradients flow through both `weight` and `gate_scores` via autograd,
    since sigmoid and element-wise multiplication are differentiable.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias parameters
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Gate scores: initialized at -4 (sigmoid(-4) ≈ 0.018) — gates start almost pruned
        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), -4.0))

        # Initialize weights with Kaiming uniform (good default for ReLU networks)
        nn.init.kaiming_uniform_(self.weight, nonlinearity='relu')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute gates in (0, 1) via sigmoid
        gates = torch.sigmoid(self.gate_scores)

        # Element-wise multiplication: prune weights by gates
        pruned_weights = self.weight * gates

        # Standard linear operation: gradients flow through both weight and gate_scores
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached) for analysis."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_count(self, threshold: float = 1e-2) -> tuple:
        """Return (num_pruned, total) weights below threshold."""
        gates = self.get_gates()
        pruned = (gates < threshold).sum().item()
        total = gates.numel()
        return pruned, total


# ─────────────────────────────────────────────
# Network Definition using PrunableLinear
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 classification.
    CIFAR-10 images: 3×32×32 = 3072 input features.
    Uses PrunableLinear layers so weights can be gated out during training.
    """

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()

        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        self.fc4 = PrunableLinear(128, 10)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x

    def sparsity_loss(self) -> torch.Tensor:
        """
        Mean of all gate values across all PrunableLinear layers.
        Using mean (not sum) keeps the sparsity loss scaled regardless of
        network size, making lambda values intuitive and comparable.
        Minimizing this pushes gates toward 0, effectively pruning weights.
        """
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                all_gates.append(gates.flatten())
        return torch.cat(all_gates).mean()


    def get_all_gates(self) -> np.ndarray:
        """Collect all gate values across all prunable layers."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gates().flatten().numpy())
        return np.concatenate(all_gates)

    def global_sparsity(self, threshold: float = 1e-2) -> float:
        """Return the percentage of weights with gate < threshold."""
        total_pruned, total_weights = 0, 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                p, t = module.sparsity_count(threshold)
                total_pruned += p
                total_weights += t
        return 100.0 * total_pruned / total_weights if total_weights > 0 else 0.0


# ─────────────────────────────────────────────
# Part 3: Data Loading
# ─────────────────────────────────────────────

def get_dataloaders(batch_size: int = 128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    train_set = datasets.CIFAR10(root='./data', train=True,
                                 download=True, transform=transform)
    test_set = datasets.CIFAR10(root='./data', train=False,
                                download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=256,
                             shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# Training and Evaluation Functions
# ─────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, lam: float, device: str) -> tuple:
    """Train for one epoch. Returns (avg_total_loss, avg_cls_loss, avg_sparsity_loss)."""
    model.train()
    total_loss_sum = cls_loss_sum = sparse_loss_sum = 0.0
    correct = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        logits = model(images)
        cls_loss = criterion(logits, labels)
        s_loss = model.sparsity_loss()

        # Total loss: classification + λ * sparsity
        total_loss = cls_loss + lam * s_loss

        total_loss.backward()
        optimizer.step()

        total_loss_sum += total_loss.item()
        cls_loss_sum += cls_loss.item()
        sparse_loss_sum += s_loss.item()
        correct += (logits.argmax(1) == labels).sum().item()

    n = len(loader)
    return total_loss_sum / n, cls_loss_sum / n, sparse_loss_sum / n


def evaluate(model, loader, device: str) -> float:
    """Evaluate model accuracy on loader."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


# ─────────────────────────────────────────────
# Main: Train for multiple λ values and report
# ─────────────────────────────────────────────

def run_experiment(lam: float, train_loader, test_loader,
                   device: str, epochs: int = 15) -> dict:
    """Run a full training run for a given λ and return results dict."""
    print(f"\n{'='*55}")
    print(f"  λ = {lam}  (sparsity regularization strength)")
    print(f"{'='*55}")

    model = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    gate_params = [p for n, p in model.named_parameters() if 'gate_scores' in n]
    other_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]

    # Phase 1: Train weights only (5 epochs) - learn good representations first
    print("  [Phase 1] Training weights only (5 epochs)...")
    for p in gate_params:
        p.requires_grad = False
    opt1 = optim.Adam(other_params, lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, 6):
        train_epoch(model, train_loader, opt1, criterion, 0.0, device)
    acc = evaluate(model, train_loader, device)
    print(f"  Done. TrainAcc: {acc:.1f}%")

    # Phase 2: Freeze weights, train gates only with sparsity pressure (5 epochs)
    print("  [Phase 2] Pruning gates only (5 epochs)...")
    for p in other_params:
        p.requires_grad = False
    for p in gate_params:
        p.requires_grad = True
    opt2 = optim.Adam(gate_params, lr=5e-3)
    for epoch in range(1, 6):
        train_epoch(model, train_loader, opt2, criterion, lam, device)
        sparsity = model.global_sparsity()
        print(f"  Gate Epoch {epoch}/5 | Sparsity: {sparsity:.1f}%")

    # Phase 3: Fine-tune weights only, keep gates frozen to preserve sparsity
    print("  [Phase 3] Fine-tuning weights only, gates frozen (5 epochs)...")
    for p in other_params:
        p.requires_grad = True
    for p in gate_params:
        p.requires_grad = False  # freeze gates so sparsity is preserved
    opt3 = optim.Adam(other_params, lr=1e-4, weight_decay=1e-4)
    for epoch in range(1, 6):
        total_loss, cls_loss, sp_loss = train_epoch(
            model, train_loader, opt3, criterion, 0.0, device)
        if epoch == 5:
            sparsity = model.global_sparsity()
            train_acc = evaluate(model, train_loader, device)
            print(f"  Epoch {epoch}/5 | TotalLoss: {total_loss:.4f} | TrainAcc: {train_acc:.1f}% | Sparsity: {sparsity:.1f}%")

    test_acc = evaluate(model, test_loader, device)
    sparsity = model.global_sparsity()
    gates = model.get_all_gates()

    print(f"\n  ✓ Final Test Accuracy : {test_acc:.2f}%")
    print(f"  ✓ Final Sparsity Level: {sparsity:.2f}%  "
          f"(gates < 1e-2)")

    return {"lam": lam, "test_acc": test_acc, "sparsity": sparsity,
            "gates": gates, "model": model}


def plot_gate_distribution(results: list, best_lam: float):
    """Plot gate value distributions for all λ values."""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]

    for ax, r in zip(axes, results):
        gates = r["gates"]
        ax.hist(gates, bins=80, color='steelblue', edgecolor='white', linewidth=0.3)
        ax.set_title(f"λ = {r['lam']}\nAcc: {r['test_acc']:.1f}%  "
                     f"Sparsity: {r['sparsity']:.1f}%", fontsize=10)
        ax.set_xlabel("Gate Value", fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.axvline(x=0.01, color='red', linestyle='--', linewidth=1, label='threshold (0.01)')
        ax.legend(fontsize=8)
        spike = (gates < 0.01).sum()
        ax.annotate(f'{spike:,} pruned\n({100*spike/len(gates):.1f}%)',
                    xy=(0.01, ax.get_ylim()[1] * 0.8 if ax.get_ylim()[1] > 0 else 1),
                    fontsize=8, color='red')

    fig.suptitle("Gate Value Distributions – Self-Pruning Network (CIFAR-10)",
                 fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig("gate_distributions.png", dpi=150, bbox_inches='tight')
    print("\n  Gate distribution plot saved → gate_distributions.png")


def print_results_table(results: list):
    """Print a markdown-style results table."""
    print("\n" + "="*60)
    print("  RESULTS SUMMARY")
    print("="*60)
    print(f"  {'Lambda':<12} {'Test Accuracy':<18} {'Sparsity Level (%)'}")
    print(f"  {'-'*10:<12} {'-'*16:<18} {'-'*18}")
    for r in results:
        print(f"  {r['lam']:<12} {r['test_acc']:.2f}%{'':<12} {r['sparsity']:.2f}%")
    print("="*60)


if __name__ == "__main__":
    # ── Configuration ───────────────────────────────────────────
    EPOCHS = 15          # Increase to 30+ for better results in real runs
    BATCH_SIZE = 128
    LAMBDA_VALUES = [0.01, 0.1, 0.5]   # Low, Medium, High sparsity
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {DEVICE}")
    print(f"Epochs: {EPOCHS} | Batch size: {BATCH_SIZE}")
    print(f"λ values to test: {LAMBDA_VALUES}")

    # ── Data ────────────────────────────────────────────────────
    train_loader, test_loader = get_dataloaders(BATCH_SIZE)

    # ── Run experiments ─────────────────────────────────────────
    results = []
    for lam in LAMBDA_VALUES:
        res = run_experiment(lam, train_loader, test_loader, DEVICE, EPOCHS)
        results.append(res)

    # ── Report ──────────────────────────────────────────────────
    print_results_table(results)

    # ── Plot: best model = highest accuracy ─────────────────────
    best = max(results, key=lambda r: r["test_acc"])
    plot_gate_distribution(results, best["lam"])

    print("\nDone. Check gate_distributions.png for the gate distribution plot.")
