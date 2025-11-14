"""
Uses the built-in sklearn digits dataset, trains a tiny feedforward neural network in PyTorch, 
prints accuracy, and shows a few sample predictions. 
Clean, fast, and teaches the mechanics you need before moving to CNNs and MNIST.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

# 1) Load & prep data (8x8 images, 0-9)
digits = load_digits()
X = digits.images         # shape (n_samples, 8, 8)
y = digits.target         # shape (n_samples,)

# flatten images to vectors for a simple dense net
n_samples = X.shape[0]
X = X.reshape(n_samples, -1).astype(np.float32)  # shape (n_samples, 64)

# scale inputs (helps optimization)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# train / val split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# convert to PyTorch tensors
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_train_t = torch.from_numpy(X_train).to(device)
y_train_t = torch.from_numpy(y_train).long().to(device)
X_val_t = torch.from_numpy(X_val).to(device)
y_val_t = torch.from_numpy(y_val).long().to(device)

# 2) Model: small MLP
class SmallMLP(nn.Module):
    def __init__(self, input_dim=64, hidden=128, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),
            nn.Linear(hidden//2, n_classes)
        )
    def forward(self, x):
        return self.net(x)

model = SmallMLP().to(device)

# 3) Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 4) Training loop (simple, few epochs)
def train_epoch(model, X, y, optimizer, criterion, batch_size=64):
    model.train()
    perm = torch.randperm(X.shape[0])
    total_loss = 0.0
    for i in range(0, X.shape[0], batch_size):
        idx = perm[i:i+batch_size]
        xb = X[idx]
        yb = y[idx]
        logits = model(xb)
        loss = criterion(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / X.shape[0]

def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(X)
        preds = logits.argmax(dim=1)
        acc = (preds == y).float().mean().item()
    return acc, preds.cpu().numpy()

epochs = 30
for ep in range(1, epochs+1):
    loss = train_epoch(model, X_train_t, y_train_t, optimizer, criterion)
    if ep % 5 == 0 or ep == 1:
        acc_train, _ = evaluate(model, X_train_t, y_train_t)
        acc_val, _ = evaluate(model, X_val_t, y_val_t)
        print(f"Epoch {ep:02d} | loss {loss:.4f} | train_acc {acc_train:.3f} | val_acc {acc_val:.3f}")

# 5) Final eval and show some predictions
val_acc, preds = evaluate(model, X_val_t, y_val_t)
print(f"\nFinal validation accuracy: {val_acc:.3f}")

# visualize a few samples (original images are in digits.images; need to map indices)
_, X_val_idx = train_test_split(np.arange(n_samples), test_size=0.2, random_state=42, stratify=y)
# show first 10 in validation split
fig, axes = plt.subplots(2, 5, figsize=(10,4))
axes = axes.ravel()
for i in range(10):
    idx = X_val_idx[i]
    axes[i].imshow(digits.images[idx], cmap="gray")
    # get model prediction for that idx (we must transform and scale it)
    x_vec = scaler.transform(digits.images[idx].reshape(1, -1).astype(np.float32))
    with torch.no_grad():
        logit = model(torch.from_numpy(x_vec).to(device))
        pred = int(logit.argmax().cpu().numpy())
    axes[i].set_title(f"pred: {pred}\ntrue: {digits.target[idx]}")
    axes[i].axis("off")
plt.tight_layout()
plt.show()