import os, sys, json, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.amp import GradScaler, autocast
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
import scanpy as sc
import scipy.sparse as sp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Setup
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.append("./scFoundation/model")
from finetune_model import LinearProbingClassifier

def seed_all(seed=42):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
seed_all(42)

def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        local_rank, rank, world_size = 0, 0, 1
    return local_rank, rank, world_size

local_rank, rank, world_size = setup_ddp()
is_main = (rank == 0)
device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

# Load and prepare data
DATA_FILE = "bacteria_counts_tags.h5ad"
adata = sc.read_h5ad(DATA_FILE)
adata.obs_names_make_unique()

labels = pd.to_numeric(adata.obs["label"], errors="raise").astype(int).values
pos_idx = np.where(labels == 1)[0]
neg_idx = np.where(labels == 0)[0]

# Sample 200,000 per class
sample_size = min(350000, len(pos_idx), len(neg_idx))
sample_idx = np.concatenate([
    np.random.choice(pos_idx, sample_size, replace=False),
    np.random.choice(neg_idx, sample_size, replace=False)
])
np.random.shuffle(sample_idx)

adata_sampled = adata[sample_idx, :].copy()
labels = pd.to_numeric(adata_sampled.obs["label"], errors="raise").astype(int).values
labels_tensor = torch.tensor(labels, dtype=torch.long)

if is_main:
    print(f"Total samples: {len(labels)} ({sample_size} per class)")

# Prepare sparse matrix
X = adata_sampled.layers["counts"] if "counts" in adata_sampled.layers else adata_sampled.X
X = X.tocsr() if sp.isspmatrix(X) else sp.csr_matrix(X)

if is_main:
    with open("gene_order.json","w") as f:
        json.dump(list(map(str, adata_sampled.var_names)), f)

# Tokenization with top-128 genes sorted by expression
top_k = 128 #64
gene_token_base = 3

def build_tokens_sorted_topk(X_csr, top_k=128, batch_tok=2000, base=3):
    N, G = X_csr.shape
    out = np.zeros((N, top_k+1), dtype=np.int64)
    out[:, 0] = 1  # CLS token
    
    for s in range(0, N, batch_tok):
        e = min(N, s + batch_tok)
        dense = X_csr[s:e].toarray()
        
        for i in range(e - s):
            cell_exp = dense[i]
            nonzero_idx = np.where(cell_exp > 0)[0]
            
            if len(nonzero_idx) > 0:
                nonzero_exp = cell_exp[nonzero_idx]
                sorted_order = np.argsort(-nonzero_exp)
                sorted_indices = nonzero_idx[sorted_order]
                k = min(top_k, len(sorted_indices))
                out[s+i, 1:k+1] = sorted_indices[:k] + base
    
    return torch.from_numpy(out)

input_tokens = build_tokens_sorted_topk(X, top_k=top_k, batch_tok=2000, base=gene_token_base)

# Train/test split
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_index, test_index = next(sss.split(np.zeros_like(labels), labels))

if world_size > 1:
    payload = [train_index, test_index] if is_main else [None, None]
    dist.broadcast_object_list(payload, src=0)
    train_index, test_index = payload

# Create datasets and loaders
# For 400k samples, recommended batch sizes: 256-512 for better GPU utilization
PER_GPU_BATCH = 256  
NUM_WORKERS = 4

train_ds = TensorDataset(input_tokens[train_index], labels_tensor[train_index])
test_ds = TensorDataset(input_tokens[test_index], labels_tensor[test_index])

train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
test_sampler = DistributedSampler(test_ds, shuffle=False) if world_size > 1 else None

train_loader = DataLoader(
    train_ds, batch_size=PER_GPU_BATCH, sampler=train_sampler,
    shuffle=(train_sampler is None), num_workers=NUM_WORKERS,
    pin_memory=True, persistent_workers=True
)
test_loader = DataLoader(
    test_ds, batch_size=PER_GPU_BATCH, sampler=test_sampler,
    shuffle=False, num_workers=NUM_WORKERS,
    pin_memory=True, persistent_workers=True
)

# Initialize model
model = LinearProbingClassifier(
    ckpt_path='./scFoundation/model/models/models_encoder_only.ckpt',
    frozenmore=True
)
model.build()
model.to(device)

if world_size > 1:
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

# Training configuration for 400k samples
EPOCHS = 200
LR = 5e-4  # Higher LR for larger dataset
WD = 1e-2
GRADIENT_CLIP = 1.0

opt = AdamW((p for p in model.parameters() if p.requires_grad), lr=LR, weight_decay=WD)
crit = nn.CrossEntropyLoss()
scaler = GradScaler(enabled=True)

# Cosine annealing scheduler
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR/100)

# Storage for metrics
train_losses, train_accs = [], []
test_losses, test_accs = [], []
best_acc = 0.0

if is_main:
    print(f"Starting training: {EPOCHS} epochs, batch_size={PER_GPU_BATCH}, LR={LR}")

train_start = time.time()

for epoch in range(1, EPOCHS + 1):
    if world_size > 1 and train_sampler:
        train_sampler.set_epoch(epoch)
    
    # Training
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    
    for xb, yb in train_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        
        opt.zero_grad()
        with autocast(device_type='cuda', enabled=True):
            logits = model({'x': xb, 'targets': yb})
            loss = crit(logits, yb)
        
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        scaler.step(opt)
        scaler.update()
        
        total_loss += loss.item() * yb.size(0)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        seen += yb.size(0)
    
    train_loss = total_loss / seen
    train_acc = correct / seen
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    
    # Evaluation
    model.eval()
    test_loss, test_correct, test_seen = 0.0, 0, 0
    
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            
            with autocast(device_type='cuda', enabled=True):
                logits = model({'x': xb, 'targets': yb})
                loss = crit(logits, yb)
            
            test_loss += loss.item() * yb.size(0)
            test_correct += (logits.argmax(dim=1) == yb).sum().item()
            test_seen += yb.size(0)
    
    test_loss = test_loss / test_seen
    test_acc = test_correct / test_seen
    test_losses.append(test_loss)
    test_accs.append(test_acc)
    
    scheduler.step()
    
    # Save best model
    if test_acc > best_acc:
        best_acc = test_acc
        if is_main:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.module.state_dict() if world_size > 1 else model.state_dict(),
                'test_accuracy': test_acc
            }, 'best_model.pt')
    
    if is_main and epoch % 5 == 0:
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}")

if is_main:
    print(f"Training completed in {(time.time()-train_start)/60:.1f} minutes")
    print(f"Best test accuracy: {best_acc:.4f}")
    
    # Save final model
    torch.save({
        'model_state_dict': model.module.state_dict() if world_size > 1 else model.state_dict(),
        'test_accuracy': test_accs[-1]
    }, 'final_model.pt')
    
    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    epochs_range = range(1, EPOCHS + 1)
    
    ax1.plot(epochs_range, train_losses, 'b-', label='Train')
    ax1.plot(epochs_range, test_losses, 'r-', label='Test')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs_range, train_accs, 'b-', label='Train')
    ax2.plot(epochs_range, test_accs, 'r-', label='Test')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Test Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150)
    plt.close()
    
    # Final evaluation - lightweight
    model.eval()
    y_true, y_pred = [], []
    
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            
            with autocast(device_type='cuda', enabled=True):
                logits = model({'x': xb, 'targets': yb})
            
            y_true.extend(yb.cpu().numpy())
            y_pred.extend(logits.argmax(dim=1).cpu().numpy())
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    print(f"\nFinal Test Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"F1 Score: {f1_score(y_true, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    
    print("Training complete! Generated files:")
    print("  - best_model.pt")
    print("  - final_model.pt")
    print("  - training_curves.png")

if world_size > 1:
    dist.destroy_process_group()