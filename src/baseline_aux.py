import random
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def scipy_to_torch_sparse(x, device):
    """
    Converts a scipy sparse matrix to a torch sparse COO tensor.
    TfidfVectorizer returns a scipy sparse matrix, not a dense matrix.
    """
    x = x.tocoo()

    indices = torch.tensor(
        np.vstack((x.row, x.col)),
        dtype=torch.long,
        device=device,
    )

    values = torch.tensor(x.data, dtype=torch.float32, device=device)

    shape = torch.Size(x.shape)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Sparse invariant checks are implicitly disabled.*",
            category=UserWarning,
        )
        return torch.sparse_coo_tensor(
            indices,
            values,
            shape,
            check_invariants=True,
        )


class TfidfLogisticRegression(nn.Module):
    def __init__(self, num_features, num_classes=2):
        super().__init__()

        # Equivalent to a logistic regression classifier.
        self.linear_layer = nn.Linear(num_features, num_classes)

    def forward(self, x):
        # x: sparse tensor of shape (B, num_features)
        # weight.T: (num_features, num_classes)
        logits = self.linear_layer(x)
        return logits


def iterate_minibatches(X, y, batch_size, shuffle=True):
    indices = np.arange(X.shape[0])

    if shuffle:
        np.random.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]

        X_batch = X[batch_idx]
        y_batch = y[batch_idx]

        yield X_batch, y_batch


def sample_minibatch(X, y, batch_size):
    indices = torch.randint(X.shape[0], (batch_size,)).numpy()
    return X[indices], y[indices]


def build_split_indices(labels, train_ratio):
    labels = torch.tensor(labels, dtype=torch.long)
    train_parts = []
    dev_parts = []

    for label in labels.unique(sorted=True):
        label_indices = (labels == label).nonzero(as_tuple=True)[0]
        label_indices = label_indices[torch.randperm(len(label_indices))]
        split = int(train_ratio * len(label_indices))
        train_parts.append(label_indices[:split])
        dev_parts.append(label_indices[split:])

    train_idx = torch.cat(train_parts)
    dev_idx = torch.cat(dev_parts)
    train_idx = train_idx[torch.randperm(len(train_idx))]
    dev_idx = dev_idx[torch.randperm(len(dev_idx))]

    return train_idx.numpy(), dev_idx.numpy()


@torch.no_grad()
def evaluate(model, X, y, device, batch_size, num_classes):
    model.eval()

    all_preds = []
    total_loss = 0.0
    total_examples = 0

    criterion = nn.CrossEntropyLoss()

    for X_batch, y_batch in iterate_minibatches(X, y, batch_size, shuffle=False):
        X_batch = scipy_to_torch_sparse(X_batch, device)
        y_batch = torch.tensor(y_batch, dtype=torch.long, device=device)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        preds = logits.argmax(dim=-1)

        all_preds.extend(preds.cpu().numpy().tolist())

        batch_size = y_batch.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    avg_loss = total_loss / total_examples

    acc = accuracy_score(y, all_preds)
    precision = precision_score(y, all_preds, average="macro", zero_division=0)
    recall = recall_score(y, all_preds, average="macro", zero_division=0)
    f1 = f1_score(y, all_preds, average="macro", zero_division=0)
    cm = confusion_matrix(y, all_preds, labels=list(range(num_classes)))

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
    }


def snapshot_model(model):
    return {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}


def format_epoch_label(epoch):
    return "initialization" if epoch == 0 else f"epoch {epoch}"


def record_metrics(
    train_stats,
    dev_stats,
    train_losses,
    dev_losses,
    dev_accuracies,
    dev_precisions,
    dev_recalls,
    dev_f1s,
    confusion_matrices,
):
    train_losses.append(train_stats["loss"])
    dev_losses.append(dev_stats["loss"])
    dev_accuracies.append(dev_stats["accuracy"])
    dev_precisions.append(dev_stats["precision"])
    dev_recalls.append(dev_stats["recall"])
    dev_f1s.append(dev_stats["f1"])
    confusion_matrices.append(dev_stats["confusion_matrix"])
