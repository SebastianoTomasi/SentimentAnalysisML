import pandas as pd
import torch
import torch.nn as nn

from sklearn.feature_extraction.text import TfidfVectorizer

from baseline_aux import (
    TfidfLogisticRegression,
    build_split_indices,
    evaluate,
    format_epoch_label,
    record_metrics,
    sample_minibatch,
    scipy_to_torch_sparse,
    set_seed,
    snapshot_model,
)


SEED = 42
TRAIN_PATH = "data/train.csv"

BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 0.05
TRAIN_RATIO = 0.9
PATIENCE = 4
MIN_DELTA = 1e-4
NUM_CLASSES = 2


def main():
    set_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Load data
    df = pd.read_csv(TRAIN_PATH, usecols=["Sentence", "Label"])
    df = df.rename(columns={"Sentence": "text", "Label": "label"}).dropna()

    texts = df["text"].astype(str).values
    labels = df["label"].astype(int).values

    # 2. Train/dev split
    train_idx, dev_idx = build_split_indices(labels, TRAIN_RATIO)
    X_train_text, X_dev_text = texts[train_idx], texts[dev_idx]
    y_train, y_dev = labels[train_idx], labels[dev_idx]

    # 3. TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_dev = vectorizer.transform(X_dev_text)

    print(f"Train matrix shape: {X_train.shape}")
    print(f"Dev matrix shape:   {X_dev.shape}")

    # 4. PyTorch logistic regression model
    num_features = X_train.shape[1]

    model = TfidfLogisticRegression(
        num_features=num_features,
        num_classes=NUM_CLASSES,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    steps_per_epoch = len(y_train) // BATCH_SIZE
    train_losses = []
    dev_losses = []
    dev_accuracies = []
    dev_precisions = []
    dev_recalls = []
    dev_f1s = []
    confusion_matrices = []

    train_stats = evaluate(model, X_train, y_train, device, BATCH_SIZE, NUM_CLASSES)
    dev_stats = evaluate(model, X_dev, y_dev, device, BATCH_SIZE, NUM_CLASSES)
    record_metrics(
        train_stats,
        dev_stats,
        train_losses,
        dev_losses,
        dev_accuracies,
        dev_precisions,
        dev_recalls,
        dev_f1s,
        confusion_matrices,
    )

    best_dev_loss = dev_stats["loss"]
    best_epoch = 0
    best_state = snapshot_model(model)
    epochs_without_improvement = 0

    print(
        "initialization: "
        f"train loss {train_stats['loss']:.4f} | "
        f"dev loss {dev_stats['loss']:.4f} | "
        f"dev F1 {dev_stats['f1']:.4f}"
    )

    # 5. Training loop
    for epoch in range(1, EPOCHS + 1):
        model.train()

        for _ in range(steps_per_epoch):
            X_batch, y_batch = sample_minibatch(X_train, y_train, BATCH_SIZE)
            X_batch = scipy_to_torch_sparse(X_batch, device)
            y_batch = torch.tensor(y_batch, dtype=torch.long, device=device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_stats = evaluate(model, X_train, y_train, device, BATCH_SIZE, NUM_CLASSES)
        dev_stats = evaluate(model, X_dev, y_dev, device, BATCH_SIZE, NUM_CLASSES)
        record_metrics(
            train_stats,
            dev_stats,
            train_losses,
            dev_losses,
            dev_accuracies,
            dev_precisions,
            dev_recalls,
            dev_f1s,
            confusion_matrices,
        )

        improved = dev_stats["loss"] < best_dev_loss - MIN_DELTA
        if improved:
            best_dev_loss = dev_stats["loss"]
            best_epoch = epoch
            best_state = snapshot_model(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"epoch {epoch}: "
            f"train loss {train_stats['loss']:.4f} | "
            f"dev loss {dev_stats['loss']:.4f} | "
            f"dev F1 {dev_stats['f1']:.4f} | "
            f"best epoch {best_epoch}"
        )

        if epochs_without_improvement >= PATIENCE:
            print(f"early stopping: no dev loss improvement for {PATIENCE} epochs")
            break

    model.load_state_dict(best_state)
    print(f"Restored best model from {format_epoch_label(best_epoch)} with dev loss {best_dev_loss:.4f}")

    best_index = min(range(len(dev_losses)), key=lambda i: dev_losses[i])
    best_metrics = {
        "Accuracy": dev_accuracies[best_index],
        "Macro precision": dev_precisions[best_index],
        "Macro recall": dev_recalls[best_index],
        "Macro F1-score": dev_f1s[best_index],
    }
    best_confusion_matrix = confusion_matrices[best_index]

    print()
    print(f"Best validation epoch by dev loss: {format_epoch_label(best_index)}")
    for name, value in best_metrics.items():
        print(f"{name}: {value:.4f}")
    print()
    print("Dev confusion matrix at best dev-loss epoch:")
    print(best_confusion_matrix)


if __name__ == "__main__":
    main()
    