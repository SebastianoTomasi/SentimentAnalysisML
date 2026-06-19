import torch
from torch.nn import functional as F


def make_attention_mask(input_ids, pad_id):
    # input_ids.shape = (B, T). True marks real tokens, False marks PAD tokens.
    # Transformer attention uses this mask to ignore padding added to short sentences.
    return input_ids != pad_id


def _get_split_data(split, data_splits):
    # Centralize split lookup so batch helpers raise the same clear error.
    try:
        return data_splits[split]
    except KeyError:
        raise ValueError(f"Invalid split: {split}") from None


def get_classification_batch(split, data_splits, batch_size, device, pad_id):
    split_data = _get_split_data(split, data_splits)

    # Classification examples need two tensors:
    # token IDs for the sentence and one class label for the whole sentence.
    if not isinstance(split_data, (tuple, list)) or len(split_data) != 2:
        raise ValueError(
            "Classification batches require data_splits[split] to be "
            "(input_ids, class_labels)."
        )
    data, targets = split_data

    # Sample random rows for SGD-style training.
    idx = torch.randint(len(data), (batch_size,))
    input_ids = data[idx].to(device)
    labels = targets[idx].to(device)
    attention_mask = make_attention_mask(input_ids, pad_id)
    return input_ids, attention_mask, labels


def make_mlm_inputs(
    input_ids,
    mask_id,
    vocab_size,
    special_token_ids,
    mask_probability=0.15,
    ignore_index=-100,
    generator=None,
):
    """Create BERT-style MLM inputs and labels without masking special tokens."""
    special_token_ids = set(int(token_id) for token_id in special_token_ids)

    # Start by assuming every position can be masked, then remove special tokens
    # such as PAD, CLS, UNK, and MASK from the eligible positions.
    eligible_positions = torch.ones_like(input_ids, dtype=torch.bool)
    for token_id in special_token_ids:
        eligible_positions &= input_ids != token_id

    # Randomly choose the positions that the model must reconstruct.
    rand = torch.rand(
        input_ids.shape,
        generator=generator if input_ids.device.type == "cpu" else None,
        device=input_ids.device,
    )
    selected_positions = (rand < mask_probability) & eligible_positions

    # Make sure every non-empty sentence has at least one prediction target.
    for row in range(input_ids.size(0)):
        if eligible_positions[row].any() and not selected_positions[row].any():
            eligible_idx = torch.where(eligible_positions[row])[0]
            chosen = eligible_idx[
                torch.randint(
                    len(eligible_idx),
                    (1,),
                    generator=generator if input_ids.device.type == "cpu" else None,
                    device=input_ids.device,
                )
            ]
            selected_positions[row, chosen] = True

    # Labels are ignored everywhere except the selected MLM target positions.
    mlm_labels = torch.full_like(input_ids, ignore_index)
    mlm_labels[selected_positions] = input_ids[selected_positions]

    masked_input_ids = input_ids.clone()
    replacement_probability = torch.rand(
        input_ids.shape,
        generator=generator if input_ids.device.type == "cpu" else None,
        device=input_ids.device,
    )

    replace_with_mask = selected_positions & (replacement_probability < 0.8)
    replace_with_random = (
        selected_positions
        & (replacement_probability >= 0.8)
        & (replacement_probability < 0.9)
    )

    # BERT-style corruption: 80% <mask>, 10% random token, 10% unchanged.
    masked_input_ids[replace_with_mask] = mask_id

    regular_token_ids = torch.tensor(
        [token_id for token_id in range(vocab_size) if token_id not in special_token_ids],
        dtype=torch.long,
        device=input_ids.device,
    )
    random_token_indices = torch.randint(
        len(regular_token_ids),
        input_ids.shape,
        generator=generator if input_ids.device.type == "cpu" else None,
        device=input_ids.device,
    )
    random_tokens = regular_token_ids[random_token_indices]
    masked_input_ids[replace_with_random] = random_tokens[replace_with_random]

    return masked_input_ids, mlm_labels


def get_mlm_batch(
    split,
    data_splits,
    batch_size,
    device,
    pad_id,
    mask_id,
    vocab_size,
    special_token_ids,
    mask_probability=0.15,
    ignore_index=-100,
):
    split_data = _get_split_data(split, data_splits)
    # MLM can accept plain input IDs or a tuple where the first item is input IDs.
    # This lets the same split container shape work for both task types.
    data = split_data[0] if isinstance(split_data, tuple) else split_data

    idx = torch.randint(len(data), (batch_size,))
    input_ids = data[idx]
    masked_input_ids, mlm_labels = make_mlm_inputs(
        input_ids,
        mask_id=mask_id,
        vocab_size=vocab_size,
        special_token_ids=special_token_ids,
        mask_probability=mask_probability,
        ignore_index=ignore_index,
    )

    masked_input_ids = masked_input_ids.to(device)
    mlm_labels = mlm_labels.to(device)
    attention_mask = make_attention_mask(masked_input_ids, pad_id)
    return masked_input_ids, attention_mask, mlm_labels


def f1_score(predictions, true_labels, num_classes):
    # Compute macro F1: calculate F1 for each class, then average the classes.
    # This treats minority and majority classes equally.
    f1_scores = []
    for label_id in range(num_classes):
        true_positive = ((predictions == label_id) & (true_labels == label_id)).sum().item()
        false_positive = ((predictions == label_id) & (true_labels != label_id)).sum().item()
        false_negative = ((predictions != label_id) & (true_labels == label_id)).sum().item()

        # If a class is never predicted or never appears, avoid division by zero.
        precision_denominator = true_positive + false_positive
        recall_denominator = true_positive + false_negative
        precision = true_positive / precision_denominator if precision_denominator > 0 else 0.0
        recall = true_positive / recall_denominator if recall_denominator > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        f1_scores.append(f1)

    return sum(f1_scores) / len(f1_scores)


def evaluate_classification(model, X_dev, Y_dev, batch_size, device, loss_fn, pad_id, num_classes):
    """Evaluate a sentence classification model on a full split."""
    model.eval()
    total_loss = 0.0
    total_examples = 0
    predictions = []
    true_labels = []

    with torch.no_grad():
        # Evaluation walks through the split sequentially instead of random sampling,
        # so every dev example contributes exactly once.
        for start in range(0, len(X_dev), batch_size):
            end = start + batch_size
            input_ids = X_dev[start:end].to(device)
            labels = Y_dev[start:end].to(device)
            attention_mask = make_attention_mask(input_ids, pad_id)

            logits = model(input_ids, attention_mask)
            loss = loss_fn(logits, labels)

            # Accumulate a weighted loss because the last batch can be smaller.
            total_loss += loss.item() * len(input_ids)
            total_examples += len(input_ids)
            predictions.append(logits.argmax(dim=-1).cpu())
            true_labels.append(labels.cpu())

    # Concatenate all mini-batch outputs before computing the split-level metric.
    predictions = torch.cat(predictions)
    true_labels = torch.cat(true_labels)
    dev_loss = total_loss / total_examples
    dev_f1 = f1_score(predictions, true_labels, num_classes)
    return dev_loss, dev_f1


@torch.no_grad()
def evaluate_mlm(
    model,
    X,
    batch_size,
    device,
    pad_id,
    mask_id,
    vocab_size,
    special_token_ids,
    mask_probability=0.15,
    ignore_index=-100,
    seed=42,
):
    model.eval()
    total_loss = 0.0
    total_masked_tokens = 0
    correct_masked_tokens = 0
    # A fixed generator makes dev masking repeatable across epochs.
    generator = torch.Generator().manual_seed(seed)

    for start in range(0, len(X), batch_size):
        input_ids = X[start:start + batch_size]
        masked_input_ids, labels = make_mlm_inputs(
            input_ids,
            mask_id=mask_id,
            vocab_size=vocab_size,
            special_token_ids=special_token_ids,
            mask_probability=mask_probability,
            ignore_index=ignore_index,
            generator=generator,
        )
        masked_input_ids = masked_input_ids.to(device)
        labels = labels.to(device)
        attention_mask = make_attention_mask(masked_input_ids, pad_id)

        logits = model(masked_input_ids, attention_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            labels.reshape(-1),
            ignore_index=ignore_index,
            reduction="sum",
        )
        masked_positions = labels != ignore_index
        num_masked_tokens = masked_positions.sum().item()
        if num_masked_tokens == 0:
            continue

        # MLM loss and accuracy are counted only on positions chosen as targets.
        total_loss += loss.item()
        total_masked_tokens += num_masked_tokens
        correct_masked_tokens += (
            logits.argmax(dim=-1)[masked_positions] == labels[masked_positions]
        ).sum().item()

    if total_masked_tokens == 0:
        return 0.0, 0.0

    return (
        total_loss / total_masked_tokens,
        correct_masked_tokens / total_masked_tokens,
    )
