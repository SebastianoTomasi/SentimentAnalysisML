from collections import Counter
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
import pickle

import pandas as pd
import torch
import torch.nn as nn
from torch.nn import functional as F

from src import preprocess


PAD, UNK, CLS, MASK = "<pad>", "<unk>", "<cls>", "<mask>"
SPECIAL_TOKENS = [PAD, UNK, CLS, MASK]


def _tokenizer():
    from src import tokenizer

    return tokenizer


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    context_length: int
    embed_dim: int
    num_heads: int
    head_size: int
    hidden_dim: int
    num_layers: int
    classifier_hidden_dim: int
    num_classes: int = 2
    dropout: float = 0.1
    pad_id: int = 0


def infer_config_from_state_dict(state_dict, pad_id=0, dropout=0.1):
    """Infer the architecture needed to recreate a saved checkpoint."""
    vocab_size, embed_dim = state_dict["encoder.embedding.weight"].shape
    context_length = state_dict["encoder.positional_embedding.weight"].shape[0]
    head_size = state_dict[
        "encoder.transformer_blocks.0.self_attention.heads.0.key.weight"
    ].shape[0]
    hidden_dim = state_dict["encoder.transformer_blocks.0.feed_forward.net.0.weight"].shape[0]

    layer_ids = {
        int(name.split(".")[2])
        for name in state_dict
        if name.startswith("encoder.transformer_blocks.")
    }
    head_ids = {
        int(name.split(".")[5])
        for name in state_dict
        if ".self_attention.heads." in name and name.endswith(".key.weight")
    }

    classifier_hidden_dim = embed_dim // 2
    num_classes = 2
    if "classifier.net.1.weight" in state_dict:
        classifier_hidden_dim = state_dict["classifier.net.1.weight"].shape[0]
        num_classes = state_dict["classifier.net.3.weight"].shape[0]

    return TransformerConfig(
        vocab_size=vocab_size,
        context_length=context_length,
        embed_dim=embed_dim,
        num_heads=len(head_ids),
        head_size=head_size,
        hidden_dim=hidden_dim,
        num_layers=len(layer_ids),
        classifier_hidden_dim=classifier_hidden_dim,
        num_classes=num_classes,
        dropout=dropout,
        pad_id=pad_id,
    )


class SelfAttentionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.key = nn.Linear(config.embed_dim, config.head_size)
        self.query = nn.Linear(config.embed_dim, config.head_size)
        self.value = nn.Linear(config.embed_dim, config.head_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, attention_mask=None):
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        attention_scores = q @ k.transpose(-2, -1)
        attention_scores = attention_scores / self.config.head_size**0.5

        if attention_mask is not None:
            attention_mask = attention_mask.bool()
            key_mask = attention_mask[:, None, :]
            query_mask = attention_mask[:, :, None]
            attention_scores = attention_scores.masked_fill(~key_mask, float("-inf"))

        attention_weights = F.softmax(attention_scores, dim=-1)
        if attention_mask is not None:
            attention_weights = attention_weights * query_mask.to(attention_weights.dtype)
        attention_weights = self.dropout(attention_weights)
        return attention_weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = nn.ModuleList([SelfAttentionHead(config) for _ in range(config.num_heads)])
        self.proj = nn.Linear(config.head_size * config.num_heads, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, attention_mask=None):
        out = torch.cat([head(x, attention_mask) for head in self.heads], dim=-1)
        out = self.proj(out)
        return self.dropout(out)


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.embed_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.embed_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attention = MultiHeadAttention(config)
        self.feed_forward = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.ln2 = nn.LayerNorm(config.embed_dim)

    def forward(self, x, attention_mask=None):
        norm_x = self.ln1(x)
        x = x + self.self_attention(norm_x, attention_mask)
        norm_x = self.ln2(x)
        x = x + self.feed_forward(norm_x)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        return x


class BertLikeEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pad_id = config.pad_id
        self.embedding = nn.Embedding(
            config.vocab_size,
            config.embed_dim,
            padding_idx=self.pad_id,
        )
        self.positional_embedding = nn.Embedding(config.context_length, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.ln_f = nn.LayerNorm(config.embed_dim)

    def forward(self, token_ids, attention_mask=None):
        _, sequence_length = token_ids.shape
        if sequence_length > self.config.context_length:
            raise ValueError(
                f"Sequence length {sequence_length} is longer than "
                f"context_length={self.config.context_length}."
            )

        if attention_mask is None:
            attention_mask = token_ids != self.pad_id
        else:
            attention_mask = attention_mask.to(device=token_ids.device, dtype=torch.bool)

        token_embeddings = self.embedding(token_ids)
        position_ids = torch.arange(sequence_length, device=token_ids.device)
        position_embeddings = self.positional_embedding(position_ids)
        x = token_embeddings + position_embeddings[None, :, :]
        x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        x = self.dropout(x)

        for block in self.transformer_blocks:
            x = block(x, attention_mask)

        out = self.ln_f(x)
        return out * attention_mask.unsqueeze(-1).to(out.dtype)


class MaskedLanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = BertLikeEncoder(config)
        self.decoder = nn.Linear(config.embed_dim, config.vocab_size)

    def forward(self, token_ids, attention_mask=None):
        return self.decoder(self.encoder(token_ids, attention_mask))


class SentimentClassificationHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.embed_dim, config.classifier_hidden_dim),
            nn.GELU(),
            nn.Linear(config.classifier_hidden_dim, config.num_classes),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class SentimentClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = BertLikeEncoder(config)
        self.classifier = SentimentClassificationHead(config)
        self.pad_id = config.pad_id

    def forward(self, token_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = token_ids != self.pad_id
        else:
            attention_mask = attention_mask.bool()

        contextual_embeddings = self.encoder(token_ids, attention_mask)
        cls_repr = contextual_embeddings[:, 0, :]
        return self.classifier(cls_repr)


def load_checkpoint_model(path, device=None):
    """Load either an MLM or sentiment checkpoint and return checkpoint, model, config."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint["model_state_dict"]
    config = infer_config_from_state_dict(state_dict)
    model_cls = MaskedLanguageModel if any(k.startswith("decoder.") for k in state_dict) else SentimentClassifier
    model = model_cls(config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return checkpoint, model, config


def load_histories(checkpoint_dirs=("checkpoints copy", "checkpoints")):
    rows = []
    for checkpoint_dir in checkpoint_dirs:
        for path in sorted(Path(checkpoint_dir).glob("*.pt")):
            checkpoint = torch.load(path, map_location="cpu")
            history = checkpoint.get("history", {})
            rows.append(
                {
                    "run": checkpoint_dir,
                    "checkpoint": path.name,
                    "phase": checkpoint.get("phase", "mlm"),
                    "epoch": checkpoint.get("epoch"),
                    "best_epoch": checkpoint.get("best_epoch"),
                    "best_dev_loss": checkpoint.get("best_dev_loss"),
                    "best_dev_accuracy": checkpoint.get("best_dev_accuracy"),
                    "best_dev_f1": checkpoint.get("best_dev_f1"),
                    "history": history,
                    "path": str(path),
                }
            )
    return pd.DataFrame(rows)


def build_or_load_metadata(
    data_path="data/reviews.csv",
    cache_path="outputs/exploration_metadata.pkl",
    seed=42,
    train_ratio=0.8,
    reviews_subset_size=200_000,
    min_freq=2,
    max_vocab_size=15_000,
):
    """Rebuild the token vocabulary/splits used by the training notebook, with caching."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        with cache_path.open("rb") as file:
            metadata = pickle.load(file)
        required_keys = {"data", "train_idx", "dev_idx", "vocabulary", "stoi", "itos"}
        data_columns = set(getattr(metadata.get("data"), "columns", []))
        if required_keys.issubset(metadata) and {"text", "label"}.issubset(data_columns):
            return metadata

    data = pd.read_csv(data_path, usecols=["Text", "Score"])
    data = data.rename(columns={"Text": "text", "Score": "score"}).dropna()
    data["text"] = data["text"].astype(str)
    data = data[data["score"] != 3].copy()
    data["label"] = (data["score"] >= 4).astype(int)
    data = data[["text", "label"]]

    if reviews_subset_size is not None:
        subset_size = min(reviews_subset_size, len(data))
        data = data.sample(n=subset_size, random_state=seed).reset_index(drop=True)

    cleaned_sentences = [preprocess.clean_text(text) for text in data["text"]]
    hf_tokenizer = _tokenizer()
    tokenized_sentences = [
        hf_tokenizer.pretrained_tokenize(sentence) for sentence in cleaned_sentences
    ]

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(tokenized_sentences), generator=generator)
    split = int(train_ratio * len(tokenized_sentences))
    train_idx = indices[:split]
    dev_idx = indices[split:]

    train_tokenized = [tokenized_sentences[i] for i in train_idx.tolist()]
    counter = Counter(chain.from_iterable(train_tokenized))
    regular_tokens = [
        token
        for token, count in counter.most_common()
        if count >= min_freq and token not in SPECIAL_TOKENS
    ]
    vocabulary = SPECIAL_TOKENS + regular_tokens[: max_vocab_size - len(SPECIAL_TOKENS)]
    stoi = {token: i for i, token in enumerate(vocabulary)}
    itos = {i: token for token, i in stoi.items()}

    metadata = {
        "data": data,
        "train_idx": train_idx,
        "dev_idx": dev_idx,
        "vocabulary": vocabulary,
        "stoi": stoi,
        "itos": itos,
        "special_tokens": SPECIAL_TOKENS,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as file:
        pickle.dump(metadata, file)
    return metadata


def encode_tokens(tokens, stoi, config):
    token_ids = [stoi[CLS]] + [stoi.get(token, stoi[UNK]) for token in tokens]
    token_ids = token_ids[: config.context_length]
    token_ids.extend([config.pad_id] * (config.context_length - len(token_ids)))
    return token_ids


def encode_texts(texts, stoi, config, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    hf_tokenizer = _tokenizer()
    for text in texts:
        cleaned = preprocess.clean_text(text)
        tokens = hf_tokenizer.pretrained_tokenize(cleaned)
        rows.append(encode_tokens(tokens, stoi, config))
    input_ids = torch.tensor(rows, dtype=torch.long, device=device)
    return input_ids, input_ids != config.pad_id


@torch.no_grad()
def predict_sentiment(model, texts, stoi, label_names=None):
    if label_names is None:
        label_names = {0: "negative", 1: "positive"}
    device = next(model.parameters()).device
    input_ids, attention_mask = encode_texts(texts, stoi, model.config, device)
    probabilities = F.softmax(model(input_ids, attention_mask), dim=-1).cpu()
    predictions = probabilities.argmax(dim=-1).tolist()
    return pd.DataFrame(
        {
            "text": list(texts),
            "prediction": [label_names[index] for index in predictions],
            "negative": probabilities[:, 0].tolist(),
            "positive": probabilities[:, 1].tolist(),
        }
    )


@torch.no_grad()
def sentence_embeddings(model, texts, stoi, batch_size=64, pooling="cls"):
    device = next(model.parameters()).device
    all_embeddings = []
    for start in range(0, len(texts), batch_size):
        input_ids, attention_mask = encode_texts(
            texts[start : start + batch_size],
            stoi,
            model.config,
            device,
        )
        contextual = model.encoder(input_ids, attention_mask)
        if pooling == "mean":
            mask = attention_mask.unsqueeze(-1).to(contextual.dtype)
            embeddings = (contextual * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        else:
            embeddings = contextual[:, 0, :]
        all_embeddings.append(embeddings.cpu())
    return torch.cat(all_embeddings, dim=0).numpy()
