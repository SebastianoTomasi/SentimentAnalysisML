# Transformer-Based Sentiment Analysis

The goal of this repository is to clearly show how a BERT-like sentiment analysis pipeline can be built from scratch.

This repository was created for an ML exam, so its purpose is purely instructional and pedagogical.

The most important, curated, and well-commented file is `main.ipynb`, which contains the main sentiment analysis pipeline. It is based on a pretrained transformer encoder that is later fine-tuned with a sentiment classification head. The goal of this notebook is to illustrate the whole pipeline: importing and cleaning the data, tokenization, encoding, model construction, pretraining, fine-tuning, and inference. I left out only a few functions whose implementation is more complex than their conceptual role, such as the tokenizer, or functions that are not especially useful for the pedagogical flow, such as model evaluation utilities.

`SATransformer.ipynb` was my first attempt. In that version, I skipped the pretraining step. I kept it in the repository to show how important pretraining is: without pretraining, the Sentiment Analysis Transformer is outperformed by a very simple TF-IDF vectorization followed by logistic regression. With pretraining, instead, the model can significantly improve its performance. Note also that the dataset used there is different from the one used in `main.ipynb`. I later changed the dataset because the first one was too small for such a powerful model, and the model was overfitting badly.

`Inspect.ipynb` is entirely AI-written. It provides visualizations and insights into the training process and the inner workings of the model. For example, it shows semantic clustering and the clear separation between positive and negative sentiment reviews.

## Repository Structure

- `main.ipynb`: main notebook for the complete BERT-like pipeline.
- `SATransformer.ipynb`: earlier transformer experiment without pretraining.
- `Inspect.ipynb`: checkpoint exploration, visualizations, and qualitative probes.
- `src/`: helper code for preprocessing, tokenization, training, baselines, and model exploration.
- `data/`: datasets used by the notebooks and baseline script.
- `checkpoints/`: saved model checkpoints produced by the main training workflow.

## Requirements

- Python 3.14 or newer, matching `pyproject.toml` and `.python-version`.
- `uv` for environment creation and dependency installation.
- PyTorch. The code imports `torch` directly, but PyTorch is not currently declared in `pyproject.toml`, so install it separately.
- A CUDA-capable GPU is strongly recommended for training. CPU inference is practical, but full training on CPU will be very slow.

## Installation

Clone the repository and enter it:

```bash
git clone <repository-url>
cd SentimentAnalysisML
```

Install the locked project dependencies:

```bash
uv sync --locked
```

Install PyTorch into the same environment:

```bash
uv pip install torch
```

For GPU training, install the PyTorch build that matches your CUDA version. The safest way is to use the official selector at [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) and adapt the generated `pip` command to `uv pip`.

If you want a named Jupyter kernel for editors such as VS Code or JupyterLab, register one:

```bash
uv run python -m ipykernel install --user --name sentimentanalysisml --display-name "Python (SentimentAnalysisML)"
```


## Data and Checkpoints

Dataset files are intentionally ignored by git. Download them from Kaggle and place them under `data/` with the filenames expected by the notebooks and scripts:

- Short dataset for `SATransformer.ipynb` and the baseline script: download `train.csv` from [CS-4248 Sentiment Analysis 2520](https://www.kaggle.com/competitions/cs-4248-sentiment-analysis-2520/data).
- Long dataset for `main.ipynb`: download the review dataset used by [Sentiment Analysis Python YouTube Tutorial](https://www.kaggle.com/code/robikscube/sentiment-analysis-python-youtube-tutorial) and save it as `data/reviews.csv`.

The tracked checkpoints in `checkpoints/` allow you to inspect or run parts of the trained model workflow without retraining everything from scratch. Running the training cells in `main.ipynb` will overwrite these checkpoint files when a better model is found.

The first run may also download the `distilbert-base-uncased` tokenizer through Hugging Face Transformers, unless it is already cached locally.

## Running the Main Notebook

Open `main.ipynb` from the repository root and select the `sentimentanalysisml` kernel if you registered it.

Run the notebook from top to bottom to execute the complete workflow:

1. Load and clean the review dataset.
2. Tokenize and encode the text.
3. Build the BERT-like transformer encoder.
4. Pretrain the encoder with a masked-language-model objective.
5. Add the sentiment classification head.
6. Train the classifier first with the encoder frozen, then fine-tune the full model.
7. Run sentiment inference examples.

The main notebook uses `reviews_subset_size = 200_000` by default. Reduce that value near the top of the notebook if you need a faster run on weaker hardware.

## Running the Baseline

The baseline file, `src/baseline.py`, trains a simpler TF-IDF plus logistic-regression style classifier on the short dataset. It uses `data/train.csv` for training and is meant as a reference point for comparing the transformer experiments against a traditional machine-learning approach:

```bash
uv run python src/baseline.py
```

This is useful as a reference point for understanding why the pretrained transformer pipeline in `main.ipynb` performs better than the first transformer attempt without pretraining.

## Exploring Trained Models

Use `Inspect.ipynb` after checkpoints are available. It compares checkpoint histories, loads saved models, runs quick sentiment probes, and visualizes embedding structure with tools such as PCA.

By default, it looks at both `checkpoints/` and `checkpoints copy/` when those folders are present. If one of those folders is missing, adjust the checkpoint paths in the notebook.

## Notes

- Run notebooks and scripts from the repository root so imports such as `src.preprocess` resolve correctly.
- Training creates or updates files under `checkpoints/`.
- `outputs/exploration_metadata.pkl` may be created by exploration utilities to cache metadata for later analysis.
- If `import torch` fails, PyTorch was not installed in the active `uv` environment.
- If the tokenizer download fails, check your internet connection or pre-populate the Hugging Face cache before running the notebooks.
