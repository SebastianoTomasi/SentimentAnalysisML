import re
from transformers import AutoTokenizer


TOKEN_PATTERN = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+|[^\w\s]")

def simple_tokenize(text):
    """Tokenizes text into words, apostrophe words, numbers, and punctuation/symbols.
    Args:
        text: The text to tokenize.
    Returns:
        A list of tokens.
    """
    return TOKEN_PATTERN.findall(text)


# English sentiment analysis
_hf_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def pretrained_tokenize(text):
    """
    Tokenizes text using a pretrained BERT/DistilBERT subword tokenizer.

    Returns:
        A list of string tokens, like:
        ["this", "movie", "was", "un", "##believable"]
    """
    return _hf_tokenizer.tokenize(text)

if __name__ == "__main__":
    print(pretrained_tokenize("This movie was unbelievable!*^?"))