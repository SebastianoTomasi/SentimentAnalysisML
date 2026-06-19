import re
import unicodedata

def clean_text(text):
    quote_tokens = {
        "``": '"',
        "''": '"',
        "`": "'",
        "´": "'",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
    }

    dash_tokens = {
        "—": " -- ",
        "–": " -- ",
        "−": "-",
    }

    cleaned = str(text).lower()
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = cleaned.replace("\\/", " ")
    cleaned = cleaned.replace("\\*", "*")
    cleaned = cleaned.replace("\\", " ")

    for token, replacement in quote_tokens.items():
        cleaned = cleaned.replace(token, replacement)

    for token, replacement in dash_tokens.items():
        cleaned = cleaned.replace(token, replacement)

    # Replace accented characters with plain ASCII equivalents:
    # e.g. "café" -> "cafe", "perché" -> "perche"
    cleaned = unicodedata.normalize("NFKD", cleaned)
    cleaned = cleaned.encode("ascii", "ignore").decode("ascii")

    # Remove symbols that are usually not useful for sentiment/semantic analysis.
    # Keeps letters, numbers, spaces, and common punctuation.
    cleaned = re.sub(r"[^a-z0-9\s.,!?;:'\"()\-]", " ", cleaned)

    cleaned = re.sub(r"\b([a-z]+)\s+(n't)\b", r"\1\2", cleaned)
    cleaned = re.sub(r"\b([a-z]+)\s+('(?:s|re|ve|ll|d|m))\b", r"\1\2", cleaned)

    cleaned = cleaned.replace("...", " ... ")
    cleaned = cleaned.replace("--", " -- ")

    return " ".join(cleaned.split())

if __name__ == "__main__":
    # Lowercase
    assert clean_text("HELLO WORLD") == "hello world"

    # Accented letters
    assert clean_text("È un caffè buonissimo, però costoso.") == (
        "e un caffe buonissimo, pero costoso."
    )

    # Italian accented vowels
    assert clean_text("à è é ì ò ù") == "a e e i o u"

    # Curly quotes
    assert clean_text("“Hello” ‘world’") == '"hello" \'world\''

    # Backtick quotes
    assert clean_text("``hello'' `world´") == '"hello" \'world\''

    # Dashes
    assert clean_text("good—bad–maybe−1") == "good -- bad -- maybe-1"

    # Non-breaking spaces
    assert clean_text("hello\u00a0world") == "hello world"

    # Escaped slash
    assert clean_text("hello\\/world") == "hello world"

    # Escaped asterisk
    assert clean_text("hello\\*world") == "hello world"

    # Backslash removal
    assert clean_text("hello\\world") == "hello world"

    # English negative contraction repair
    assert clean_text("do n't like it") == "don't like it"

    # English apostrophe contraction repair
    assert clean_text("you 're right") == "you're right"
    assert clean_text("it 's fine") == "it's fine"
    assert clean_text("they 've arrived") == "they've arrived"
    assert clean_text("we 'll see") == "we'll see"
    assert clean_text("i 'm here") == "i'm here"

    # Ellipsis spacing
    assert clean_text("wait...what?") == "wait ... what?"

    # Strange symbols removed
    assert clean_text("hello @#$%^& world") == "hello world"

    # Emojis removed
    assert clean_text("this is great 😂🔥") == "this is great"

    # Currency and math-like symbols removed
    assert clean_text("costs 10€ ± tax") == "costs 10 tax"

    # Useful punctuation kept
    assert clean_text("good, bad. ok? yes! maybe; fine: \"test\" (x)") == (
        "good, bad. ok? yes! maybe; fine: \"test\" (x)"
    )

    # Multiple spaces normalized
    assert clean_text("hello     world") == "hello world"

    # None input does not crash
    assert clean_text(None) == "none"

    print("All tests passed.")