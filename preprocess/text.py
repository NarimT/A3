import re
import unicodedata

def normalize_kyrgyz(text):
    text = unicodedata.normalize("NFC", text.strip())
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^а-яёңөүА-ЯЁҢӨҮ\s.!?,]", "", text)
    return text

def normalize_english(text):
    text = text.lower().strip()
    text = re.sub(r"([.!?,])", r" \1", text)
    text = re.sub(r"[^a-z0-9.!?,\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

def tokenize_kyrgyz(text):
    return normalize_kyrgyz(text).split()

def tokenize_english(text):
    return normalize_english(text).split()
