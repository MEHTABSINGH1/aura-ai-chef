from typing import List
import numpy as np
from unidecode import unidecode

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
ALPHA_INDEX = {c: i for i, c in enumerate(ALPHABET)}


def normalize_name(raw: str) -> str:
    """
    Normalize a name:
    - remove accents
    - lowercase
    - strip spaces
    """
    if raw is None:
        return ""
    text = unidecode(raw)
    text = text.lower().strip()
    return text


def name_to_char_vector(name: str) -> np.ndarray:
    """
    Convert a name into a 26-dimensional character frequency vector.
    Only 'a' to 'z' are considered.
    """
    name = normalize_name(name)
    vec = np.zeros(len(ALPHABET), dtype=float)

    for ch in name:
        if ch in ALPHA_INDEX:
            vec[ALPHA_INDEX[ch]] += 1.0

    total = vec.sum()
    if total > 0:
        vec /= total
    return vec


def simple_phonetic_key(name: str) -> str:
    """
    Very simple custom phonetic key:
    - keep first character
    - then keep only consonants
    - remove consecutive duplicates
    """
    name = normalize_name(name)
    if not name:
        return ""

    key_chars: List[str] = [name[0]]
    vowels = set("aeiou")
    prev = name[0]

    for ch in name[1:]:
        if ch == prev:
            continue  # remove duplicate
        if ch in vowels:
            continue  # skip vowels (after first char)
        if ch in ALPHA_INDEX:
            key_chars.append(ch)
            prev = ch

    return "".join(key_chars)


def jaccard_char_similarity(a: str, b: str) -> float:
    """
    Jaccard similarity between sets of characters.
    Used to compare phonetic keys.
    """
    set_a, set_b = set(a), set(b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union
