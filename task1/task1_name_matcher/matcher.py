from dataclasses import dataclass
from typing import List

import numpy as np
from rapidfuzz.distance import JaroWinkler

from .names_data import NAMES
from .features import (
    name_to_char_vector,
    simple_phonetic_key,
    jaccard_char_similarity,
    normalize_name,
)


@dataclass
class MatchResult:
    name: str
    score: float
    cosine_score: float
    jaro_winkler_score: float
    phonetic_score: float


class NameMatcher:
    """
    Hybrid name matcher using:
    - Cosine similarity on character frequency vectors
    - Jaro-Winkler similarity on normalized strings
    - Jaccard similarity on simple phonetic keys
    """

    def __init__(self, names: List[str] = None) -> None:
        self.names: List[str] = names or NAMES

        self._char_vectors = []
        self._phonetic_keys = []
        self._norm_names = []

        for name in self.names:
            self._norm_names.append(normalize_name(name))
            self._char_vectors.append(name_to_char_vector(name))
            self._phonetic_keys.append(simple_phonetic_key(name))

        self._char_vectors = np.vstack(self._char_vectors)

    @staticmethod
    def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
        if denom == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / denom)

    def _compute_scores_for(self, query: str) -> List[MatchResult]:
        q_norm = normalize_name(query)
        q_vec = name_to_char_vector(query)
        q_phon = simple_phonetic_key(query)

        results: List[MatchResult] = []

        for i, candidate in enumerate(self.names):
            c_vec = self._char_vectors[i]
            c_phon = self._phonetic_keys[i]
            c_norm = self._norm_names[i]

            cosine = self._cosine_similarity(q_vec, c_vec)
            jaro = JaroWinkler.normalized_similarity(q_norm, c_norm)
            phon_sim = jaccard_char_similarity(q_phon, c_phon)

            # Weighted combination
            final = 0.5 * cosine + 0.3 * jaro + 0.2 * phon_sim

            results.append(
                MatchResult(
                    name=candidate,
                    score=final,
                    cosine_score=cosine,
                    jaro_winkler_score=jaro,
                    phonetic_score=phon_sim,
                )
            )

        # Sort descending by final score
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def best_match(self, query: str) -> MatchResult:
        return self._compute_scores_for(query)[0]

    def top_k_matches(self, query: str, k: int = 5) -> List[MatchResult]:
        return self._compute_scores_for(query)[:k]
