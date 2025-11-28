"""
Small script to generate sample outputs for README screenshots.
"""

from .matcher import NameMatcher


def run_demo_samples() -> None:
    matcher = NameMatcher()

    queries = ["Geeta", "Geetha", "Mehtab", "Rhul", "Vijeta", "Suneeta"]
    for q in queries:
        best = matcher.best_match(q)
        print(f"Query: {q:10s} → Best Match: {best.name:15s} (score={best.score:.4f})")


if __name__ == "__main__":
    run_demo_samples()
