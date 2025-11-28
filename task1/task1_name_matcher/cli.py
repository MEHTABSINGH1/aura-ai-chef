"""
CLI to test the name matcher.

Run from project root:

    python -m task1_name_matcher.cli
"""

from .matcher import NameMatcher


def main() -> None:
    matcher = NameMatcher()

    print("=" * 60)
    print(" AURA AI Suite - Task 1: Name Matching Demo")
    print(" Type a name and press ENTER. Type 'quit' to exit.")
    print("=" * 60)

    while True:
        raw = input("\nEnter a name: ").strip()
        if not raw:
            continue

        if raw.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        best = matcher.best_match(raw)
        top5 = matcher.top_k_matches(raw, k=5)

        print("\nBest Match:")
        print(f"  → {best.name} (score: {best.score:.4f})")

        print("\nTop 5 Matches:")
        for idx, mr in enumerate(top5, start=1):
            print(
                f"  {idx}. {mr.name:<20} "
                f"total={mr.score:.4f}  "
                f"cos={mr.cosine_score:.3f}  "
                f"jw={mr.jaro_winkler_score:.3f}  "
                f"phon={mr.phonetic_score:.3f}"
            )


if __name__ == "__main__":
    main()
