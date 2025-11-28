import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "recipes.json"
MODELS_DIR = ROOT / "models"
VECT_PATH = MODELS_DIR / "vectorizer.joblib"
CLF_PATH = MODELS_DIR / "classifier.joblib"


def load_recipes():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_corpus(recipes):
    """Create a text corpus from recipe ingredients + name."""
    texts = []
    labels = []
    for r in recipes:
        text = " ".join(r["ingredients"]) + " " + r["name"]
        texts.append(text.lower())
        labels.append(r["id"])
    return texts, labels


def train():
    MODELS_DIR.mkdir(exist_ok=True)

    recipes = load_recipes()
    texts, labels = build_corpus(recipes)

    print(f"Loaded {len(recipes)} recipes")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        stop_words=None
    )
    X = vectorizer.fit_transform(texts)

    clf = LogisticRegression(
        multi_class="multinomial",
        max_iter=1000
    )
    clf.fit(X, labels)

    joblib.dump(vectorizer, VECT_PATH)
    joblib.dump(clf, CLF_PATH)

    print(f"Saved vectorizer to {VECT_PATH}")
    print(f"Saved classifier to {CLF_PATH}")


if __name__ == "__main__":
    train()
