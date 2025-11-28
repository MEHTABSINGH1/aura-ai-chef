from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
from pathlib import Path
import json
import re
import joblib

# ---------------------------------------------------------
# Paths & data loading
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

RECIPES_PATH = BASE_DIR / "recipes.json"
MODELS_DIR = BASE_DIR / "models"

if RECIPES_PATH.exists():
    with open(RECIPES_PATH, "r", encoding="utf-8") as f:
        RECIPES = json.load(f)
else:
    RECIPES = []

# Load ML models
VECTORIZER = None
CLASSIFIER = None
if MODELS_DIR.exists():
    try:
        VECTORIZER = joblib.load(MODELS_DIR / "vectorizer.joblib")
        CLASSIFIER = joblib.load(MODELS_DIR / "classifier.joblib")
        print("Loaded vectorizer & classifier from", MODELS_DIR)
    except Exception as e:
        print("⚠ Could not load ML models:", e)
else:
    print("⚠ models/ directory not found. Run `python -m backend.train_model`.")

# ---------------------------------------------------------
# Try to load local LLM (optional)
# ---------------------------------------------------------
HAS_LLM = False
TOKENIZER = None
LLM_MODEL = None

try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM  # type: ignore

    print("Transformers found. Loading FLAN-T5-small...")
    TOKENIZER = AutoTokenizer.from_pretrained("google/flan-t5-small")
    LLM_MODEL = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
    HAS_LLM = True
    print("LLM loaded successfully.")
except Exception as e:
    # We don't crash – we just fall back to template answers
    print("⚠ transformers not available or failed to load. Using template-based replies instead.")
    print("Details:", e)
    HAS_LLM = False


# ---------------------------------------------------------
# FastAPI setup
# ---------------------------------------------------------
app = FastAPI(title="AURA Chef API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local demo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngredientsRequest(BaseModel):
    ingredients_text: str


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------
def normalize_ingredients(text: str) -> List[str]:
    text = text.lower()
    parts = re.split(r"[,\n;]| and ", text)
    clean: List[str] = []
    for p in parts:
        t = p.strip()
        if t:
            clean.append(t)
    # unique while preserving order
    seen = set()
    result: List[str] = []
    for t in clean:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result


def find_recipe_by_id(recipe_id: int) -> Dict[str, Any] | None:
    for r in RECIPES:
        if int(r.get("id", -1)) == int(recipe_id):
            return r
    return None


def predict_recipe(query_ings: List[str], raw_text: str) -> Dict[str, Any]:
    """
    Use TF-IDF + Logistic Regression to pick a recipe.
    Falls back to first recipe if model is missing.
    """
    if VECTORIZER is None or CLASSIFIER is None or not RECIPES:
        # fallback: just use first recipe
        recipe = RECIPES[0] if RECIPES else {
            "id": 0,
            "name": "Example Omelette",
            "ingredients": ["egg", "onion", "salt", "pepper"],
            "steps": [
                "Beat eggs with salt and pepper.",
                "Saute onions in a pan.",
                "Add eggs, cook until set and serve.",
            ],
        }
        ing_lower = [i.lower() for i in recipe.get("ingredients", [])]
        matched = [i for i in query_ings if i in ing_lower]
        missing = [i for i in ing_lower if i not in matched]
        return recipe, matched, missing, 0.6

    # Normal ML flow
    query_text = ", ".join(query_ings) if query_ings else raw_text
    vec = VECTORIZER.transform([query_text])
    proba = CLASSIFIER.predict_proba(vec)[0]
    classes = CLASSIFIER.classes_
    idx = int(proba.argmax())
    recipe_id = int(classes[idx])
    confidence = float(proba[idx])

    recipe = find_recipe_by_id(recipe_id)
    if recipe is None:
        recipe = RECIPES[0]
        confidence = 0.5

    ing_lower = [i.lower() for i in recipe.get("ingredients", [])]
    matched = [i for i in query_ings if i in ing_lower]
    missing = [i for i in ing_lower if i not in matched]

    return recipe, matched, missing, confidence


def build_llm_answer(
    query_text: str,
    query_ings: List[str],
    recipe: Dict[str, Any],
    matched: List[str],
    missing: List[str],
    confidence: float,
) -> str:
    """
    If LLM is available, generate an answer. Otherwise build a nice template.
    """
    name = recipe.get("name", "your recipe")
    conf_pct = round(confidence * 100)

    # Template version (works even without transformers)
    base_text = (
        f"Based on your ingredients ({', '.join(query_ings) or query_text}), "
        f"I recommend **{name}**.\n\n"
        f"You already have: {', '.join(matched) or 'some of the key ingredients'}.\n"
        f"For best results, you may also want: {', '.join(missing) or 'nothing extra – you are good to go!'}.\n\n"
        "Follow the steps shown in the recipe card to cook it."
    )

    if not HAS_LLM or TOKENIZER is None or LLM_MODEL is None:
        return base_text

    # If we HAVE LLM, we refine the answer
    prompt = (
        "You are an AI cooking assistant. Explain the suggested recipe in a friendly way.\n"
        f"User ingredients: {query_text}\n"
        f"Clean ingredients: {', '.join(query_ings)}\n"
        f"Recipe name: {name}\n"
        f"Recipe ingredients: {', '.join(recipe.get('ingredients', []))}\n"
        f"Matched ingredients: {', '.join(matched)}\n"
        f"Missing ingredients: {', '.join(missing)}\n"
        f"Confidence: {conf_pct}%\n\n"
        "Explain what the dish is, confirm that it fits the user's ingredients, "
        "and summarise the main steps in 3–5 short bullet points."
    )

    try:
        inputs = TOKENIZER(prompt, return_tensors="pt", max_length=512, truncation=True)
        outputs = LLM_MODEL.generate(
            **inputs,
            max_new_tokens=160,
            num_beams=3,
            early_stopping=True,
        )
        text = TOKENIZER.decode(outputs[0], skip_special_tokens=True)
        return text.strip() or base_text
    except Exception as e:
        print("⚠ LLM generation failed, falling back to template:", e)
        return base_text


# ---------------------------------------------------------
# API endpoints
# ---------------------------------------------------------
@app.get("/")
def root():
    return {
        "status": "ok",
        "recipes_loaded": len(RECIPES),
        "has_ml_model": VECTORIZER is not None and CLASSIFIER is not None,
        "has_llm": HAS_LLM,
    }


@app.post("/chat/recipes")
def chat_recipes(body: IngredientsRequest):
    text = (body.ingredients_text or "").strip()
    if not text:
        return {"success": False, "message": "Please type some ingredients first."}

    query_ings = normalize_ingredients(text)
    recipe, matched, missing, confidence = predict_recipe(query_ings, text)
    answer = build_llm_answer(text, query_ings, recipe, matched, missing, confidence)

    return {
        "success": True,
        "query_ingredients": query_ings,
        "selected_recipe": recipe,
        "matched_ingredients": matched,
        "missing_ingredients": missing,
        "similarity_score": confidence,
        "model_answer": answer,
        "engine": {
            "retriever": "TF-IDF + Logistic Regression" if VECTORIZER and CLASSIFIER else "Keyword fallback",
            "generator": "FLAN-T5-small (transformers)" if HAS_LLM else "Template-based explanation",
            "local": True,
        },
    }
