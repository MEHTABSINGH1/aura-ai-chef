🍽️ Project Overview

AURA AI – Chef Assistant is an intelligent recipe chatbot that runs 100% locally without using any paid APIs.
Just tell what ingredients are available in your kitchen, and it will:

✔ Suggest the best matching recipe
✔ Identify missing ingredients
✔ Provide clear step-by-step cooking instructions
✔ Explain its reasoning using a lightweight local LLM

🚀 Features
Feature	Status	Technology
Offline ML recipe prediction	✅	TF-IDF + Logistic Regression
Local LLM responses	✅	FLAN-T5-small (transformers)
Fully local FastAPI backend	✅	Python + Uvicorn
Modern, animated web UI	✅	HTML + CSS + JS
Multi-page website	✅	Home, Demo, How it Works, Tech Stack
Confidence score + ingredient breakdown	✅	Custom logic
📁 Folder Structure
aura_ai_recipe_app/
│
├── backend/
│   ├── app.py                 # FastAPI entry (imports from main.py)
│   ├── main.py                # ML + LLM logic + endpoints
│   ├── recipes.json           # Custom dataset
│   ├── train_model.py         # Training script
│   └── models/
│       ├── vectorizer.joblib
│       └── classifier.joblib
│
├── frontend/
│   ├── index.html
│   ├── demo.html
│   ├── how-it-works.html
│   ├── stack.html
│   └── styles.css
│
└── requirements_task2.txt

⚙️ Installation & Setup

These steps work on Windows / macOS / Linux

1️⃣ Install Python 3.11+

Check installation:

python --version


Or:

python3 --version

2️⃣ Open a Terminal inside the project folder

Example Windows PowerShell:

cd "C:\Users\Asus\OneDrive\Desktop\Task\aura_ai_recipe_app"

3️⃣ Install Dependencies
pip install -r requirements_task2.txt


Includes:
fastapi, uvicorn, numpy, pandas, sklearn, transformers, joblib, python-multipart etc.

4️⃣ Train the ML Model
python -m backend.train_model


Output will show:

✔ Loaded recipes
✔ Saved vectorizer
✔ Saved classifier

5️⃣ Start FastAPI Backend API
python -m uvicorn backend.app:app --reload --port 8000


Do not close this terminal — must run in background.

Check API:

→ http://127.0.0.1:8000/docs

You must see the interactive Swagger UI.

6️⃣ Run the Frontend

You can open files directly using:

frontend/demo.html
frontend/index.html
frontend/how-it-works.html
frontend/stack.html


OR for full correctness, use Live Server in VS Code
Right-click → Open with Live Server

Example URLs:

http://127.0.0.1:5500/frontend/index.html
http://127.0.0.1:5500/frontend/demo.html

🧪 Example Usage

User query:

egg, onion


System outputs:

✔ Suggested Recipe: Egg Bhurji (Indian Scrambled Eggs)
✔ Confidence: ~23%
✔ Missing ingredients: tomato, ginger garlic paste, salt
✔ Full cooking steps nicely formatted
✔ Local LLM explanation paragraph
✔ Chat message from "Chef"

🔐 Offline Capability

This project:

✔ Works completely offline
✔ No API keys
✔ No internet required
✔ All data processed locally

🧩 How It Works — Architecture

1️⃣ Ingredients → cleaned and vectorized
2️⃣ Logistic Regression predicts recipe ID
3️⃣ Recipe data loaded from JSON
4️⃣ Local FLAN-T5-small generates natural language instructions
5️⃣ UI displays confidence, missing, matched ingredients

🧑‍💻 Tech Stack
Layer	Technology
ML Retriever	TF-IDF, Logistic Regression
LLM	FLAN-T5-small
API	FastAPI, Uvicorn
Frontend	HTML, CSS, JS
Dataset	Local JSON
 
 
👨‍🎓 Developer

Mehtab Singh
AI & Machine Learning Engineer