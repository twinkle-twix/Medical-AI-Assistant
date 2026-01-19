import os
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 1) Load sentence-BERT embedder
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("BERT model loaded.")

# 2) Load Phase 2 models
ann_phase2 = pickle.load(open("model2/ann_phase2.pkl", "rb"))
scaler_phase2 = pickle.load(open("model2/scaler_phase2.pkl", "rb"))
le_phase2 = pickle.load(open("model2/label_encoder_phase2.pkl", "rb"))

# 3) Load symptom metadata
symptom_columns = pickle.load(open("model2/symptom_list.pkl", "rb"))
symptom_embeddings = np.load("model2/symptom_embeddings.npy")
symptom_phrases = pickle.load(open("model2/symptom_phrases.pkl", "rb"))

# 4) Load dataset for follow-up logic
df_raw = pd.read_csv("datasets2/Disease and symptoms dataset.csv")
counts = df_raw['diseases'].value_counts()
valid = counts[counts >= 2].index
df_clean = df_raw[df_raw['diseases'].isin(valid)].reset_index(drop=True)

# -----------------------------------------------------
# Paste your REAL functions below this comment
# -----------------------------------------------------
import numpy as np
import re

# 1. NORMALIZATION RULES
normalization_map = {
    # --- Pain ---
    "sharp chest pain": "chest pain",
    "burning chest pain": "chest pain",
    "rib pain": "chest pain",

    "upper abdominal pain": "abdominal pain",
    "lower abdominal pain": "abdominal pain",
    "sharp abdominal pain": "abdominal pain",
    "burning abdominal pain": "abdominal pain",
    "stomach bloating": "abdominal pain",
    "abdominal distention": "abdominal pain",
    "cramps and spasms": "abdominal pain",
    "stomach cramps": "abdominal pain",

    "back cramps or spasms": "back pain",
    "low back cramps or spasms": "back pain",
    "back weakness": "back pain",
    "back mass or lump": "back pain",
    "back swelling": "back pain",
    "back stiffness or tightness": "back pain",

    "leg cramps or spasms": "leg pain",
    "leg weakness": "leg pain",
    "leg stiffness or tightness": "leg pain",

    "arm cramps or spasms": "arm pain",
    "arm swelling": "arm pain",
    "arm stiffness or tightness": "arm pain",
    "arm weakness": "arm pain",

    "shoulder cramps or spasms": "shoulder pain",
    "shoulder swelling": "shoulder pain",
    "shoulder stiffness or tightness": "shoulder pain",

    "neck cramps or spasms": "neck pain",
    "neck stiffness or tightness": "neck pain",
    "neck swelling": "neck pain",

    # --- Fever / Flu ---
    "flu-like syndrome": "fever",
    "feeling hot and cold": "fever",
    "feeling hot": "fever",
    "chills": "fever",

    # --- Diarrhea ---
    "loose stools": "diarrhea",
    "changes in stool appearance": "diarrhea",

    # --- Vomiting variations (correct handling) ---
    "vomiting blood": "hemoptysis",
    "blood in vomit": "hemoptysis",
    "hematemesis": "hemoptysis",

    # --- Throat / Breathing ---
    "breathing fast": "shortness of breath",
    "difficulty breathing": "shortness of breath",
    "hurts to breath": "shortness of breath",

    "throat feels tight": "throat swelling",
    "throat irritation": "sore throat",

    # --- Skin ---
    "skin on leg or foot looks infected": "skin infection",
    "skin on head or neck looks infected": "skin infection",
    "skin dryness, peeling, scaliness, or roughness": "dry skin",
    "itchiness of skin": "itchy skin",

    # --- Urinary ---
    "urinary retention": "urination problems",
    "painful urination": "urination problems",
    "involuntary urination": "urination problems",
    "frequent urination": "urination problems",

    # --- Eye ---
    "eye burns or stings": "eye pain",
    "foreign body sensation in eye": "eye pain",
    "symptoms of eye": "eye pain",
    "diminished vision": "vision problem",
    "double vision": "vision problem",
    "cross-eyed": "vision problem",

    # Female reproductive
    "vaginal discharge": "vaginal discharge",
    "vaginal itching": "vaginal itching",
    "vaginal pain": "vaginal pain",
    "intermenstrual bleeding": "irregular menstruation",
    "heavy menstrual flow": "heavy bleeding",
    "scanty menstrual flow": "light bleeding",
    "long menstrual periods": "prolonged bleeding",
    "hot flashes": "hot flashes",
    "early or late onset of menopause": "menopause",

    # Male reproductive
    "scrotal swelling": "swelling of scrotum",
    "testicular pain": "pain in testicles",
    "testicle pain": "pain in testicles",
    "swollen testicles": "swelling of scrotum",
    "scrotum swelling": "swelling of scrotum",
    "scrotum pain": "pain in testicles",

    "penis pain": "penile pain",
    "penile discharge": "penile discharge",
    "bumps on penis": "penile lesion",
    "scrotum swelling": "scrotal swelling",
    "testicle pain": "testicular pain",
    "pain in the testicle": "testicular pain",


    # Pregnancy
    "spotting or bleeding during pregnancy": "pregnancy pain",
    "pain during pregnancy": "pregnancy pain",
    "problems during pregnancy": "pregnancy pain",

    # Mood
    "emotional symptoms": "anxiety",
    "excessive anger": "anger",
    "low self-esteem": "sadness",

    # General
    "feeling ill": "malaise",
    "fatigue": "tiredness",
    "weakness": "tiredness",
}

# 2. Danger symptoms
danger_symptoms = [
    "vomiting blood",
    "hematemesis",
    "blood in stool",
    "rectal bleeding",
    "blood in urine",
    "melena",
    "severe chest pain",
    "chest tightness",
    "shortness of breath",
    "difficulty breathing",
    "breathing fast",
    "coughing up sputum",
    "hemoptysis",
    "seizures",
    "fainting",
    "unconsciousness",
    "severe headache",
    "head injury",
    "neck stiffness",
    "swollen tongue",
    "throat swelling",
    "difficulty in swallowing",
    "eye bleeding",
    "bleeding from ear",
    "bleeding gums",
    "severe abdominal pain",
    "apnea",
    "low urine output",
    "vision loss",
]
# --- Load components ---
embedder    # (already loaded)
symptom_columns     # list of 377 symptoms
symptom_embeddings  # shape (377, 384)


# ---- STEP 1 : Break user sentence into meaningful chunks ----

def split_into_chunks(text):
    text = text.lower()

    # split by commas or "and"
    parts = re.split(r",| and | & ", text)

    clean_parts = []
    for p in parts:
        p = p.strip()
        if len(p) > 2:
            clean_parts.append(p)

    return clean_parts


# ---- STEP 2 : Match each chunk to symptom list ----

def extract_symptoms_semantic(text, sim_threshold=0.45):
    chunks = split_into_chunks(text)

    final_symptoms = []

    for chunk in chunks:
        chunk_emb = embedder.encode([chunk])[0]

        sims = np.dot(symptom_embeddings, chunk_emb) / (
            np.linalg.norm(symptom_embeddings, axis=1) * np.linalg.norm(chunk_emb)
        )

        best_idx = np.argmax(sims)
        best_score = sims[best_idx]

        if best_score >= sim_threshold:
            matched_symptom = symptom_columns[best_idx]

            # Normalize using your map
            matched_symptom = normalization_map.get(matched_symptom, matched_symptom)

            if matched_symptom not in final_symptoms:
                final_symptoms.append(matched_symptom)

    return final_symptoms



def build_symptom_vector(symptom_list, debug=False):
    """
    Convert extracted symptoms into a 377-length binary vector
    matching the ANN's input structure.
    
    If debug=True → prints which symptoms got marked as 1
    """
    vector = np.zeros(len(symptom_columns))
    
    # Make lookup for faster matching
    col_set = {col.lower(): i for i, col in enumerate(symptom_columns)}

    for sym in symptom_list:
        sym = sym.lower()

        # direct match
        if sym in col_set:
            idx = col_set[sym]
            vector[idx] = 1

        # fuzzy match (substring containment)
        else:
            for col, idx in col_set.items():
                if sym in col:
                    vector[idx] = 1
    
    vector = vector.reshape(1, -1)

    # ----------------------------------------------------
    # 🔍 DEBUG PRINTING BLOCK (ADDED AS YOU REQUESTED)
    # ----------------------------------------------------
    if debug:
        print("\n📝 Extracted symptoms:", symptom_list)
        print("➡ Vector shape:", vector.shape)
        print("➡ Number of symptoms marked as 1:", int(vector.sum()))

        print("\n🔍 Symptoms marked as 1 inside vector:")
        for i, val in enumerate(vector[0]):
            if val == 1:
                print(f"  {i} → {symptom_columns[i]}")
    # ----------------------------------------------------

    return vector



def predict_top_diseases(symptoms, top_k=10):
    """
    Given a list of extracted symptoms:
    1. Build ANN input vector
    2. Standardize with scaler
    3. Predict probabilities with ANN
    4. Return top_k diseases with probabilities
    """

    # Convert symptoms → vector
    vector = build_symptom_vector(symptoms)

    # Scale
    vec_scaled = scaler_phase2.transform(vector)

    # ANN probability prediction
    proba = ann_phase2.predict_proba(vec_scaled)[0]

    # top-k indices sorted by probability
    top_idx = np.argsort(proba)[::-1][:top_k]

    # Map indices → disease names
    top_diseases = [(le_phase2.inverse_transform([i])[0], float(proba[i])) for i in top_idx]


    return top_diseases

# Paste this in place of your old refine_prediction (minimal name changes)
import random

def follow_up_candidates(disease_name):
# Find ALL rows belonging to this disease
    rows = df_clean[df_clean['diseases'] == disease_name].iloc[:, 1:]
# Count which symptoms are most common for that disease
    freq = rows.sum().sort_values(ascending=False)
# pick symptoms that actually appear for this disease
    top_symptoms = freq[freq > 0].index.tolist() 
    return top_symptoms[:8] # ask only top 8 important symptoms

def _natural_question(symptom, age=None, gender=None):
    """Make the follow-up more conversational and use age/gender optionally."""
    # simple improvements — keep same variable names you used
    templates = [
        "Just to be sure — do you also have **{sym}**?",
        "Do you happen to also experience **{sym}**?",
        "Does **{sym}** occur for you as well?",
        "Are you noticing **{sym}** in addition to what you've told me?"
    ]
    q = random.choice(templates).format(sym=sym)
    # small extra context if age/gender provided
    if age is not None:
        q += f" (age: {age})"
    if gender is not None:
        q += f" (gender: {gender})"
    return q

def refine_prediction(symptom_list, max_rounds=10, confidence_stop=0.80, age=None, gender=None):
    """
    symptom_list: list of normalized symptoms from extract_symptoms_semantic(...)
    returns: (predicted_disease, confidence, final_symptom_list)
    """
    global asked_symptoms
    asked_symptoms = set()   # reset per conversation

    current_symptoms = set(symptom_list)

    # ask age/gender at start if not provided (you said you want this asked at beginning)
    if age is None:
        try:
            age_in = input("What's the patient's age? (or press Enter to skip): ").strip()
            age = int(age_in) if age_in else None
        except Exception:
            age = None
    if gender is None:
        gender_in = input("What's the patient's gender? (M/F/Other) (or press Enter to skip): ").strip()
        gender = gender_in if gender_in else None

    for round_no in range(1, max_rounds+1):
        top10 = predict_top_diseases(list(current_symptoms))   # must return [(disease,prob),...]
        disease, conf = top10[0]

        print(f"\nRound {round_no} — Current top prediction: {disease}  (confidence={conf:.3f})")

        # stop if confident enough
        if conf >= confidence_stop:
            print("\n✔ Confidence high enough — final prediction reached.")
            return disease, float(conf), list(current_symptoms)

        # pick candidates for this disease
        candidates = follow_up_candidates(disease)
        # filter out already asked + already present symptoms
        candidates = [s for s in candidates if s not in asked_symptoms and s not in current_symptoms]

        if not candidates:
            # fallback: if top candidates empty, try taking next diseases' candidates
            for d, _ in top10[1:4]:   # peek next few diseases
                more = [s for s in follow_up_candidates(d) if s not in asked_symptoms and s not in current_symptoms]
                if more:
                    candidates = more
                    break

        if not candidates:
            print("\n⚠ No more meaningful follow-up symptom questions available. Stopping refinement.")
            return disease, float(conf), list(current_symptoms)

        # choose best candidate (first one). You can change to heuristics later.
        follow_sym = candidates[0]
        asked_symptoms.add(follow_sym)

        # natural question phrasing
        question = _natural_question(follow_sym, age=age, gender=gender)
        # print friendly question
        print("\nFollow-up question:", question)
        ans = input(f"{follow_sym}? (yes/no/skip): ").strip().lower()

        if ans.startswith("y"):
            print("✓ Noted — adding symptom.")
            current_symptoms.add(follow_sym)
        elif ans.startswith("s"):   # allow user to skip this question
            print("↷ Skipped.")
        else:
            print("✗ Noted — not adding.")

        print("→ Re-evaluating...")

    print("\n⚠ Max refinement rounds reached — returning current best.")
    top10 = predict_top_diseases(list(current_symptoms))
    return top10[0][0], float(top10[0][1]), list(current_symptoms)

# ---------------------------------------------------------
# FORMAT FINAL TOP-10 PREDICTION FOR UI
# ---------------------------------------------------------
def _format_prediction(symptoms, top10):
    lines = []
    for i, (d, p) in enumerate(top10, 1):
        lines.append(f"{i}. {d} — {p:.2f}")

    formatted = (
        f"I detected these symptoms: {', '.join(symptoms)}.\n\n"
        f"Possible medical conditions:\n" +
        "\n".join(lines)
    )
    return formatted


# ---------------------------------------------------------
# GET NEXT FOLLOW-UP SYMPTOM
# ---------------------------------------------------------
def get_next_followup_symptom(disease, current_symptoms, asked=None):
    if asked is None:
        asked = set()

    # find all rows for this disease
    rows = df_clean[df_clean["diseases"] == disease].iloc[:, 1:]

    # frequency of symptoms for this disease
    freq = rows.sum().sort_values(ascending=False)

    # list of symptoms that occur for this disease
    candidates = [s for s in freq.index if freq[s] > 0]

    # remove already known / asked symptoms
    final = [s for s in candidates if s not in current_symptoms and s not in asked]

    # fallback: if empty, return best remaining symptom globally
    if not final:
        for d2 in df_clean["diseases"].unique():
            if d2 == disease:
                continue
            rows2 = df_clean[df_clean["diseases"] == d2].iloc[:, 1:]
            freq2 = rows2.sum().sort_values(ascending=False)
            for s in freq2.index:
                if s not in current_symptoms and s not in asked and freq2[s] > 0:
                    return s

    return final[0] if final else "fatigue"    # safe fallback

#----------------------------------------------------------
#HELPER FUNCTIONS
#---------------------------------------------------------------
def _format_prediction(symptoms, top10):
    formatted = "\n".join(
        [f"{i+1}. {d} — {p:.2f}" for i,(d,p) in enumerate(top10)]
    )
    return (
        f"I detected these symptoms: {', '.join(symptoms)}.\n\n"
        f"Possible medical conditions:\n{formatted}"
    )


def get_next_followup_symptom(disease, symptoms, asked=None):
    if asked is None:
        asked = set()

    # get candidates for disease
    rows = df_clean[df_clean["diseases"] == disease].iloc[:, 1:]
    freq = rows.sum().sort_values(ascending=False)
    candidates = [s for s in freq.index if freq[s] > 0]

    # filter out symptoms already known or already asked
    for s in candidates:
        if s not in symptoms and s not in asked:
            return s

    return None