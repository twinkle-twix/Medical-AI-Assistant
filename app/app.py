from flask import Flask, render_template, request, jsonify
from medicalchatbox import (
    extract_symptoms_semantic,
    predict_top_diseases,
    get_next_followup_symptom,
)
import pickle
import numpy as np

app = Flask(__name__)

# -----------------------------
# LOAD METADATA
# -----------------------------
symptom_columns = pickle.load(open("model2/symptom_list.pkl", "rb"))
symptom_embeddings = np.load("model2/symptom_embeddings.npy")
symptom_phrases = pickle.load(open("model2/symptom_phrases.pkl", "rb"))

# -----------------------------
# GLOBAL CONVERSATION STATE
# -----------------------------
conversation_state = {
    "stage": "greeting",
    "age": None,
    "gender": None,
    "symptoms": set(),
    "asked": set(),
    "pending_question": None,
    "current_disease": None,
    "confidence": 0.0
}

def reset_conversation():
    conversation_state["stage"] = "greeting"
    conversation_state["age"] = None
    conversation_state["gender"] = None
    conversation_state["symptoms"] = set()
    conversation_state["asked"] = set()
    conversation_state["pending_question"] = None
    conversation_state["current_disease"] = None
    conversation_state["confidence"] = 0.0


# -----------------------------
# ROUTES
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")


# -----------------------------
# MAIN CHAT ENDPOINT
# -----------------------------
@app.route("/chat", methods=["POST"])
def chat():

    user_msg = request.json.get("message", "").strip().lower()

    # ====== RESET TRIGGER (USER STARTS NEW CHAT) ======
    if user_msg in ["hi", "hello", "hey", "start", "restart", "new", "new chat"]:
        reset_conversation()
        conversation_state["stage"] = "ask_age"
        return jsonify({
            "reply": "Hello! I'm MEDAI, your AI medical assistant.\nMay I know your age?"
        })

    # ====== 1. GREETING ======
    if conversation_state["stage"] == "greeting":
        conversation_state["stage"] = "ask_age"
        return jsonify({"reply":
            "Hello! I'm MEDAI, your AI medical assistant.\nMay I know your age?"
        })

    # ====== 2. ASK AGE ======
    if conversation_state["stage"] == "ask_age":
        if not user_msg.isdigit():
            return jsonify({"reply": "Please enter a valid age (number only)."})
        conversation_state["age"] = int(user_msg)
        conversation_state["stage"] = "ask_gender"
        return jsonify({"reply": "Thank you! What is your gender? (Male/Female/Other)"})

    # ====== 3. ASK GENDER ======
    if conversation_state["stage"] == "ask_gender":
        conversation_state["gender"] = user_msg
        conversation_state["stage"] = "ask_symptoms"
        return jsonify({"reply": "Great. Now please describe your symptoms clearly."})

    # ====== 4. SYMPTOM EXTRACTION ======
    if conversation_state["stage"] == "ask_symptoms":

        extracted = extract_symptoms_semantic(user_msg)

        if len(extracted) == 0:
            return jsonify({"reply": "I couldn't detect symptoms. Please describe more details."})

        conversation_state["symptoms"] = set(extracted)
        conversation_state["asked"] = set()
        conversation_state["stage"] = "diagnose"

        return jsonify({"reply": f"Got it. Analyzing your symptoms: {', '.join(extracted)}..."})

    # ====== 5. DIAGNOSIS ======
    if conversation_state["stage"] == "diagnose":

        symptoms = list(conversation_state["symptoms"])
        top10 = predict_top_diseases(symptoms)
        disease, prob = top10[0]

        conversation_state["current_disease"] = disease
        conversation_state["confidence"] = prob

        # ------------- HIGH CONFIDENCE -------------
        if prob >= 0.80:

            d1, p1 = top10[0]
            d2, p2 = top10[1]
            d3, p3 = top10[2]

            reply = (
                f"Based on what you've shared, the most likely condition is **{d1}** "
                f"(probability: {p1:.2f}).\n\n"
                f"Other possible conditions:\n"
                f"• {d2}\n"
                f"• {d3}\n\n"
                f"If symptoms worsen, please seek medical care."
            )

            reset_conversation()
            return jsonify({"reply": reply})

        # ------------- FOLLOW-UP NEEDED -------------
        next_sym = get_next_followup_symptom(
            disease,
            symptoms,
            conversation_state["asked"]
        )

        conversation_state["pending_question"] = next_sym
        conversation_state["stage"] = "followup"

        return jsonify({
            "reply": f"To narrow this down: do you also have **{next_sym}**?",
            "followup": True
        })

    return jsonify({"reply": "Something went wrong. Please try again."})


# -----------------------------
# FOLLOW-UP ENDPOINT
# -----------------------------
@app.route("/followup", methods=["POST"])
def followup():

    user_answer = request.json.get("answer", "").strip().lower()

    symptoms = conversation_state["symptoms"]
    asked = conversation_state["asked"]

    follow = conversation_state.get("pending_question")

    if follow is None:
        reset_conversation()
        return jsonify({"reply": "Session expired. Say 'hi' to start a new chat."})

    asked.add(follow)

    if user_answer.startswith("y"):
        symptoms.add(follow)

    top10 = predict_top_diseases(list(symptoms))
    top1, prob = top10[0]

    conversation_state["current_disease"] = top1
    conversation_state["confidence"] = prob

    # ---------- FINAL RESULT ----------
    if prob >= 0.80:

        d1, p1 = top10[0]
        d2, p2 = top10[1]
        d3, p3 = top10[2]

        reply = (
            f"Based on your symptoms, the most likely diagnosis is **{d1}** "
            f"with a probability of **{p1:.2f}**.\n\n"
            f"Other possibilities include:\n"
            f"- {d2}\n"
            f"- {d3}\n\n"
            f"If symptoms worsen, please consult a doctor."
        )

        reset_conversation()
        return jsonify({"reply": reply, "done": True})

    # ---------- MORE FOLLOWUP ----------
    next_sym = get_next_followup_symptom(top1, symptoms, asked)
    conversation_state["pending_question"] = next_sym

    return jsonify({
        "reply": f"Thanks. Do you also have **{next_sym}**?",
        "followup": True
    })


# -----------------------------
# RUN SERVER
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)