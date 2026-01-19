# MEDAI – AI Powered Medical Assistant Chatbot

MEDAI is an AI-powered medical assistant chatbot that predicts possible diseases based on user symptoms using Natural Language Processing (NLP) and Machine Learning (ML).
It interacts with users in a conversational way, asks intelligent follow-up questions, and provides preliminary medical guidance with confidence scores.

> ⚠️ **Disclaimer:** MEDAI is not a replacement for a doctor. It provides preliminary medical suggestions only.

---

## 🔹 Features

* 💬 Conversational medical chatbot
* 🧠 Semantic symptom extraction using BERT
* 📊 Disease prediction using Artificial Neural Network (ANN)
* 🔁 Intelligent follow-up questioning system
* 📅 Medication reminders
* 💊 Medicine information scanner
* 🌐 Clean and simple web UI

---

## 🔹 How It Works

1. User enters age, gender and symptoms in natural language
2. NLP model extracts semantic symptoms using Sentence-BERT
3. Symptoms are converted into a numerical vector
4. ANN predicts the most probable diseases
5. Chatbot asks follow-up questions to improve accuracy
6. Final diagnosis with confidence score is shown

---

## 🔹 Tech Stack

| Layer         | Technology                      |
| ------------- | ------------------------------- |
| Frontend      | HTML, CSS, JavaScript           |
| Backend       | Python, Flask                   |
| NLP           | Sentence-BERT                   |
| ML Model      | Artificial Neural Network (ANN) |
| Database      | CSV Medical Dataset             |
| Visualization | Matplotlib                      |

---

## 🔹 Project Architecture

```
User → Web UI → Flask Backend → NLP Engine → ANN Model → Prediction Engine → Chatbot Response
```

---

## 🔹 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/MEDAI.git
cd MEDAI
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install Requirements

```bash
pip install -r requirements.txt
```

### 4. Run the App

```bash
python app.py
```

Open browser →

```
http://127.0.0.1:5001
```

---

## 🔹 Example Interaction

```
User: I have fever and headache  
Bot: Do you also have nausea?  
User: Yes  
Bot: Are you experiencing chest pain?  
Bot: Possible disease: Dengue (Confidence: 82%)
```

---

## 🔹 Model Performance

| Model         | Accuracy |
| ------------- | -------- |
| ANN           | **85%**  |
| Random Forest | 74%      |
| Decision Tree | 49%      |

---

## 🔹 Why MEDAI?

* Solves real healthcare access problem
* Uses modern AI & NLP
* Works with free-text symptoms
* Educational and practical
* Scalable and extensible

---

## 🔹 Future Improvements

* BioBERT / ClinicalBERT integration
* Explainable AI (SHAP/LIME)
* EHR integration
* Multilingual support
* Mobile app

---

## 🔹 License

MIT License

---

## 🔹 Support

For issues or improvements, open an issue or pull request.

---

⭐ If you like this project, give it a star!
