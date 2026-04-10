from flask import Flask, request, render_template
import pickle
import re

app = Flask(__name__)

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = text.replace("won", "win")
    text = text.replace("winner", "win")
    return text


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None
    label = None
    message = ""   # ✅ ADD THIS LINE

    if request.method == "POST":
        message = request.form.get("message", "")

        if message.strip() != "":
            message = clean_text(message)

            data = vectorizer.transform([message])
            result = model.predict(data)[0]

            prob = model.predict_proba(data)[0][result]
            confidence = round(prob * 100, 2)

            if result == 1 and confidence > 65:
                prediction = "🚨 Spam Message"
                label = "spam"

            elif result == 1:
                prediction = "⚠️ Suspicious Message"
                label = "warning"

            else:
                prediction = "✅ Not Spam"
                label = "ham"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        label=label,
        message=message   # ✅ now safe
    )

    
if __name__ == "__main__":
    import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
