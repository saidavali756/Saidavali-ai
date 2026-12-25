
import os
import base64
import logging
import requests

from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL = "gemini-3.5-flash-lite"
API_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/"
    f"models/{MODEL}:generateContent"
)

logging.basicConfig(level=logging.INFO)


def ask_gemini(parts):
    if not API_KEY:
        raise ValueError("Gemini API key is missing.")

    response = requests.post(
        API_URL,
        params={"key": API_KEY},
        json={
            "contents": [
                {
                    "parts": parts
                }
            ]
        },
        timeout=60
    )

    if response.status_code != 200:
        logging.error("Gemini API error: %s", response.text)
        raise RuntimeError("AI service error.")

    data = response.json()

    return data["candidates"][0]["content"]["parts"][0]["text"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json(silent=True) or {}
        question = data.get("question", "").strip()

        if not question:
            return jsonify({"answer": "దయచేసి మీ ప్రశ్నను టైప్ చేయండి."}), 400

        prompt = (
            "You are సైదావలి AI, a helpful Telugu farming assistant. "
            "Answer farmers in simple Telugu. Give practical and safe "
            "agriculture guidance. Do not invent facts. "
            "For pesticide use, advise following the product label "
            "and consulting a local agriculture expert.\n\n"
            f"Farmer question: {question}"
        )

        answer = ask_gemini([{"text": prompt}])
        return jsonify({"answer": answer})

    except Exception:
        logging.exception("Text question failed")
        return jsonify({
            "answer": "క్షమించండి, ప్రస్తుతం AI సమాధానం ఇవ్వలేకపోతోంది. మళ్లీ ప్రయత్నించండి."
        }), 500


@app.route("/analyze-image", methods=["POST"])
def analyze_image():
    try:
        if "photo" not in request.files:
            return jsonify({"answer": "దయచేసి ఒక పంట ఫోటో ఎంచుకోండి."}), 400

        photo = request.files["photo"]

        if not photo.filename:
            return jsonify({"answer": "ఫోటో ఎంచుకోండి."}), 400

        mime_type = photo.mimetype or ""

        if mime_type not in ["image/jpeg", "image/png", "image/webp"]:
            return jsonify({
                "answer": "JPG, PNG లేదా WEBP ఫోటో మాత్రమే పంపండి."
            }), 400

        image_bytes = photo.read()

        if not image_bytes:
            return jsonify({"answer": "ఫోటో ఖాళీగా ఉంది."}), 400

        if len(image_bytes) > 5 * 1024 * 1024:
            return jsonify({"answer": "ఫోటో పరిమాణం 5 MB లోపు ఉండాలి."}), 400

        encoded_image = base64.b64encode(image_bytes).decode("utf-8")

        prompt = """
మీరు సైదావలి AI అనే తెలుగు వ్యవసాయ సహాయకుడు.

ఈ పంట ఫోటోను జాగ్రత్తగా పరిశీలించి తెలుగులో సమాధానం ఇవ్వండి.

1. ఫోటోలో కనిపిస్తున్న పంట లేదా మొక్క ఏమిటి?
2. ఏవైనా వ్యాధి లేదా పురుగు లక్షణాలు కనిపిస్తున్నాయా?
3. కనిపిస్తున్న లక్షణాలను వివరించండి.
4. రైతు తీసుకోవాల్సిన ప్రాథమిక జాగ్రత్తలు చెప్పండి.
5. అవసరమైతే స్థానిక వ్యవసాయ అధికారిని సంప్రదించమని సూచించండి.

ఫోటో ఆధారంగా మాత్రమే ఖచ్చితమైన వ్యాధి నిర్ధారణ చేయవద్దు.
లక్షణాలు స్పష్టంగా లేకపోతే అది తెలియదని చెప్పండి.
మందుల మోతాదులను ఊహించి చెప్పవద్దు.
"""

        answer = ask_gemini([
            {"text": prompt},
            {
                "inlineData": {
                    "mimeType": mime_type,
                    "data": encoded_image
                }
            }
        ])

        return jsonify({"answer": answer})

    except Exception:
        logging.exception("Image analysis failed")
        return jsonify({
            "answer": "ఫోటోను విశ్లేషించడంలో సమస్య వచ్చింది. మళ్లీ ప్రయత్నించండి."
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "answer": "ఫోటో పరిమాణం 5 MB కంటే తక్కువగా ఉండాలి."
    }), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)

