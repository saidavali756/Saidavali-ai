
import os
import base64
import logging
from io import BytesIO

import requests
from flask import Flask, request, jsonify, render_template, send_file
from gtts import gTTS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

logging.basicConfig(level=logging.INFO)

API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{MODEL}:generateContent"
)

LANGUAGES = {
    "te": {"name": "Telugu", "tts": "te"},
    "en": {"name": "English", "tts": "en"},
    "hi": {"name": "Hindi", "tts": "hi"},
    "ta": {"name": "Tamil", "tts": "ta"},
    "kn": {"name": "Kannada", "tts": "kn"}
}


def get_language(code):
    return LANGUAGES.get(code, LANGUAGES["te"])


def call_gemini(prompt, image_data=None, mime_type=None):
    if not API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing in Render settings.")

    parts = [{"text": prompt}]

    if image_data:
        parts.append({
            "inline_data": {
                "mime_type": mime_type or "image/jpeg",
                "data": image_data
            }
        })

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 1400
        }
    }

    response = requests.post(
        API_URL,
        params={"key": API_KEY},
        json=payload,
        timeout=60
    )

    if not response.ok:
        logging.error("Gemini error: %s", response.text[:1000])
        raise RuntimeError(
            f"Gemini API error ({response.status_code}). "
            "Check the configured model and API key."
        )

    result = response.json()
    candidates = result.get("candidates", [])

    if not candidates:
        raise RuntimeError("AI did not return an answer.")

    answer = "\n".join(
        part.get("text", "")
        for part in candidates[0].get("content", {}).get("parts", [])
        if part.get("text")
    ).strip()

    if not answer:
        raise RuntimeError("AI returned an empty answer.")

    return answer


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "app": "సైదావలి AI",
        "model": MODEL
    })


@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json(silent=True) or {}

        question = str(data.get("question", "")).strip()
        language_code = data.get("language", "te")
        language = get_language(language_code)

        if not question:
            return jsonify({"error": "Please enter your question."}), 400

        if len(question) > 5000:
            return jsonify({"error": "Question is too long."}), 400

        prompt = f"""
You are సైదావలి AI, a helpful farming assistant.

Reply only in {language["name"]}.
Use simple, clear language.

Help with:
- Crop cultivation
- Crop care
- Pest and disease observations
- Irrigation and soil information
- Farming practices
- General questions

Give practical suggestions in numbered steps when useful.
Do not invent weather, soil test results, prices or sensor readings.
If information is uncertain, clearly say so.
For crop disease questions, do not claim a confirmed diagnosis
without sufficient evidence. Recommend local agricultural experts
or a soil/plant laboratory when appropriate.

User question:
{question}
"""

        answer = call_gemini(prompt)

        return jsonify({
            "answer": answer,
            "language": language_code
        })

    except Exception as error:
        logging.exception("Chat endpoint failed")
        return jsonify({"error": str(error)}), 500


@app.route("/analyze-image", methods=["POST"])
def analyze_image():
    try:
        photo = request.files.get("photo")
        language_code = request.form.get("language", "te")
        crop_name = request.form.get("crop", "").strip()
        symptoms = request.form.get("symptoms", "").strip()
        language = get_language(language_code)

        if not photo:
            return jsonify({"error": "Please select a photo."}), 400

        if photo.mimetype not in [
            "image/jpeg", "image/png", "image/webp"
        ]:
            return jsonify({
                "error": "Please upload a JPG, PNG or WEBP image."
            }), 400

        image_bytes = photo.read()

        if not image_bytes:
            return jsonify({"error": "Selected image is empty."}), 400

        if len(image_bytes) > 8 * 1024 * 1024:
            return jsonify({"error": "Image is larger than 8 MB."}), 400

        image_data = base64.b64encode(image_bytes).decode("utf-8")

        prompt = f"""
You are the Crop Doctor assistant in సైదావలి AI.

Analyze the attached crop/plant photograph.
Reply only in {language["name"]}.

Crop name provided by user: {crop_name or "Not provided"}
Symptoms described by user: {symptoms or "Not provided"}

Use this structure:
1. What is visible in the photograph?
2. Possible crop health issue, only if there is visual evidence.
3. Other possible explanations.
4. Practical next steps for the farmer.
5. Prevention and care suggestions.
6. What additional information or clearer photo may be needed?

Important safety rules:
- Do not pretend that visual analysis is a confirmed diagnosis.
- Do not invent a pest, disease, nutrient deficiency or treatment.
- If the photo is unclear, say that identification is uncertain.
- Do not recommend exact pesticide doses or unsafe chemical mixing.
- Encourage advice from a qualified local agricultural officer
  before applying pesticides or other chemicals.
- Never invent weather or soil sensor readings.
"""

        answer = call_gemini(
            prompt,
            image_data=image_data,
            mime_type=photo.mimetype
        )

        return jsonify({
            "answer": answer,
            "language": language_code
        })

    except Exception as error:
        logging.exception("Image analysis endpoint failed")
        return jsonify({"error": str(error)}), 500


@app.route("/tts", methods=["POST"])
def text_to_speech():
    try:
        data = request.get_json(silent=True) or {}

        text = str(data.get("text", "")).strip()
        language = get_language(data.get("language", "te"))

        if not text:
            return jsonify({"error": "No text to speak."}), 400

        if len(text) > 4000:
            return jsonify({"error": "Text is too long."}), 400

        audio_buffer = BytesIO()

        gTTS(
            text=text,
            lang=language["tts"],
            slow=False
        ).write_to_fp(audio_buffer)

        audio_buffer.seek(0)

        return send_file(
            audio_buffer,
            mimetype="audio/mpeg",
            as_attachment=False,
            download_name="saidavali-ai.mp3"
        )

    except Exception:
        logging.exception("Voice generation failed")
        return jsonify({
            "error": "Voice service is temporarily unavailable."
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Maximum upload size is 8 MB."
    }), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
