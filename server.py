import os
import base64
import logging
import re
import time
from io import BytesIO

import requests
from flask import Flask, request, jsonify, render_template, send_file
from gtts import gTTS

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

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
    "kn": {"name": "Kannada", "tts": "kn"},
}


def get_language(code):
    return LANGUAGES.get(str(code).lower(), LANGUAGES["te"])


def clean_markdown(text):
    if not text:
        return ""

    text = str(text)

    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)

    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"__(.*?)__", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\*)\*(?!\*)(.*?)\*(?!\*)", r"\1", text)
    text = re.sub(r"(?<!_)_(?!_)(.*?)_(?!_)", r"\1", text)

    text = text.replace("```", "")
    text = text.replace("`", "")

    text = re.sub(r"(?m)^\s*>\s?", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def optimize_image(image_bytes, mime_type):
    if not PIL_AVAILABLE:
        logging.warning("Pillow unavailable; original image used.")
        return image_bytes, mime_type

    try:
        image = Image.open(BytesIO(image_bytes))
        image = image.convert("RGB")

        max_dimension = 1024

        if max(image.size) > max_dimension:
            image.thumbnail((max_dimension, max_dimension))

        output = BytesIO()

        image.save(
            output,
            format="JPEG",
            quality=75,
            optimize=True
        )

        optimized = output.getvalue()

        logging.info(
            "Image optimized: %s bytes -> %s bytes",
            len(image_bytes),
            len(optimized)
        )

        return optimized, "image/jpeg"

    except Exception:
        logging.exception("Image optimization failed")
        return image_bytes, mime_type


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
        "contents": [
            {
                "role": "user",
                "parts": parts
            }
        ],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 800
        }
    }

    # Retry temporary connection / timeout failures.
    for attempt in range(2):
        try:
            response = requests.post(
                API_URL,
                params={"key": API_KEY},
                json=payload,
                timeout=(20, 120)
            )

            if not response.ok:
                logging.error(
                    "Gemini API returned status %s",
                    response.status_code
                )

                if response.status_code == 429:
                    raise RuntimeError(
                        "AI request limit reached. Please try again later."
                    )

                if response.status_code in (400, 404):
                    raise RuntimeError(
                        "Gemini model or request configuration is invalid. "
                        "Check GEMINI_MODEL in Render settings."
                    )

                raise RuntimeError(
                    f"Gemini API error ({response.status_code})."
                )

            result = response.json()

            candidates = result.get("candidates", [])

            if not candidates:
                raise RuntimeError("AI did not return an answer.")

            content = candidates[0].get("content", {})
            response_parts = content.get("parts", [])

            answer = "\n".join(
                part.get("text", "")
                for part in response_parts
                if part.get("text")
            ).strip()

            if not answer:
                raise RuntimeError("AI returned an empty answer.")

            return clean_markdown(answer)

        except requests.Timeout:
            logging.warning(
                "Gemini timeout on attempt %s",
                attempt + 1
            )

            if attempt == 1:
                raise

            time.sleep(2)

        except requests.ConnectionError:
            logging.warning(
                "Gemini connection error on attempt %s",
                attempt + 1
            )

            if attempt == 1:
                raise

            time.sleep(2)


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
        language_code = str(data.get("language", "te")).lower()
        language = get_language(language_code)

        if not question:
            return jsonify({
                "error": "Please enter your question."
            }), 400

        if len(question) > 5000:
            return jsonify({
                "error": "Question is too long."
            }), 400

        prompt = f"""
You are సైదావలి AI, a helpful farming assistant.

Reply only in {language["name"]}.
Use simple and clear language.

Formatting:
- Plain text only.
- Do not use Markdown symbols.
- Use simple numbered steps when useful.
- Keep answers concise and practical.

Help with:
- Crop cultivation
- Crop care
- Pest and disease observations
- Irrigation
- Soil information
- Farming practices
- General questions

Do not invent weather, prices, soil test results,
or sensor readings.

For crop disease questions, do not claim a confirmed
diagnosis without sufficient evidence.

User question:
{question}
"""

        answer = call_gemini(prompt)

        return jsonify({
            "answer": answer,
            "language": language_code
        })

    except requests.Timeout:
        logging.warning("Chat request timed out")

        return jsonify({
            "error": "AI response is taking too long. Please try again."
        }), 504

    except Exception:
        logging.exception("Chat endpoint failed")

        return jsonify({
            "error": "AI service error. Please try again."
        }), 500


def get_image_from_request():
    if request.is_json:
        data = request.get_json(silent=True) or {}

        image_value = str(data.get("image", "")).strip()

        if not image_value:
            return None, None, data

        mime_type = data.get("mime_type") or data.get("mimeType")

        if image_value.startswith("data:"):
            try:
                header, image_value = image_value.split(",", 1)

                match = re.match(
                    r"data:(image/[a-zA-Z0-9.+-]+);base64",
                    header
                )

                if match:
                    mime_type = match.group(1)

            except ValueError:
                return None, None, data

        try:
            image_bytes = base64.b64decode(
                image_value,
                validate=True
            )

        except Exception:
            return None, None, data

        return image_bytes, mime_type or "image/jpeg", data

    photo = request.files.get("photo")

    if not photo:
        return None, None, {}

    image_bytes = photo.read()

    data = {
        "language": request.form.get("language", "te"),
        "cropName": request.form.get("crop", ""),
        "symptoms": request.form.get("symptoms", "")
    }

    return image_bytes, photo.mimetype or "image/jpeg", data


@app.route("/analyze-image", methods=["POST"])
def analyze_image():
    try:
        image_bytes, mime_type, data = get_image_from_request()

        if not image_bytes:
            return jsonify({
                "error": "Please capture or select a crop photo."
            }), 400

        allowed_types = [
            "image/jpeg",
            "image/png",
            "image/webp"
        ]

        if mime_type not in allowed_types:
            return jsonify({
                "error": "Please upload a JPG, PNG or WEBP image."
            }), 400

        if len(image_bytes) > 8 * 1024 * 1024:
            return jsonify({
                "error": "Image is larger than 8 MB."
            }), 400

        language_code = str(
            data.get("language", "te")
        ).lower()

        language = get_language(language_code)

        crop_name = str(
            data.get("cropName", data.get("crop", ""))
        ).strip()

        symptoms = str(
            data.get("symptoms", "")
        ).strip()

        image_bytes, mime_type = optimize_image(
            image_bytes,
            mime_type
        )

        image_data = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        prompt = f"""
You are the Crop Doctor assistant in సైదావలి AI.

Analyze the attached crop or plant photograph.

Reply only in {language["name"]}.
Use simple and clear language.

Formatting:
- Plain text only.
- No Markdown symbols.
- Use numbered steps.
- Keep answers practical and concise.

Crop name: {crop_name or "Not provided"}
Symptoms: {symptoms or "Not provided"}

Use this structure:

1. What is visible in the photograph?
2. Possible crop health issue, if visual evidence exists.
3. Other possible explanations.
4. Practical next steps.
5. Prevention and care suggestions.
6. Additional information or clearer photo needed.

Safety:
- Do not claim a confirmed diagnosis.
- Do not invent disease, pest, or nutrient deficiency.
- If the photo is unclear, say identification is uncertain.
- Do not recommend exact pesticide doses or unsafe mixing.
- Recommend consulting a qualified agricultural officer
  before applying pesticides or chemicals.
- Do not invent weather or sensor readings.
"""

        answer = call_gemini(
            prompt,
            image_data=image_data,
            mime_type=mime_type
        )

        return jsonify({
            "answer": answer,
            "language": language_code
        })

    except requests.Timeout:
        logging.warning("Image analysis timed out")

        return jsonify({
            "error": "Image analysis is taking too long. Please try again."
        }), 504

    except Exception:
        logging.exception("Image analysis endpoint failed")

        return jsonify({
            "error": "Image analysis failed. Please try again."
        }), 500


@app.route("/tts", methods=["POST"])
def text_to_speech():
    try:
        data = request.get_json(silent=True) or {}

        text = str(data.get("text", "")).strip()

        language = get_language(
            data.get("language", "te")
        )

        text = clean_markdown(text)

        if not text:
            return jsonify({
                "error": "No text to speak."
            }), 400

        if len(text) > 4000:
            return jsonify({
                "error": "Text is too long."
            }), 400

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
        "error": "Maximum upload size is 12 MB."
    }), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
