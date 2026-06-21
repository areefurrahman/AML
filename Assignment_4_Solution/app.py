from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import os

# ---- Task 1: Image classification (CNN) ----
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ---- Task 2: Voice -> text -> sentiment ----
import speech_recognition as sr
from pydub import AudioSegment
from transformers import pipeline

# ---- Task 3: English -> Urdu translation ----
from transformers import MBart50TokenizerFast, MBartForConditionalGeneration

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ----------------------------------------------------------------------------
# Load the CNN once when the server starts, not on every request.
# Loading from disk inside a route would re-read the whole model file on
# every single upload, which is slow and pointless.
# ----------------------------------------------------------------------------
MODEL_PATH = 'models/gender_model.h5'

# image_dataset_from_directory() (used in train_cnn.py) assigns label indices
# alphabetically based on subfolder name. If your folders are named exactly
# "female" and "male", index 0 = female, index 1 = male. train_cnn.py prints
# the actual order it detected — double check it matches this list.
CLASS_NAMES = ['female', 'male']

gender_model = None
if os.path.exists(MODEL_PATH):
    gender_model = load_model(MODEL_PATH)

# ----------------------------------------------------------------------------
# Load the sentiment pipeline once at startup too (same reasoning as above).
# First run will download the model from Hugging Face - needs internet.
# ----------------------------------------------------------------------------
sentiment_pipeline = pipeline("sentiment-analysis")

# ----------------------------------------------------------------------------
# Translation model: mBART-50 fine-tuned for English -> Urdu.
# mBART-50 needs src_lang set on the tokenizer, and forced_bos_token_id set
# on generate() so it actually outputs Urdu instead of just echoing English
# back (this is a quirk of multilingual mBART, not a mistake in this code).
# ----------------------------------------------------------------------------
TRANSLATION_MODEL = "abdulwaheed1/english-to-urdu-translation-mbart"
translation_tokenizer = MBart50TokenizerFast.from_pretrained(TRANSLATION_MODEL, src_lang="en_XX")
translation_model = MBartForConditionalGeneration.from_pretrained(TRANSLATION_MODEL)


@app.route('/')
def home():
    return render_template('index.html')


# ==============================================================================
# TASK 1: Image classification (Male / Female) - CNN
# ==============================================================================
@app.route('/image-classification', methods=['GET', 'POST'])
def image_classification():
    if request.method == 'POST':
        if gender_model is None:
            return render_template(
                'image.html',
                result=False,
                error="No trained model found. Run train_cnn.py first so models/gender_model.h5 exists."
            )

        file = request.files['file']
        if not file:
            return render_template('image.html', result=False, error="No file selected.")

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # Preprocess exactly like training: same target size, same 0-1 scaling
        img = load_img(filepath, target_size=(128, 128))
        img_array = img_to_array(img) / 255.0
        img_array = tf.expand_dims(img_array, axis=0)

        predictions = gender_model.predict(img_array)[0]
        predicted_index = int(np.argmax(predictions))
        predicted_label = CLASS_NAMES[predicted_index]
        confidence = round(float(predictions[predicted_index]) * 100, 2)

        probs = {
            CLASS_NAMES[i]: round(float(predictions[i]) * 100, 2)
            for i in range(len(CLASS_NAMES))
        }

        return render_template(
            'image.html',
            result=True,
            image_filename=file.filename,
            label=predicted_label,
            confidence=confidence,
            probs=probs
        )

    return render_template('image.html', result=False)


# ==============================================================================
# TASK 2: Voice -> Text -> Sentiment
# ==============================================================================
@app.route('/voice-sentiment', methods=['GET', 'POST'])
def voice_sentiment():
    if request.method == 'POST':
        file = request.files['file']
        if not file:
            return render_template('voice.html', result=False, error="No audio file selected.")

        mp3_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(mp3_path)

        # speech_recognition needs wav/flac, not mp3 directly - convert first
        wav_path = mp3_path.rsplit('.', 1)[0] + '.wav'
        audio = AudioSegment.from_file(mp3_path, format="mp3")
        audio.export(wav_path, format="wav")

        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)

        try:
            transcribed_text = recognizer.recognize_google(audio_data)
        except sr.UnknownValueError:
            return render_template(
                'voice.html', result=False,
                error="Could not understand the audio. Try a clearer recording."
            )
        except sr.RequestError:
            return render_template(
                'voice.html', result=False,
                error="Speech recognition service unavailable - check your internet connection."
            )

        sentiment_result = sentiment_pipeline(transcribed_text)[0]
        label = sentiment_result['label']
        score = round(sentiment_result['score'] * 100, 2)

        return render_template(
            'voice.html',
            result=True,
            text=transcribed_text,
            label=label,
            score=score
        )

    return render_template('voice.html', result=False)


# ==============================================================================
# TASK 3: English -> Urdu Translation (CSV batch)
# ==============================================================================
@app.route('/translate', methods=['GET', 'POST'])
def translate():
    if request.method == 'POST':
        file = request.files['file']
        if not file:
            return render_template('translate.html', result=False, error="No CSV selected.")

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        dataset = pd.read_csv(filepath)
        dataset = dataset.dropna()

        if 'English' not in dataset.columns:
            return render_template(
                'translate.html', result=False,
                error="CSV must contain a column named 'English'."
            )

        sentences = dataset['English'].astype(str).tolist()

        encoded = translation_tokenizer(sentences, return_tensors="pt", padding=True, truncation=True)
        generated_tokens = translation_model.generate(
            **encoded,
            forced_bos_token_id=translation_tokenizer.lang_code_to_id["ur_PK"]
        )
        translations = translation_tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        dataset['Urdu'] = translations

        table = dataset.to_html(classes='table', index=False)
        rows = dataset.shape[0]
        cols = dataset.shape[1]

        return render_template('translate.html', result=True, table=table, rows=rows, cols=cols)

    return render_template('translate.html', result=False)


if __name__ == '__main__':
    app.run(debug=True)
