# AML Assignment 4 - Setup

## 1. Install Python dependencies
```
python -m venv venv or py -3.11 -m venv .venv
venv\Scripts\activate        (Windows)   OR   source venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
```

## 2. Install ffmpeg (needed for mp3 -> wav conversion, NOT a pip package)
- Windows: download from https://ffmpeg.org/download.html, add the `bin` folder to your PATH
- Mac: `brew install ffmpeg`
- Linux: `sudo apt install ffmpeg`

Check it worked: run `ffmpeg -version` in your terminal. If that fails, pydub's mp3 conversion will fail too, with a confusing error - fix this first.

## 3. Build the tiny image dataset (Task 1)
Drop images into these four folders (already created for you):
```
dataset/train/female/
dataset/train/male/
dataset/test/female/
dataset/test/male/
```
Folder names must be exactly `female` and `male` (lowercase) - app.py assumes
this alphabetical order when mapping predictions back to labels. Aim for at
least 2 images per class in the `test/` folders, otherwise accuracy can't be
calculated for that class. Free, copyright-clear portrait photos: Pexels or
Unsplash, search "man portrait" / "woman portrait".

Then run:
```
python train_cnn.py
```
This creates `models/gender_model.h5`. Check the printed class order matches
`CLASS_NAMES = ['female', 'male']` in app.py - if it doesn't, fix the list in
app.py to match what was actually printed.

## 4. Run the app
```
python app.py
```
Visit http://127.0.0.1:5000

First run will download the sentiment and translation models from Hugging
Face (a few hundred MB to ~2GB) - needs internet, takes a few minutes once,
then it's cached locally.

## 5. Test each feature
- Image Classification: upload any photo once gender_model.h5 exists
- Voice Sentiment: upload a short .mp3 of you saying a sentence
- Translation: upload `sample_sentences.csv` (included) to see it working immediately

## Notes on design choices
- Voice-to-text uses the `speech_recognition` + Google API approach from your
  course snippet (needs internet at request time). Sentiment classification
  uses the Transformers `pipeline("sentiment-analysis")`, matching what you
  were given. If your rubric strictly requires Transformers for the
  transcription step too, that's a separate change (swap in a Whisper ASR
  pipeline) - say so and we'll redo that route.
- Translation uses `abdulwaheed1/english-to-urdu-translation-mbart` (mBART-50
  fine-tuned for en->ur) rather than a generic `pipeline("translation")` call,
  because mBART-50 needs `src_lang`/`forced_bos_token_id` set explicitly to
  reliably produce Urdu output.
- Confidence "charts" for tasks 1 and 2 are plain CSS bars, not matplotlib
  images - faster to render per request and avoids regenerating a PNG file
  on every single upload.
