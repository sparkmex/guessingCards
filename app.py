import os
import uuid
import glob
import traceback

os.environ["PATH"] += r";C:\Users\ilian\Documents\cicd\guessCards2\ffmpeg\ffmpeg-8.1-essentials_build\bin"

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import yt_dlp
import whisper
import spacy

FFMPEG_PATH = r"C:\Users\ilian\Documents\cicd\guessCards2\ffmpeg\ffmpeg-8.1-essentials_build\bin"

app = Flask(__name__)
CORS(app)

model = whisper.load_model("small")
nlp   = spacy.load("es_core_news_md")

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/transcribe", methods=["POST"])
def transcribe():
    data    = request.get_json()
    url     = data.get("url")
    minutes = int(data.get("minutes", 1))
    seconds = minutes * 60

    if not url:
        return jsonify({"error": "URL requerida"}), 400

    audio_id   = uuid.uuid4().hex
    audio_base = f"audio_{audio_id}"
    audio_mp3  = audio_base + ".mp3"

    try:
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': audio_base + '.%(ext)s',
            'ffmpeg_location': FFMPEG_PATH,
            'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'mp3'}],
            'postprocessor_args': ['-ss', '0', '-t', str(seconds)],
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        if not os.path.exists(audio_mp3):
            archivos = glob.glob(audio_base + ".*")
            if not archivos:
                return jsonify({"error": "No se generó el archivo de audio"}), 500
            audio_mp3 = archivos[0]

        result = model.transcribe(audio_mp3, language="es")
        return jsonify({"text": result["text"]})

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

    finally:
        for f in glob.glob(audio_base + ".*"):
            try:
                os.remove(f)
            except:
                pass

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    text = data.get("text", "")

    if not text:
        return jsonify({"error": "Texto requerido"}), 400

    try:
        doc = nlp(text)

        verbs   = {}
        nouns   = {}
        adjs    = {}
        advs    = {}
        persons = {}
        places  = {}
        orgs    = {}

        for token in doc:
            if not token.is_alpha:
                continue
            word = token.lemma_.lower()
            if token.pos_ == "VERB":
                verbs[word] = verbs.get(word, 0) + 1
            elif token.pos_ == "NOUN":
                nouns[word] = nouns.get(word, 0) + 1
            elif token.pos_ == "ADJ":
                adjs[word]  = adjs.get(word, 0) + 1
            elif token.pos_ == "ADV":
                advs[word]  = advs.get(word, 0) + 1

        for ent in doc.ents:
            name = ent.text.strip()
            if ent.label_ == "PER":
                persons[name] = persons.get(name, 0) + 1
            elif ent.label_ == "LOC":
                places[name]  = places.get(name, 0) + 1
            elif ent.label_ == "ORG":
                orgs[name]    = orgs.get(name, 0) + 1

        def sort_dict(d):
            return sorted(d.items(), key=lambda x: x[1], reverse=True)

        total_words     = len([t for t in doc if t.is_alpha])
        unique_words    = len(set(t.lemma_.lower() for t in doc if t.is_alpha))
        total_sentences = len(list(doc.sents))

        return jsonify({
            "verbs":   sort_dict(verbs),
            "nouns":   sort_dict(nouns),
            "adjs":    sort_dict(adjs),
            "advs":    sort_dict(advs),
            "persons": sort_dict(persons),
            "places":  sort_dict(places),
            "orgs":    sort_dict(orgs),
            "stats": {
                "total_words":     total_words,
                "unique_words":    unique_words,
                "total_sentences": total_sentences,
            }
        })

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)