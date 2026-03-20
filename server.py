from flask import Flask, request, jsonify
from flask_cors import CORS
import whisper
import tempfile
import os
import uuid
import threading

app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024

models = {}
jobs = {}  # job_id -> {status, transcript, error}

def load_model(name):
    if name not in models:
        models[name] = whisper.load_model(name)
    return models[name]

def format_time(seconds):
    m = int(seconds // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 10)
    return f"{m:02d}:{s:02d}.{ms}"

def run_transcription(job_id, tmp_path, model_name, language, task, timestamps):
    try:
        jobs[job_id]['status'] = 'processing'
        m = load_model(model_name)
        lang = None if language == 'auto' else language
        result = m.transcribe(tmp_path, language=lang, task=task, verbose=False)

        if timestamps:
            lines = []
            for seg in result['segments']:
                start = format_time(seg['start'])
                end   = format_time(seg['end'])
                lines.append(f"[{start} → {end}]  {seg['text'].strip()}")
            transcript = '\n'.join(lines)
        else:
            transcript = result['text'].strip()

        jobs[job_id]['status']     = 'done'
        jobs[job_id]['transcript'] = transcript

    except Exception as e:
        jobs[job_id]['status'] = 'error'
        jobs[job_id]['error']  = str(e)

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

@app.route('/transcribe', methods=['POST'])
def transcribe():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if not file.filename:
        return jsonify({'error': 'Empty filename'}), 400

    model_name = request.form.get('model', 'tiny')
    language   = request.form.get('language', 'auto')
    task       = request.form.get('task', 'transcribe')
    timestamps = request.form.get('timestamps', 'false') == 'true'

    if model_name not in ['tiny', 'base', 'small', 'medium']:
        model_name = 'tiny'

    suffix = os.path.splitext(file.filename)[1] or '.mp4'
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    job_id = str(uuid.uuid4())
    jobs[job_id] = {'status': 'queued', 'transcript': None, 'error': None}

    thread = threading.Thread(
        target=run_transcription,
        args=(job_id, tmp_path, model_name, language, task, timestamps),
        daemon=True
    )
    thread.start()

    return jsonify({'job_id': job_id})

@app.route('/status/<job_id>', methods=['GET'])
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(job)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    app.run(host='0.0.0.0', port=port)
