from flask import Flask, render_template, request, jsonify
from faster_whisper import WhisperModel

app = Flask(__name__)
model = WhisperModel("base", device="cpu", compute_type="int8")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload_audio', methods=['POST'])
def upload_audio():
    audio = request.files['audio']
    audio.save('recording.webm')
    segments, info = model.transcribe('recording.webm', language='ta')
    text = ''.join([s.text for s in segments])
    return jsonify({'text': text})

if __name__ == '__main__':
    app.run(debug=True)
