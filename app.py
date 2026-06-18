from flask import Flask, render_template, request, jsonify, send_file
from faster_whisper import WhisperModel
from gtts import gTTS

app = Flask(__name__)

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/upload_audio', methods=['POST'])
def upload_audio():

    audio = request.files['audio']
    audio.save('recording.webm')

    segments, info = model.transcribe(
        'recording.webm',
        language='ta'
    )

    text = ''.join([s.text for s in segments])

    return jsonify({
        'text': text
    })


@app.route('/summarize', methods=['POST'])
def summarize():

    text = request.form.get('text', '')

    sentences = text.split('.')

    if len(sentences) > 5:
        summary = '. '.join(sentences[:5]) + '.'
    else:
        summary = text

    return jsonify({
        'summary': summary
    })


@app.route('/reply', methods=['POST'])
def reply():

    text = request.form.get('text', '')

    if text.strip() == '':
        return jsonify({
            'status': 'error',
            'message': 'No text provided'
        })

    tts = gTTS(
        text=text,
        lang='ta'
    )

    tts.save("reply.mp3")

    return send_file(
        "reply.mp3",
        mimetype="audio/mpeg"
    )


if __name__ == '__main__':
    app.run(debug=True)