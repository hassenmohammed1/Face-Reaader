"""Webcam face expressions + live speech-to-text.

Install:  pip install "opencv-python<5" numpy sounddevice faster-whisper
Run:      python face_reader.py      (press q to quit)
"""
import os
import queue
import re
import threading
import urllib.request

import cv2
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

MODEL_FILE = "emotion-ferplus-8.onnx"
MODEL_URL = ("https://github.com/onnx/models/raw/main/validated/vision/"
             "body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx")
EMOTIONS = ["neutral", "smile", "surprise", "sad", "anger",
            "disgust", "fear", "contempt"]
CURSE_WORDS = {"damn", "hell", "crap"}  # add your own
RATE, CHUNK_SECONDS = 16000, 4

audio_queue = queue.Queue()
latest = {"text": "(listening...)", "cursing": False}


def on_audio(indata, frames, time, status):
    audio_queue.put(indata[:, 0].copy())


def transcribe():
    """Runs in the background so the video does not freeze."""
    whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
    buffer = np.zeros(0, dtype=np.float32)
    while True:
        buffer = np.concatenate([buffer, audio_queue.get()])
        if len(buffer) < RATE * CHUNK_SECONDS:
            continue
        segments, _ = whisper.transcribe(buffer, language="en", vad_filter=True)
        text = " ".join(s.text.strip() for s in segments)
        buffer = np.zeros(0, dtype=np.float32)
        if text:
            words = set(re.findall(r"[a-z']+", text.lower()))
            latest["text"] = text
            latest["cursing"] = bool(words & CURSE_WORDS)
            print("SAID:", text)


def main():
    if not os.path.exists(MODEL_FILE):
        print("Downloading emotion model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)

    emotion_net = cv2.dnn.readNetFromONNX(MODEL_FILE)
    face_finder = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Could not open the camera.")

    threading.Thread(target=transcribe, daemon=True).start()

    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                        callback=on_audio):
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_finder.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                face = cv2.resize(gray[y:y + h, x:x + w], (64, 64))
                emotion_net.setInput(face.astype(np.float32).reshape(1, 1, 64, 64))
                scores = emotion_net.forward()[0]
                probs = np.exp(scores - scores.max())
                probs /= probs.sum()
                best = int(probs.argmax())
                label = f"{EMOTIONS[best]} {probs[best]:.0%}"
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            caption = latest["text"][-60:]
            if latest["cursing"]:
                caption = "[CURSING] " + caption
            bottom = frame.shape[0]
            cv2.rectangle(frame, (0, bottom - 45), (frame.shape[1], bottom),
                          (0, 0, 0), -1)
            cv2.putText(frame, caption, (10, bottom - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow("Face Reader", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
