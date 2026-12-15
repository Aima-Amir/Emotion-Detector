#IMPORT LIBRARIES
import json
import queue
import re
import numpy as np
import pandas as pd
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import pyttsx3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

#CONFIGURATION
SAMPLE_RATE = 16000
VOSK_MODEL_PATH = r"C:\Users\aaima\PycharmProjects\PythonProject2\vosk-model-small-en-us-0.15"
INTENT_DATA = r"C:\Users\aaima\PycharmProjects\PythonProject2\voice_search_query_captures.csv"
EMOTION_DATA = r"C:\Users\aaima\PycharmProjects\PythonProject2\Emotion_final.csv"

#LANGUAGE CHECK
def is_english_text(text):
    pattern = r"^[a-zA-Z0-9\s.,!?'\"]+$"
    return bool(re.match(pattern, text))

#LOAD INTENT MODEL
intent_df = pd.read_csv(INTENT_DATA)
intent_vectorizer = TfidfVectorizer()
X_intent = intent_vectorizer.fit_transform(intent_df["query_text"])
y_intent = intent_df["intent"]
intent_model = LogisticRegression(max_iter=1000)
intent_model.fit(X_intent, y_intent)
def predict_intent(text):
    return intent_model.predict(intent_vectorizer.transform([text]))[0]

#LOAD EMOTION MODEL
emotion_df = pd.read_csv(EMOTION_DATA)
emotion_vectorizer = TfidfVectorizer()
X_emotion = emotion_vectorizer.fit_transform(emotion_df["Text"])
y_emotion = emotion_df["Emotion"]
emotion_model = LogisticRegression(max_iter=1000)
emotion_model.fit(X_emotion, y_emotion)
def predict_emotion(text):
    return emotion_model.predict(emotion_vectorizer.transform([text]))[0]

#VOSK STT
vosk_model = Model(VOSK_MODEL_PATH)
recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)
audio_q = queue.Queue()
def audio_callback(indata, frames, time_info, status):
    audio_q.put(indata[:, 0].copy())

def speech_to_text():
    recognizer.Reset()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=audio_callback):
        while True:
            audio = audio_q.get()
            pcm = (audio * 32767).astype(np.int16).tobytes()
            if recognizer.AcceptWaveform(pcm):
                result = json.loads(recognizer.Result())
                text = result.get("text", "").strip()
                if text:
                    return text

#TTS
tts = pyttsx3.init()
tts.setProperty("rate", 160)
def speak_text(text):
    tts.say(text)
    tts.runAndWait()

#INTERFACE
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

class Voice:
    def __init__(self, root):
        self.root = root
        root.title("🎧 Voice & Text AI Assistant")
        root.geometry("650x480")
        root.resizable(False, False)
        root.configure(bg="#1e1e2f")

        style = ttk.Style()
        style.theme_use("default")

        style.configure("TNotebook", background="#1e1e2f", borderwidth=0)
        style.configure("TNotebook.Tab", background="#2b2b3c", foreground="white", padding=10)
        style.map("TNotebook.Tab", background=[("selected", "#4a90e2")])

        style.configure("TButton",
                        font=("Segoe UI", 10, "bold"),
                        background="#4a90e2",
                        foreground="white",
                        padding=6)

        style.map("TButton",
                  background=[("active", "#357abd")])

        style.configure("TLabel",
                        background="#1e1e2f",
                        foreground="white",
                        font=("Segoe UI", 10))

        # Tabs
        self.tab_control = ttk.Notebook(root)
        self.tab1 = ttk.Frame(self.tab_control)
        self.tab2 = ttk.Frame(self.tab_control)
        self.tab3 = ttk.Frame(self.tab_control)

        self.tab_control.add(self.tab1, text="🎤 STT → Intent")
        self.tab_control.add(self.tab2, text="😊 Emotion")
        self.tab_control.add(self.tab3, text="🔊 Text to Speech")
        self.tab_control.pack(expand=1, fill="both", pady=10)

        self.build_tab1()
        self.build_tab2()
        self.build_tab3()

        # Exit Button
        ttk.Button(
            root,
            text="❌ Exit",
            command=self.exit_app
        ).pack(pady=8)

    #TAB 1(STT)
    def build_tab1(self):
        ttk.Label(self.tab1, text="Speak ONE English sentence:").pack(pady=10)

        ttk.Button(
            self.tab1,
            text="🎤 Start Speaking",
            command=self.run_stt_intent
        ).pack(pady=5)

        self.stt_output = scrolledtext.ScrolledText(
            self.tab1,
            height=10,
            width=75,
            bg="#111827",
            fg="white",
            insertbackground="white"
        )
        self.stt_output.pack(pady=10)

    def run_stt_intent(self):
        self.stt_output.delete("1.0", tk.END)

        try:
            text = speech_to_text()
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        if not is_english_text(text):
            self.stt_output.insert(tk.END, "❌ English only.\n")
            return

        intent = predict_intent(text)
        self.stt_output.insert(
            tk.END,
            f"You said:\n{text}\n\nDetected Intent:\n{intent}"
        )
        speak_text(intent)

    #TAB 2(EMOTION)
    def build_tab2(self):
        ttk.Label(self.tab2, text="Speak ONE English sentence for emotion:").pack(pady=10)

        ttk.Button(
            self.tab2,
            text="🎤 Detect Emotion",
            command=self.run_emotion
        ).pack(pady=5)

        self.emotion_output = scrolledtext.ScrolledText(
            self.tab2,
            height=10,
            width=75,
            bg="#111827",
            fg="white",
            insertbackground="white"
        )
        self.emotion_output.pack(pady=10)

    def run_emotion(self):
        self.emotion_output.delete("1.0", tk.END)

        try:
            text = speech_to_text()
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        if not is_english_text(text):
            self.emotion_output.insert(tk.END, "❌ English only.\n")
            return

        emotion = predict_emotion(text)
        self.emotion_output.insert(
            tk.END,
            f"Text:\n{text}\n\nEmotion:\n{emotion}"
        )

    #TAB 3(TTS)
    def build_tab3(self):
        ttk.Label(self.tab3, text="Enter English text:").pack(pady=10)

        self.tts_entry = tk.Text(
            self.tab3,
            height=5,
            width=75,
            bg="#111827",
            fg="white",
            insertbackground="white"
        )
        self.tts_entry.pack(pady=5)

        ttk.Button(
            self.tab3,
            text="🔊 Speak Text",
            command=self.run_tts
        ).pack(pady=5)

    def run_tts(self):
        text = self.tts_entry.get("1.0", tk.END).strip()

        if not text:
            messagebox.showwarning("Warning", "Please enter text")
            return

        if not is_english_text(text):
            messagebox.showerror("Error", "English only")
            return

        speak_text(text)

    #EXIT BUTTON
    def exit_app(self):
        if messagebox.askyesno("Exit", "Do you want to exit?"):
            self.root.destroy()

#RUN PROJECT
if __name__ == "__main__":
    root = tk.Tk()
    app = Voice(root)
    root.mainloop()