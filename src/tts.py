"""Non-blocking text-to-speech. Uses macOS `say` when available, otherwise pyttsx3 (offline)."""
import queue
import shutil
import subprocess
import sys
import threading


class Speaker:
    def __init__(self, rate=175):
        self.rate = rate
        self._queue = queue.Queue()
        self._use_say = sys.platform == "darwin" and shutil.which("say") is not None
        threading.Thread(target=self._worker, daemon=True).start()

    def speak(self, text):
        text = text.strip()
        if text:
            self._queue.put(text)

    def _worker(self):
        engine = None
        if not self._use_say:
            import pyttsx3
            engine = pyttsx3.init()   # pyttsx3 engines must live in the thread that uses them
            engine.setProperty("rate", self.rate)
        while True:
            text = self._queue.get()
            try:
                if self._use_say:
                    subprocess.run(["say", "-r", str(self.rate), text], check=False)
                else:
                    engine.say(text)
                    engine.runAndWait()
            except Exception as exc:  # never let speech crash the app
                print(f"[tts] {exc}")
