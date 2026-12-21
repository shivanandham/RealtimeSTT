#!/usr/bin/env python3
"""
Push-to-toggle dictation for Linux desktops: run once to start, again to stop.

Bind it to a keyboard shortcut. The first run records the default microphone
and pastes each phrase at the cursor when you pause; the second run signals it
to paste what is left and stop. It also stops after a minute without speech.
Environment: DICTATE_MODEL (default small.en), DICTATE_LANGUAGE (default en).
Needs parecord, xclip, notify-send and write access to /dev/uinput.
"""

import fcntl
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # cached models only, no network on each run
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RATE = 16000
MAX_SECONDS = 600
IDLE_SECONDS = 60  # a forgotten microphone must not keep typing what the room says
PAUSE_MS = 500  # silence that ends a phrase; lower is snappier but splits sentences more
MAX_PHRASE_SECONDS = 15
LOCK_PATH = Path(os.environ.get("XDG_RUNTIME_DIR", tempfile.gettempdir())) / "realtimestt-dictate.lock"

KEY_LEFTSHIFT, KEY_INSERT = 42, 110


class Notifier:
    """
    Shows one desktop notification and updates it in place.
    """

    def __init__(self):
        self.id = "0"

    def show(self, text):
        """
        Replaces the notification text.
        """
        result = subprocess.run(
            ["notify-send", "-p", "-e", "-r", self.id, "-a", "Dictation", "Dictation", text],
            capture_output=True, text=True,
        )
        self.id = result.stdout.strip() or self.id


class PasteKeyboard:
    """
    Virtual keyboard that presses Shift+Insert, which pastes in terminals and ordinary apps alike.
    """

    def __init__(self):
        self.fd = os.open("/dev/uinput", os.O_WRONLY)
        fcntl.ioctl(self.fd, 0x40045564, 1)  # UI_SET_EVBIT, EV_KEY
        for key in range(1, 128):  # a full key range makes udev classify it as a keyboard
            fcntl.ioctl(self.fd, 0x40045565, key)  # UI_SET_KEYBIT
        # UI_DEV_SETUP with struct uinput_setup: bus, vendor, product, version, name, ff_effects_max
        fcntl.ioctl(self.fd, 0x405C5503, struct.pack("4H80sI", 3, 1, 1, 1, b"realtimestt-dictate", 0))
        fcntl.ioctl(self.fd, 0x5501)  # UI_DEV_CREATE

    def _key(self, key, value):
        for event in ((1, key, value), (0, 0, 0)):
            os.write(self.fd, struct.pack("llHHi", 0, 0, *event))
        time.sleep(0.02)

    def paste(self):
        """
        Presses and releases Shift+Insert.
        """
        for key, value in ((KEY_LEFTSHIFT, 1), (KEY_INSERT, 1), (KEY_INSERT, 0), (KEY_LEFTSHIFT, 0)):
            self._key(key, value)
        time.sleep(0.2)  # closing the device too early can drop the last events


def copy(text):
    """
    Puts text on both selections: terminals paste PRIMARY on Shift+Insert, other apps CLIPBOARD.
    """
    for selection in ("primary", "clipboard"):
        subprocess.run(
            ["xclip", "-selection", selection], input=text.encode(), check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


def load_engine():
    """
    Loads the faster-whisper engine on the CPU.
    """
    from RealtimeSTT.transcription_engines.base import TranscriptionEngineConfig
    from RealtimeSTT.transcription_engines.faster_whisper_engine import FasterWhisperEngine

    return FasterWhisperEngine(TranscriptionEngineConfig(
        model=os.environ.get("DICTATE_MODEL", "small.en"),
        compute_type="int8", beam_size=1, suppress_tokens=[-1],
    ))


def list_sources():
    """
    Lists real microphones with volume, mute and default state.
    """
    def pactl(*args):
        return subprocess.run(["pactl", *args], capture_output=True, text=True, check=True).stdout

    default = pactl("get-default-source").strip()
    return [
        {
            "name": s["name"], "label": s["description"], "mute": s["mute"], "default": s["name"] == default,
            "volume": int(next(iter(s["volume"].values()))["value_percent"].rstrip("%")),
        }
        for s in json.loads(pactl("-f", "json", "list", "sources"))
        if not s["name"].endswith(".monitor")
    ]


def dictating():
    """
    Reports whether the keyboard shortcut has a dictation in progress.
    """
    try:
        return Path(f"/proc/{int(LOCK_PATH.read_text())}").exists()
    except (OSError, ValueError):
        return False


def start_recorder(stdout, source=None):
    """
    Starts recording 16 kHz mono int16 PCM from a source, or from the default microphone.
    """
    device = ["-d", source] if source else []
    return subprocess.Popen(
        ["parecord", "--raw", "--format=s16le", f"--rate={RATE}", "--channels=1", "--latency-msec=50", *device],
        stdout=stdout,
    )


def transcribe(engine, data):
    """
    Turns recorded PCM bytes into a single line of text.
    """
    import numpy as np

    audio = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768
    text = engine.transcribe(audio, language=os.environ.get("DICTATE_LANGUAGE", "en")).text
    return " ".join(text.split())  # a newline could submit a prompt


def next_phrase(audio, final=False):
    """
    Splits int16 audio into a finished phrase, or None, and the audio still to be handled.
    """
    import numpy as np
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(min_silence_duration_ms=PAUSE_MS, speech_pad_ms=200)
    speech = get_speech_timestamps(audio.astype(np.float32) / 32768, options)
    if not speech:
        return None, audio[-RATE // 2:]  # keep a little in case a word is just starting
    start, end = speech[0]["start"], speech[-1]["end"]
    if final or end < len(audio):
        return audio[start:end], audio[end:]
    if len(audio) - start > MAX_PHRASE_SECONDS * RATE:  # no pause yet: cut at the quietest 100 ms of the last 3 s
        window = RATE // 10
        tail = audio[-3 * RATE:].astype(np.float32)
        loudness = np.square(tail[: len(tail) // window * window].reshape(-1, window)).mean(axis=1)
        cut = len(audio) - len(tail) + int(loudness.argmin()) * window + window // 2
        return audio[start:cut], audio[cut:]
    return None, audio[start:]


def dictate(stop, notifier):
    """
    Pastes phrases as they are spoken until stop is set, the speaker goes quiet or time runs out.
    """
    import numpy as np

    phrases = []
    with tempfile.TemporaryFile() as audio_file:
        recorder = start_recorder(audio_file)
        try:
            notifier.show("🎙 Listening… press the shortcut again to finish")
            try:
                keyboard = PasteKeyboard()  # created early so the compositor has it by paste time
            except OSError:
                keyboard = None
            engine = load_engine()
            offset, pending = 0, np.empty(0, np.int16)
            started = last_speech = time.monotonic()
            final = False
            while not final:
                final = stop.wait(0.2)
                if final:
                    time.sleep(0.2)  # catch the end of the last word
                if recorder.poll() is not None:
                    raise RuntimeError("Microphone recording failed")
                size = os.fstat(audio_file.fileno()).st_size // 2 * 2
                # pread leaves the file position alone, which the recorder shares
                chunk = os.pread(audio_file.fileno(), size - offset, offset)
                offset += len(chunk)
                pending = np.concatenate([pending, np.frombuffer(chunk, np.int16)])
                phrase, pending = next_phrase(pending, final)
                if phrase is not None:
                    text = transcribe(engine, phrase.tobytes())
                    last_speech = time.monotonic()
                    if text:
                        phrases.append(text)
                        print(text, flush=True)
                        if keyboard:
                            copy(text if len(phrases) == 1 else " " + text)
                            keyboard.paste()
                now = time.monotonic()
                if now - started > MAX_SECONDS or (len(pending) <= RATE // 2 and now - last_speech > IDLE_SECONDS):
                    break
        finally:
            recorder.terminate()
            recorder.wait()

    if not phrases:
        notifier.show("No speech heard")
        return
    time.sleep(0.3)  # let the app read the last phrase before the clipboard changes
    copy(" ".join(phrases))
    notifier.show("Stopped, full text copied" if keyboard else "Copied, press Shift+Insert to paste")


def main():
    """
    Starts dictation, or finishes the one already running.
    """
    lock = open(LOCK_PATH, "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        pid = lock.read().strip()
        if pid:
            os.kill(int(pid), signal.SIGUSR1)
        return

    stop = threading.Event()
    signal.signal(signal.SIGUSR1, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # unwind so the recorder is stopped too
    lock.truncate(0)
    lock.write(str(os.getpid()))
    lock.flush()
    notifier = Notifier()
    try:
        dictate(stop, notifier)
    except Exception as exc:
        notifier.show(f"Failed: {exc}")
        raise
    finally:
        lock.truncate(0)


if __name__ == "__main__":
    main()
