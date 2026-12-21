import importlib.util
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(importlib.util.find_spec("faster_whisper"), "faster-whisper is not installed")
@unittest.skipUnless(importlib.util.find_spec("fcntl"), "dictate.py is Linux only")
class NextPhraseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("dictate", ROOT / "dictation" / "dictate.py")
        cls.dictate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.dictate)
        with wave.open(str(ROOT / "tests/unit/audio/asr-reference.wav")) as wav:
            cls.rate = wav.getframerate()
            speech = np.frombuffer(wav.readframes(wav.getnframes()), np.int16)
        assert cls.rate == 16000 and len(speech) > 2 * 16000
        cls.speech = speech
        cls.silence = np.zeros(16000, np.int16)

    def test_silence_is_dropped(self):
        phrase, rest = self.dictate.next_phrase(np.tile(self.silence, 5))
        self.assertIsNone(phrase)
        self.assertLessEqual(len(rest), 8000)

    def test_pause_ends_phrase_and_stop_flushes_unfinished_one(self):
        talking = self.speech[: 2 * 16000]
        phrase, rest = self.dictate.next_phrase(talking)
        self.assertIsNone(phrase)
        self.assertGreater(len(rest), 16000)
        self.assertIsNotNone(self.dictate.next_phrase(talking, final=True)[0])
        self.assertIsNotNone(self.dictate.next_phrase(np.concatenate([talking, self.silence]))[0])

    def test_long_speech_is_cut_without_losing_audio(self):
        talking = np.tile(self.speech[: 2 * 16000], 9)
        phrase, rest = self.dictate.next_phrase(talking)
        self.assertIsNotNone(phrase)
        self.assertGreater(len(phrase) + len(rest), len(talking) - 16000)


if __name__ == "__main__":
    unittest.main()
