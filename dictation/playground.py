#!/usr/bin/env python3
"""
Local web page for testing microphones through the same recording and transcription path as dictate.py.

Run it with the project virtualenv and open http://127.0.0.1:8765. Recordings stay in memory.
"""

import io
import json
import subprocess
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import dictate

PORT = 8765
ORIGIN = f"http://127.0.0.1:{PORT}"
MAX_SECONDS = 60
ABANDONED_SECONDS = 5  # stop the microphone if the page goes away

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Dictation playground</title>
<meta name="viewport" content="width=device-width">
<style>
:root{color-scheme:light dark}
body{font:16px/1.5 system-ui;max-width:640px;margin:40px auto;padding:0 16px}
label{display:block;margin:16px 0 4px;font-weight:600}
select,button,input,textarea{font:inherit}select,input,textarea{width:100%;box-sizing:border-box}
kbd{display:inline-block;padding:6px 16px;margin-right:8px;border:2px solid #888;border-radius:6px;font:inherit}
kbd.on{background:#137333;border-color:#137333;color:#fff}
button{padding:8px 16px;margin:16px 8px 0 0}
meter{width:100%;height:28px}#text{font-size:20px;min-height:60px}
</style>
<h1>Dictation playground</h1>
<h2>Test the shortcut</h2>
<p>Click in the box, press Ctrl+Shift+Space, speak, then press it again.</p>
<p><kbd id="kCtrl">Ctrl</kbd><kbd id="kShift">Shift</kbd><kbd id="kSpace">Space</kbd></p>
<p>Shortcut: <strong id="dictating" role="status">idle</strong><br>Dictation listens to: <strong id="using"></strong></p>
<p><small>Space may stay dark when the shortcut works, because GNOME catches it before the browser does.</small></p>
<label for="box">Text lands here</label><textarea id="box" rows="4" autofocus></textarea>
<h2>Test a microphone</h2>
<label for="mic">Microphone</label><select id="mic"></select>
<label for="vol">Input volume: <span id="volText"></span></label>
<input id="vol" type="range" min="0" max="100">
<button id="rec">Record</button><button id="def">Use this mic for dictation</button>
<label for="level">Mic activity (live)</label><meter id="level" min="0" max="100"></meter>
<p id="status" role="status">Pick a mic, press Record and speak.</p>
<label>What dictation heard</label><p id="text"></p>
<audio id="audio" controls hidden></audio>
<script>
const $=id=>document.getElementById(id);let sources=[],active=false;
async function api(path,body){
  const r=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  const j=await r.json();if(!r.ok)throw Error(j.error);return j}
const guard=f=>async()=>{try{await f()}catch(e){$('status').textContent='Error: '+e.message}};
function showVol(){const s=sources.find(s=>s.name===$('mic').value);if(s){$('vol').value=s.volume;$('volText').textContent=s.volume+'%'+(s.mute?' (muted)':'')}}
async function load(keep){sources=await api('/sources');$('mic').replaceChildren(...sources.map(s=>new Option(s.label+(s.default?' (current default)':''),s.name,false,keep?s.name===keep:s.default)));$('using').textContent=sources.find(s=>s.default)?.label??'no microphone';showVol()}
$('mic').onchange=showVol;
$('vol').oninput=()=>$('volText').textContent=$('vol').value+'%';
$('vol').onchange=guard(async()=>{const m=$('mic').value;await api('/volume',{source:m,volume:+$('vol').value});await load(m)});
$('def').onclick=guard(async()=>{const m=$('mic').value;await api('/default',{source:m});await load(m);$('status').textContent='Dictation will now use this mic.'});
async function poll(){
  try{const l=await api('/monitor',{source:$('mic').value});$('level').value=l.level;
    $('dictating').textContent=l.dictating?'recording or transcribing':'idle';
    if(active&&!l.recording)await stop()}catch(e){$('status').textContent='Error: '+e.message}
  setTimeout(poll,document.hidden?1000:150)}
const keys={Control:'kCtrl',Shift:'kShift',' ':'kSpace'};
const clearKeys=()=>document.querySelectorAll('kbd').forEach(k=>k.classList.remove('on'));let keyTimer;
addEventListener('keydown',e=>{const k=keys[e.key];if(!k)return;$(k).classList.add('on');clearTimeout(keyTimer);keyTimer=setTimeout(clearKeys,1500)});
addEventListener('keyup',e=>{const k=keys[e.key];if(k)$(k).classList.remove('on')});
addEventListener('blur',clearKeys);
addEventListener('focus',()=>guard(()=>load($('mic').value))());
async function stop(){
  if(!active)return;active=false;$('rec').disabled=true;$('status').textContent='Transcribing…';
  try{const r=await api('/stop',{});$('text').textContent=r.text||'(no speech heard)';$('status').textContent=r.verdict;
    $('audio').src='/audio.wav?'+Date.now();$('audio').hidden=false}
  finally{$('rec').disabled=false;$('rec').textContent='Record';$('mic').disabled=false}}
$('rec').onclick=guard(async()=>{
  if(active)return stop();
  await api('/start',{source:$('mic').value});$('text').textContent='';$('mic').disabled=true;
  $('rec').textContent='Stop';$('status').textContent='Listening… speak now, then press Stop.';active=true});
guard(load)().then(poll);
</script></html>"""


def verdict(data):
    """
    Describes the signal quality of recorded PCM bytes.
    """
    audio = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768
    if not len(audio) or not np.abs(audio).max():
        return "No signal at all: this mic is silent or muted."
    clipped = (np.abs(audio) > 0.98).mean()
    peak = np.abs(audio).max()
    if clipped > 0.01:
        return f"Badly distorted: {clipped:.0%} of the audio is at maximum. Lower the input volume."
    if peak < 0.03:
        return f"Very quiet (peak {peak:.1%}). Raise the input volume or move closer."
    return f"Signal looks fine (peak {peak:.0%})."


class Recording:
    """
    Holds one in-memory recording, or with rolling set only its last second.
    """

    def __init__(self, rolling=False):
        self.rolling = rolling
        self.source = None
        self.process = None
        self.data = b""
        self.last_poll = 0.0

    def start(self, source):
        """
        Starts recording, replacing any earlier recording.
        """
        self.stop()
        self.data, self.last_poll, self.source = b"", time.monotonic(), source
        self.process = dictate.start_recorder(subprocess.PIPE, source)
        self.reader = threading.Thread(target=self._read, args=(self.process,), daemon=True)
        self.reader.start()

    def _read(self, process):
        while chunk := process.stdout.read1(4096):
            self.data = (self.data + chunk)[-dictate.RATE * 2:] if self.rolling else self.data + chunk
            if (len(self.data) > MAX_SECONDS * dictate.RATE * 2
                    or time.monotonic() - self.last_poll > ABANDONED_SECONDS):
                process.terminate()

    def stop(self):
        """
        Stops the recorder if it is running.
        """
        if self.process:
            self.process.terminate()
            self.process.wait()
            self.reader.join()
            self.process = None

    def level(self):
        """
        Returns the peak of the last 150 ms on a 60 dB scale from 0 to 100.
        """
        tail = self.data[: len(self.data) // 2 * 2][-int(0.15 * dictate.RATE) * 2:]
        peak = np.abs(np.frombuffer(tail, np.int16).astype(np.float32)).max(initial=1) / 32768
        return max(0, round(100 + 20 * np.log10(peak) * 100 / 60))

    def running(self):
        """
        Reports whether the microphone is open.
        """
        return bool(self.process and self.process.poll() is None)

    def wav(self):
        """
        Returns the recording as a WAV file.
        """
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(dictate.RATE)
            wav.writeframes(self.data)
        return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    """
    Serves the page and its small JSON API to this machine only.
    """

    def log_message(self, *args):
        """
        Silences per-request logging.
        """

    def reply(self, body, content_type="application/json", status=200):
        """
        Sends bytes as they are and anything else as JSON.
        """
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def handle_request(self, action):
        """
        Rejects other websites, then runs the action and reports failures as JSON.
        """
        # Other sites must not reach the microphone: Host stops DNS rebinding, Origin stops cross-site posts.
        if (self.headers.get("Host") != ORIGIN.removeprefix("http://")
                or self.headers.get("Origin", ORIGIN) != ORIGIN):
            return self.reply({"error": "forbidden"}, status=403)
        try:
            action()
        except Exception as exc:
            self.reply({"error": str(exc)}, status=500)

    def do_GET(self):
        """
        Handles page, source and audio requests.
        """
        self.handle_request(self._get)

    def _get(self):
        path = self.path.partition("?")[0]
        if path == "/":
            self.reply(PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/sources":
            self.reply(dictate.list_sources())
        elif path == "/audio.wav":
            self.reply(recording.wav(), "audio/wav")
        else:
            self.reply({"error": "not found"}, status=404)

    def check(self, source):
        """
        Refuses sources that are not listed microphones.
        """
        if source not in [s["name"] for s in dictate.list_sources()]:
            raise ValueError("Unknown microphone")

    def do_POST(self):
        """
        Handles recording and microphone changes.
        """
        self.handle_request(self._post)

    def _post(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/stop":
            time.sleep(0.2)
            recording.stop()
            text = dictate.transcribe(engine, recording.data) if recording.data else ""
            return self.reply({"text": text, "verdict": verdict(recording.data)})
        source = body["source"]
        if self.path == "/monitor":
            with monitor_lock:
                recording.last_poll = monitor.last_poll = time.monotonic()
                if source != monitor.source or not monitor.running():
                    self.check(source)
                    monitor.start(source)
            return self.reply(
                {"level": monitor.level(), "recording": recording.running(), "dictating": dictate.dictating()}
            )
        self.check(source)
        if self.path == "/start":
            recording.start(source)
        elif self.path == "/volume":
            volume = min(100, max(0, int(body["volume"])))
            subprocess.run(["pactl", "set-source-volume", source, f"{volume}%"], check=True)
        elif self.path == "/default":
            subprocess.run(["pactl", "set-default-source", source], check=True)
        else:
            return self.reply({"error": "not found"}, status=404)
        self.reply({"ok": True})


if __name__ == "__main__":
    engine = dictate.load_engine()
    recording, monitor, monitor_lock = Recording(), Recording(rolling=True), threading.Lock()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Dictation playground: {ORIGIN}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        recording.stop()
        monitor.stop()
