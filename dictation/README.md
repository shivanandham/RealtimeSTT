# Dictation

Speak instead of typing, in any Linux desktop app. Press a shortcut or use the
tray icon, talk, and each phrase is pasted at your text cursor when you pause.
Speech is transcribed on your computer and the audio is never saved.

This is a standalone app inside the RealtimeSTT repository. It uses the
repository's faster-whisper engine, so keep the folder where it is.

| File | What it does |
| --- | --- |
| `dictate.py` | Starts dictation, or stops it if it is running. The shortcut runs this. |
| `tray.py` | Tray icon to start, stop and choose the microphone. The service runs this. |
| `playground.py` | Web page for testing microphones and the shortcut. |

Written for and tested on Ubuntu 24.04 with GNOME on Wayland. The commands below
are for Ubuntu, and must be run from the repository root.

## 1. Install

```bash
sudo apt install pulseaudio-utils xclip libnotify-bin python3-gi \
  gir1.2-gtk-3.0 libayatana-appindicator3-1 gnome-shell-extension-appindicator
```

Create the Python environment with [uv](https://docs.astral.sh/uv/), or skip the
first line if the repository already has a `.venv`:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python faster-whisper
```

Download the speech model once. After this, dictation works offline:

```bash
.venv/bin/python -c "from faster_whisper import WhisperModel; WhisperModel('small.en')"
```

## 2. Allow pasting

Dictation pastes by pressing Shift+Insert on a virtual keyboard, which needs
write access to `/dev/uinput`. Check whether you already have it (Steam, for
example, sets it up):

```bash
test -w /dev/uinput && echo ready
```

If that prints nothing, add a rule and reboot:

```bash
echo 'KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"' \
  | sudo tee /etc/udev/rules.d/60-dictation-uinput.rules
```

This lets any program run by the logged-in user simulate key presses. Without
it, dictation still works but only copies the text to the clipboard.

## 3. Add the keyboard shortcut

Print the command to use:

```bash
echo "$PWD/.venv/bin/python $PWD/dictation/dictate.py"
```

In Settings, open Keyboard, View and Customize Shortcuts, Custom Shortcuts. Add
a shortcut with that command and press the keys you want, such as
Ctrl+Shift+Space.

## 4. Start the tray icon at login

This registers `tray.py` as a systemd user service and starts it now:

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/realtimestt-dictate.service <<EOF
[Unit]
Description=RealtimeSTT dictation tray icon
PartOf=graphical-session.target
After=graphical-session.target

[Service]
ExecStart=/usr/bin/python3 "$PWD/dictation/tray.py"
Restart=on-failure
RestartSec=3

[Install]
WantedBy=graphical-session.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now realtimestt-dictate
```

A microphone icon appears in the top bar. If it does not, log out and back in so
GNOME loads the tray extension. The shortcut works with or without the service.

| To | Run |
| --- | --- |
| Check it | `systemctl --user status realtimestt-dictate` |
| Restart it | `systemctl --user restart realtimestt-dictate` |
| Read its log | `journalctl --user -u realtimestt-dictate` |
| Turn it off for good | `systemctl --user disable --now realtimestt-dictate` |

If you move the repository, repeat steps 3 and 4.

## Using it

1. Put the text cursor where you want the text.
2. Press the shortcut, or choose Start dictation in the tray menu.
3. Talk. Text appears after each pause and goes wherever the cursor is then.
4. Press the shortcut again, or choose Stop dictation.

- It never presses Enter.
- The full text is on the clipboard after you stop, replacing what was there.
- It stops by itself after a minute without speech, or after 10 minutes in total.
- Choosing a microphone in the tray changes the system default for all apps.

## Settings

| Setting | Default | Notes |
| --- | --- | --- |
| `DICTATE_MODEL` | `small.en` | Environment variable. `base.en` is faster, `large-v3-turbo` is more accurate but slower. Download it first, as in step 1. |
| `DICTATE_LANGUAGE` | `en` | Environment variable. Other languages need a model without `.en`, such as `small`. |
| `PAUSE_MS` | `500` | In `dictate.py`. Silence that ends a phrase. |

To set a variable for the shortcut, put `env DICTATE_MODEL=base.en ` in front of
its command. For the tray, add `Environment=DICTATE_MODEL=base.en` under
`[Service]`, then run `systemctl --user daemon-reload` and restart it.

## Troubleshooting

Start the playground and open <http://127.0.0.1:8765>:

```bash
.venv/bin/python dictation/playground.py
```

It shows key presses, whether the shortcut started dictation, the microphone in
use and its live level, and has a text box to dictate into.

| Problem | Try |
| --- | --- |
| Nothing is heard | Check the level in the playground and choose another microphone. |
| "Badly distorted" | Lower the input volume in the playground. Built-in microphones can overload at 100%. |
| "Copied, press Shift+Insert to paste" | Dictation cannot use `/dev/uinput`. See step 2. |
| "Failed" and a model name or cache message | Download the model, as in step 1. |
| The shortcut does nothing | Run its command in a terminal to see the error. |
