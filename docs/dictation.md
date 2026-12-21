# Desktop dictation (Linux)

`tools/dictate.py` types what you say at the text cursor in any app. Run it once
to start and again to stop; each phrase is pasted when you pause. It uses
faster-whisper `small.en` on the CPU and was written for GNOME on Wayland.

| File | Purpose |
| --- | --- |
| `tools/dictate.py` | The dictation command. Bind it to a keyboard shortcut. |
| `tools/dictate_tray.py` | Tray icon to start or stop dictation and choose the microphone. |
| `tools/dictate_playground.py` | Local web page (<http://127.0.0.1:8765>) for testing microphones and the shortcut. |

## Requirements

- The project `.venv` with faster-whisper, and `parecord`, `pactl`, `xclip` and `notify-send`.
- Write access to `/dev/uinput` for pasting. Without it, text is only copied to the clipboard.
- The model in the Hugging Face cache. To download it, run once with `HF_HUB_OFFLINE=0`.
- For the tray: system Python with GTK 3 (`python3-gi`) and `libayatana-appindicator3-1`.

`DICTATE_MODEL` and `DICTATE_LANGUAGE` override the defaults `small.en` and `en`.

## Keyboard shortcut

In GNOME Settings, Keyboard, Custom Shortcuts, add this command with full paths:

```
/path/to/RealtimeSTT/.venv/bin/python /path/to/RealtimeSTT/tools/dictate.py
```

## Start the tray icon at login

Save as `~/.config/systemd/user/realtimestt-dictate.service`:

```ini
[Unit]
Description=RealtimeSTT dictation tray icon
PartOf=graphical-session.target
After=graphical-session.target

[Service]
ExecStart=/usr/bin/python3 /path/to/RealtimeSTT/tools/dictate_tray.py
Restart=on-failure
RestartSec=3

[Install]
WantedBy=graphical-session.target
```

Then run `systemctl --user daemon-reload` and
`systemctl --user enable --now realtimestt-dictate`.
