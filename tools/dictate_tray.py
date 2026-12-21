#!/usr/bin/python3
"""
Tray icon for dictate.py: start or stop dictation and choose the microphone.

Runs on the system Python, which has GTK, and starts dictate.py with the project
virtualenv. Middle-clicking the icon also starts or stops dictation. Choosing a
microphone changes the system default, so the keyboard shortcut uses it too.
"""

import ctypes
import subprocess
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk

import dictate

TOOLS = Path(__file__).resolve().parent
COMMAND = [str(TOOLS.parent / ".venv/bin/python"), str(TOOLS / "dictate.py")]
IDLE_ICON, ACTIVE_ICON = b"audio-input-microphone-symbolic", b"media-record-symbolic"


class Indicator:
    """
    Minimal ctypes wrapper, because the library is commonly installed without its Python binding.
    """

    def __init__(self):
        self.lib = ctypes.CDLL("libayatana-appindicator3.so.1")
        self.lib.app_indicator_new.restype = ctypes.c_void_p
        self.pointer = ctypes.c_void_p(self.lib.app_indicator_new(b"realtimestt-dictate", IDLE_ICON, 0))
        self.lib.app_indicator_set_title(self.pointer, b"Dictation")
        self.lib.app_indicator_set_status(self.pointer, 1)  # active, so visible

    def set_icon(self, name, description):
        """
        Changes the icon and its accessible description.
        """
        self.lib.app_indicator_set_icon_full(self.pointer, name, description)

    def set_menu(self, menu, middle_click_item):
        """
        Attaches a GTK menu; hash() of a PyGObject is its C pointer.
        """
        self.lib.app_indicator_set_menu(self.pointer, ctypes.c_void_p(hash(menu)))
        self.lib.app_indicator_set_secondary_activate_target(
            self.pointer, ctypes.c_void_p(hash(middle_click_item))
        )


class Tray:
    """
    Keeps the icon and menu in step with dictation and the available microphones.
    """

    def __init__(self):
        self.indicator = Indicator()
        self.process = None
        self.sources = None
        self.active = None
        self.refresh_sources()
        self.refresh_state()
        GLib.timeout_add(300, self.refresh_state)
        GLib.timeout_add_seconds(3, self.refresh_sources)

    def toggle(self, _item):
        """
        Starts dictation, or finishes the one already running.
        """
        self.process = subprocess.Popen(COMMAND)

    def choose(self, item, name):
        """
        Makes a microphone the default.
        """
        if item.get_active():
            subprocess.run(["pactl", "set-default-source", name], check=False)

    def refresh_state(self):
        """
        Shows whether dictation is running, however it was started.
        """
        if self.process:
            self.process.poll()  # reap it once finished
        active = dictate.dictating()
        if active != self.active:
            self.active = active
            self.indicator.set_icon(*((ACTIVE_ICON, b"Dictating") if active else (IDLE_ICON, b"Dictation idle")))
            self.toggle_item.set_label("Stop dictation" if active else "Start dictation")
        return True

    def refresh_sources(self):
        """
        Rebuilds the menu when microphones or the default change.
        """
        try:
            sources = [(s["name"], s["label"], s["default"]) for s in dictate.list_sources()]
        except (OSError, ValueError, subprocess.CalledProcessError):
            sources = []  # the sound server may still be starting
        if sources != self.sources:
            self.sources = sources
            self.build_menu()
        return True

    def build_menu(self):
        """
        Builds the menu for the current microphones.
        """
        self.menu = Gtk.Menu()
        self.toggle_item = Gtk.MenuItem(label="Stop dictation" if self.active else "Start dictation")
        self.toggle_item.connect("activate", self.toggle)
        heading = Gtk.MenuItem(label="Microphone" if self.sources else "No microphone found", sensitive=False)
        items, group = [self.toggle_item, Gtk.SeparatorMenuItem(), heading], None
        for name, label, default in self.sources:
            group = Gtk.RadioMenuItem(label=label, group=group)
            group.set_active(default)
            items.append(group)
        for item, (name, _label, _default) in zip(items[3:], self.sources):
            item.connect("toggled", self.choose, name)  # after set_active, so building changes nothing
        leave = Gtk.MenuItem(label="Quit")
        leave.connect("activate", lambda _item: Gtk.main_quit())
        for item in [*items, Gtk.SeparatorMenuItem(), leave]:
            self.menu.append(item)
        self.menu.show_all()
        self.indicator.set_menu(self.menu, self.toggle_item)


if __name__ == "__main__":
    tray = Tray()
    Gtk.main()
