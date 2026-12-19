"""A simple window for pictures.

The project uses the OpenCV version without windows, because servers and Docker have no screen.
Python brings its own window library, ``tkinter``, which is enough here.
"""

import tkinter

import numpy as np
from PIL import Image, ImageTk


class Window:
    """Shows one picture at a time and remembers the last key."""

    def __init__(self, title: str) -> None:
        """Open the window."""
        self.root = tkinter.Tk()
        self.root.title(title)
        self.root.resizable(False, False)
        self.label = tkinter.Label(self.root, borderwidth=0)
        self.label.pack()
        self.is_open = True
        self._key = ""
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Key>", self._remember)

    def _remember(self, event: tkinter.Event) -> None:
        self._key = event.keysym.lower()

    def show(self, picture: np.ndarray) -> None:
        """Replace the picture (RGB) and handle clicks and keys. Escape closes the window."""
        if not self.is_open:
            return
        self.photo = ImageTk.PhotoImage(Image.fromarray(picture))  # tkinter keeps no copy itself
        self.label.configure(image=self.photo)
        self.refresh()

    def refresh(self) -> None:
        """Handle clicks and keys. Call this often, or the window freezes."""
        if self.is_open:
            self.root.update()
            if self._key == "escape":
                self.close()

    def take_key(self) -> str:
        """Return the last key once, for example "space", or an empty text."""
        key, self._key = self._key, ""
        return key

    def close(self) -> None:
        """Close the window."""
        if self.is_open:
            self.is_open = False
            self.root.destroy()
