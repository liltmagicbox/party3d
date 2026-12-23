"""Window and input (glfw). Backend-neutral: the same window can later hold
a Vulkan surface instead of a GL context.

The user owns the loop::

    win = gpux.Window(1280, 720, "demo")
    dev = gpux.Device(win)
    while not win.should_close:
        inp = win.poll()          # input snapshot for this frame
        ...                       # update NumPy state, record passes
        win.present()
"""

from __future__ import annotations

from dataclasses import dataclass, field

import glfw

_glfw_ready = False


def _ensure_glfw() -> None:
    global _glfw_ready
    if not _glfw_ready:
        if not glfw.init():
            raise RuntimeError(
                "glfw could not start. On a Linux machine without a display, "
                "run under `xvfb-run -a python ...`."
            )
        _glfw_ready = True


@dataclass
class Input:
    """One frame's input. Plain data, safe to keep or compare."""

    keys_down: set[str] = field(default_factory=set)
    keys_pressed: set[str] = field(default_factory=set)  # went down this frame
    mouse: tuple[float, float] = (0.0, 0.0)  # pixels, top-left origin
    mouse_delta: tuple[float, float] = (0.0, 0.0)
    buttons_down: set[int] = field(default_factory=set)  # 0 left, 1 right, 2 middle
    scroll: float = 0.0
    dt: float = 0.0  # seconds since the previous poll

    def key(self, name: str) -> bool:
        return name.lower() in self.keys_down


def _key_name(key: int) -> str | None:
    special = {
        glfw.KEY_SPACE: "space", glfw.KEY_ESCAPE: "escape", glfw.KEY_ENTER: "enter",
        glfw.KEY_LEFT_SHIFT: "shift", glfw.KEY_RIGHT_SHIFT: "shift",
        glfw.KEY_LEFT_CONTROL: "ctrl", glfw.KEY_RIGHT_CONTROL: "ctrl",
        glfw.KEY_UP: "up", glfw.KEY_DOWN: "down", glfw.KEY_LEFT: "left", glfw.KEY_RIGHT: "right",
        glfw.KEY_TAB: "tab",
    }
    if key in special:
        return special[key]
    if glfw.KEY_A <= key <= glfw.KEY_Z:
        return chr(ord("a") + key - glfw.KEY_A)
    if glfw.KEY_0 <= key <= glfw.KEY_9:
        return chr(ord("0") + key - glfw.KEY_0)
    return None


class Window:
    def __init__(self, width: int = 1280, height: int = 720, title: str = "gpux",
                 vsync: bool = True, visible: bool = True, resizable: bool = True):
        _ensure_glfw()
        glfw.default_window_hints()
        glfw.window_hint(glfw.VISIBLE, visible)
        glfw.window_hint(glfw.RESIZABLE, resizable)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 5)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.DEPTH_BITS, 24)
        glfw.window_hint(glfw.SRGB_CAPABLE, True)
        self._handle = glfw.create_window(width, height, title, None, None)
        if not self._handle:
            raise RuntimeError("Could not create a window with an OpenGL 4.5 core context.")
        glfw.make_context_current(self._handle)
        glfw.swap_interval(1 if vsync else 0)

        self._keys: set[str] = set()
        self._pressed: set[str] = set()
        self._buttons: set[int] = set()
        self._scroll = 0.0
        self._last_mouse = glfw.get_cursor_pos(self._handle)
        self._last_time = glfw.get_time()
        glfw.set_key_callback(self._handle, self._on_key)
        glfw.set_mouse_button_callback(self._handle, self._on_button)
        glfw.set_scroll_callback(self._handle, self._on_scroll)

    # glfw callbacks only collect events; poll() turns them into a snapshot.
    def _on_key(self, _w, key, _sc, action, _mods):
        name = _key_name(key)
        if name is None:
            return
        if action == glfw.PRESS:
            self._keys.add(name)
            self._pressed.add(name)
        elif action == glfw.RELEASE:
            self._keys.discard(name)

    def _on_button(self, _w, button, action, _mods):
        if action == glfw.PRESS:
            self._buttons.add(button)
        elif action == glfw.RELEASE:
            self._buttons.discard(button)

    def _on_scroll(self, _w, _dx, dy):
        self._scroll += dy

    def poll(self) -> Input:
        self._pressed = set()
        self._scroll = 0.0
        glfw.poll_events()
        mouse = glfw.get_cursor_pos(self._handle)
        now = glfw.get_time()
        inp = Input(
            keys_down=set(self._keys),
            keys_pressed=set(self._pressed),
            mouse=mouse,
            mouse_delta=(mouse[0] - self._last_mouse[0], mouse[1] - self._last_mouse[1]),
            buttons_down=set(self._buttons),
            scroll=self._scroll,
            dt=now - self._last_time,
        )
        self._last_mouse = mouse
        self._last_time = now
        return inp

    @property
    def should_close(self) -> bool:
        return bool(glfw.window_should_close(self._handle))

    def close(self) -> None:
        glfw.set_window_should_close(self._handle, True)

    @property
    def size(self) -> tuple[int, int]:
        """Framebuffer size in pixels (can differ from window size on HiDPI)."""
        return glfw.get_framebuffer_size(self._handle)

    def present(self) -> None:
        glfw.swap_buffers(self._handle)

    def make_current(self) -> None:
        glfw.make_context_current(self._handle)

    def destroy(self) -> None:
        if self._handle:
            glfw.destroy_window(self._handle)
            self._handle = None
