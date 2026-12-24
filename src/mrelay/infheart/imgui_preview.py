"""Draw the Studio on Linux with official slimgui, to look at the interface and take screenshots.

Windows and macOS use the original's own slimgui build and never import this module. Here the calls that
build added are drawn with the closest official one; text callbacks and multi-selection stay inert.
"""


import numpy as np


class _Memory:
    """Lets numpy read slimgui's buffers in place."""

    def __init__(self, pointer, shape, dtype):
        self.__array_interface__ = {"version": 3, "data": (pointer, False), "shape": shape, "typestr": dtype}


def _render_data_merged(self):
    """positions, uvs, colors, indices and (texture, clip, first index, count, callback, userdata) per command."""
    vertices = np.zeros((0, 5), "<f4")
    if self.vtx_buffer_size:
        vertices = np.array(_Memory(self.vtx_buffer_data, (self.vtx_buffer_size, 5), "<f4"))
    indices = np.zeros(0, "<i4")
    if self.idx_buffer_size:
        width = "<u4" if self._index_size == 4 else "<u2"
        indices = np.array(_Memory(self.idx_buffer_data, (self.idx_buffer_size,), width)).astype("<i4")
    commands = []
    for command in self.commands:
        first, count = command.idx_offset, command.elem_count
        if not count:
            continue
        indices[first:first + count] += command.vtx_offset
        commands.append((command.tex_ref.get_tex_id(), tuple(command.clip_rect), first, count, None, None))
    colors = vertices[:, 4].copy().view("u1").reshape(-1, 4)
    return vertices[:, :2].copy(), vertices[:, 2:4].copy(), colors, indices, commands


class _Inert:
    def __init__(self, *_a, **_k):
        pass

    def __getattr__(self, _name):
        return 0

    def __call__(self, *_a, **_k):
        return None


class ListClipper:
    """Steps through every item once: nothing is skipped, which is right for short lists."""

    def __init__(self):
        self.items_count, self.display_start, self.display_end, self._done = 0, 0, 0, True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def begin(self, items_count, items_height=-1.0):
        self.items_count, self.display_start, self.display_end, self._done = items_count, 0, items_count, False

    def step(self):
        done, self._done = self._done, True
        return not done and self.items_count > 0

    def end(self):
        self._done = True

    def include_item_by_index(self, _index):
        pass

    def include_items_by_index(self, _begin, _end):
        pass

    def seek_cursor_for_item(self, _index):
        pass


def _writable(cls, *names):
    """Attributes the official class lacks, kept outside its instances (they take no new attributes)."""
    for name in names:
        if hasattr(cls, name):
            continue
        store = {}
        setattr(cls, name, property(lambda _self, s=store: s.get(0), lambda _self, value, s=store: s.update({0: value})))


def _without(imgui, name, *dropped, callback_at=None):
    """The official call, minus arguments only the original build knows."""
    official = getattr(imgui, name)

    def call(*args, **kwargs):
        for key in dropped:
            kwargs.pop(key, None)
        return official(*(args if callback_at is None else args[:callback_at]), **kwargs)

    setattr(imgui, name, call)


def _multi_color_rounded(self, p_min, p_max, a, b, c, d, rounding=0.0, flags=None):
    self.add_rect_filled_multi_color(p_min, p_max, a, b, c, d)


def install(imgui):
    _writable(imgui.PlatformIO, "platform_get_clipboard_text_fn", "platform_set_clipboard_text_fn",
              "platform_set_ime_data_fn")
    imgui.ListClipper = ListClipper
    from slimgui import slimgui_ext

    raw, draw = slimgui_ext.imgui.DrawList, imgui.DrawList
    raw._index_size = imgui.INDEX_SIZE
    raw.get_render_data_merged = _render_data_merged
    for cls in {raw, draw}:
        cls.add_callback = lambda *a, **k: None  # shader effects need the original build
    if not hasattr(draw, "add_rect_filled_multi_color_rounded"):
        draw.add_rect_filled_multi_color_rounded = _multi_color_rounded
    for name, at in (("input_text", 3), ("input_text_multiline", 4), ("input_text_with_hint", 4)):
        _without(imgui, name, "callback", callback_at=at)

    def missing(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (_Inert,), {}) if name[:1].isupper() else (lambda *a, **k: None)

    imgui.__getattr__ = missing
