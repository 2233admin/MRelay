"""`oiio` for the Studio: OpenImageIO where Blender ships it, else the part the Studio uses, on Blender's own imbuf.

The Blender application has OpenImageIO; the bpy module from PyPI does not. Only what the Studio calls is here: one
flat picture with up to four channels, top row first. Metadata is dropped and orientation is always upright."""

from types import SimpleNamespace

import numpy as np

from ..vision import photo

UINT8, UINT16, FLOAT = "uint8", "uint16", "float"
_TYPES = {UINT8: np.uint8, UINT16: np.uint16, FLOAT: np.float32}
_errors = []


def _as(pixels, kind):
    to = _TYPES[kind]
    if pixels.dtype == to:
        return pixels
    if pixels.dtype in (np.uint8, np.uint16):  # whole numbers stand for shares of the largest one
        pixels = pixels.astype(np.float32) / np.iinfo(pixels.dtype).max
    if kind == FLOAT:
        return pixels.astype(to)
    return (np.clip(pixels, 0, 1) * float(np.iinfo(to).max) + 0.5).astype(to)


class ImageSpec:
    deep = False
    alpha_channel = -1

    def __init__(self, width=0, height=0, nchannels=0, format=UINT8):
        self.width, self.height, self.nchannels, self.format = width, height, nchannels, format
        self.full_width, self.full_height = width, height
        self.alpha_channel = 3 if nchannels == 4 else -1
        self.channelnames = tuple("RGBA"[:nchannels])
        self.extra = {}

    def attribute(self, name, value, *_):
        self.extra[name] = value

    def getattribute(self, name, *_):
        return self.extra.get(name)

    def get_int_attribute(self, name, default=0):
        return int(self.extra.get(name, default))

    def get_string_attribute(self, name, default=""):
        return str(self.extra.get(name, default))


class ROI:
    def __init__(self, xbegin=0, xend=0, ybegin=0, yend=0, zbegin=0, zend=1, chbegin=0, chend=4):
        self.xbegin, self.xend, self.ybegin, self.yend = xbegin, xend, ybegin, yend
        self.chbegin, self.chend = chbegin, chend
        self.width, self.height = xend - xbegin, yend - ybegin


class ImageBuf:
    nsubimages = 1

    def __init__(self, source=None, *_):
        self._pixels, self._error, self._spec = None, "", ImageSpec()
        if isinstance(source, ImageSpec):
            shape = (source.height, source.width, source.nchannels)
            self._put(np.zeros(shape, _TYPES[source.format]))
        elif isinstance(source, np.ndarray):
            self._put(source.copy() if source.ndim == 3 else source[..., None].copy())
        elif source is not None:
            self._load(str(source))

    def _put(self, pixels):
        if pixels.dtype != np.uint8:
            pixels = _as(pixels, FLOAT)
        kind = UINT8 if pixels.dtype == np.uint8 else FLOAT
        extra = self._spec.extra
        self._pixels = pixels
        self._spec = ImageSpec(pixels.shape[1], pixels.shape[0], pixels.shape[2], kind)
        self._spec.extra = extra

    def _load(self, path):
        import imbuf

        self.name = path
        try:
            picture = imbuf.load(path)
        except (OSError, ValueError) as error:
            self._error = str(error)
            return
        if picture is None:
            self._error = f"cannot read {path}"
            return
        with picture.with_buffer() as view:
            pixels = np.array(view)[::-1]
        if picture.planes == 24 and pixels.shape[2] == 4:  # Blender always keeps four channels
            pixels = pixels[..., :3]
        picture.free()
        self._put(pixels.copy())

    initialized = property(lambda self: self._pixels is not None)
    has_error = property(lambda self: bool(self._error))
    nchannels = property(lambda self: self._spec.nchannels)
    roi = property(lambda self: ROI(0, self._spec.width, 0, self._spec.height, 0, 1, 0, self._spec.nchannels))

    def geterror(self, *_):
        error, self._error = self._error, ""
        return error

    def spec(self):
        return self._spec

    specmod = spec

    def read(self, *_, **__):
        return self.initialized

    def get_pixels(self, format=FLOAT, roi=None):
        if self._pixels is None:
            return None
        part = self._pixels
        if roi is not None and roi.width:
            part = part[roi.ybegin : roi.yend, roi.xbegin : roi.xend, roi.chbegin : roi.chend]
        return _as(part, format).copy()

    def set_pixels(self, _roi, pixels):
        shape = self._pixels.shape
        self._pixels = _as(np.asarray(pixels).reshape(shape), self._spec.format).copy()
        return True

    def set_write_format(self, _format):
        """The kind of file decides it."""

    def write(self, path, dtype=None, fileformat=None):
        import imbuf

        end = (fileformat or str(path).rsplit(".", 1)[-1]).lower().lstrip(".")
        if dtype == UINT16 and end == "png":  # imbuf only writes eight bits
            try:
                with open(path, "wb") as file:
                    file.write(photo.encode_png(_as(self._pixels, FLOAT), bits=16))
            except OSError as error:
                self._error = str(error)
                _errors.append(self._error)
                return False
            return True
        ends = {"jpg": "JPEG", "jpeg": "JPEG", "exr": "OPEN_EXR", "tif": "TIFF", "tiff": "TIFF", "hdr": "HDR"}
        deep = end in ("exr", "hdr")
        pixels = _as(
            self._pixels, FLOAT if deep else UINT8
        )  # what the kind of file holds, whatever was asked
        full = np.full((*pixels.shape[:2], 4), 1 if deep else 255, pixels.dtype)
        full[..., :3] = pixels[..., :3] if pixels.shape[2] >= 3 else pixels[..., :1]
        if pixels.shape[2] in (2, 4):
            full[..., 3] = pixels[..., -1]
        try:
            planes = 32 if pixels.shape[2] in (2, 4) else 24
            size = (full.shape[1], full.shape[0])
            made = imbuf.new(size, planes=planes, buffer_type="FLOAT" if deep else "BYTE")
            with made.with_buffer(write=True) as view:
                np.asarray(view)[:] = full[::-1]
            made.file_type = ends.get(end, end.upper())
            compression = str(self._spec.extra.get("Compression", ""))
            if compression.startswith("jpeg:"):
                made.quality = int(compression[5:])
            imbuf.write(made, filepath=str(path))
        except (OSError, ValueError, TypeError) as error:
            self._error = str(error)
            _errors.append(self._error)
            return False
        return True


def _shares(size, new):
    """How much every old row counts in every new one: the mean of what it covers, or between the two nearest."""
    scale = size / new
    middle = (np.arange(new) + 0.5) * scale - 0.5
    reach = max(scale, 1)
    share = np.maximum(1 - np.abs(np.arange(size)[None] - middle[:, None]) / reach, 0)
    return (share / share.sum(1, keepdims=True)).astype(np.float32)


class ImageBufAlgo:
    @staticmethod
    def resize(first, second=None, filtername="", roi=None, nthreads=0):
        """`resize(new, old)` fills new and says whether it went well; `resize(old, roi=...)` returns a new one."""
        old = first if second is None else second
        if not old.initialized:
            return False if second is not None else ImageBuf()
        wide, tall = (roi.width, roi.height) if roi is not None else (first.spec().width, first.spec().height)
        pixels = _as(old._pixels, FLOAT)
        pixels = np.einsum("ij,jkc->ikc", _shares(pixels.shape[0], tall), pixels, optimize=True)
        pixels = np.einsum("ij,kjc->kic", _shares(pixels.shape[1], wide), pixels, optimize=True)
        out = ImageBuf() if second is None else first
        out._put(_as(pixels, old._spec.format if second is None else first._spec.format))
        return out if second is None else True

    @staticmethod
    def reorient(new, old=None):
        if old is None:
            return new
        new._put(old._pixels.copy())
        return True

    @staticmethod
    def channels(old, order, *_):
        out = ImageBuf()
        out._put(old._pixels[..., [int(c) for c in order]].copy())
        return out

    @staticmethod
    def contrast_remap(old, black=0.0, white=1.0, low=0.0, high=1.0, *_):
        out = ImageBuf()
        out._put((_as(old._pixels, FLOAT) - black) / ((white - black) or 1e-6) * (high - low) + low)
        return out

    @staticmethod
    def clamp(old, low=0.0, high=1.0, *_):
        out = ImageBuf()
        out._put(np.clip(_as(old._pixels, FLOAT), low, high))
        return out

    @staticmethod
    def computePixelStats(buffer):  # noqa: N802
        flat = _as(buffer._pixels, FLOAT).reshape(-1, buffer.nchannels)
        told = {"min": flat.min(0), "max": flat.max(0), "avg": flat.mean(0), "stddev": flat.std(0)}
        return SimpleNamespace(**{k: tuple(float(x) for x in v) for k, v in told.items()})


class ImageInput:
    def __init__(self, buffer):
        self._buffer = buffer

    @classmethod
    def open(cls, path, *_):
        buffer = ImageBuf(str(path))
        if not buffer.initialized:
            _errors.append(buffer.geterror())
            return None
        return cls(buffer)

    def spec(self, *_):
        return self._buffer.spec()

    def read_image(self, *told, format=FLOAT):
        """`([subimage, miplevel,] [chbegin, chend,] [format])`, as OpenImageIO takes them."""
        if told and isinstance(told[-1], str):
            *told, format = told
        pixels = self._buffer.get_pixels(format)
        return pixels[..., told[-2] : told[-1]] if len(told) > 1 else pixels

    def geterror(self, *_):
        return ""

    def close(self):
        return True


class ImageOutput:
    @classmethod
    def create(cls, _path):
        return cls()

    def open(self, path, spec, *_):
        self._path, self._buffer = path, ImageBuf(spec)
        self._buffer._spec.extra = dict(spec.extra)
        return True

    def write_image(self, pixels):
        self._buffer.set_pixels(None, pixels)
        return self._buffer.write(self._path)

    def geterror(self, *_):
        return self._buffer.geterror()

    def close(self):
        return True


def TypeDesc(kind):  # noqa: N802
    return kind


def geterror(*_):
    return _errors.pop() if _errors else ""


_own = SimpleNamespace(**{k: v for k, v in list(globals().items()) if not k.startswith("_")})
try:
    import OpenImageIO as oiio
except ImportError:
    oiio = _own
