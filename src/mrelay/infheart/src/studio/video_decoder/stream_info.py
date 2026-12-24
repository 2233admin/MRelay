"""Probe a local video container with Blender's FFmpeg libraries."""

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

from .ffmpeg_defs import AVFormatContext, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO
from .ffmpeg_libs import FFmpegLibs


@dataclass(frozen=True)
class VideoStreamInfo:
    video_codec: str
    audio_codecs: tuple[str, ...]
    average_fps: float


def read_video_stream_info(path: Path) -> VideoStreamInfo:
    libs = FFmpegLibs()
    open_input = libs.avformat.avformat_open_input
    open_input.argtypes = [ctypes.POINTER(ctypes.POINTER(AVFormatContext)), ctypes.c_char_p,
                           ctypes.c_void_p, ctypes.c_void_p]
    open_input.restype = ctypes.c_int
    find_streams = libs.avformat.avformat_find_stream_info
    find_streams.argtypes = [ctypes.POINTER(AVFormatContext), ctypes.c_void_p]
    find_streams.restype = ctypes.c_int
    close_input = libs.avformat.avformat_close_input
    close_input.argtypes = [ctypes.c_void_p]
    close_input.restype = None
    codec_name = libs.avcodec.avcodec_get_name
    codec_name.argtypes = [ctypes.c_int]
    codec_name.restype = ctypes.c_char_p

    context = ctypes.POINTER(AVFormatContext)()
    if open_input(ctypes.byref(context), os.fsencode(path), None, None) < 0:
        raise ValueError("Unable to open video")
    try:
        if find_streams(context, None) < 0:
            raise ValueError("Unable to read video streams")
        video_codec = ""
        average_fps = 0.0
        audio_codecs: list[str] = []
        for index in range(context.contents.nb_streams):
            stream = context.contents.streams[index].contents
            codec = stream.codecpar.contents
            if codec.codec_type == AVMEDIA_TYPE_VIDEO and not video_codec:
                video_codec = codec_name(codec.codec_id).decode("ascii")
                rate = stream.avg_frame_rate
                average_fps = rate.num / rate.den if rate.den else 0.0
            elif codec.codec_type == AVMEDIA_TYPE_AUDIO:
                audio_codecs.append(codec_name(codec.codec_id).decode("ascii"))
        return VideoStreamInfo(video_codec, tuple(audio_codecs), average_fps)
    finally:
        close_input(ctypes.byref(context))
