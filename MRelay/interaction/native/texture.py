# SPDX-License-Identifier: GPL-3.0-only
# InfHeartOS/src/studio/gui/texture.py
class TexturePool:
    TEXTURE_ID_MAP = {}
    _texture_source_sizes = {}

    @classmethod
    def push_tex(cls, tex):
        cls.TEXTURE_ID_MAP[id(tex)] = tex
        return id(tex)

    @classmethod
    def pop_tex(cls, tex_id):
        cls.TEXTURE_ID_MAP.pop(tex_id, None)
        cls._texture_source_sizes.pop(tex_id, None)

