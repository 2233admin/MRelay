# SPDX-License-Identifier: GPL-3.0-only
import colorsys

def palette(labels):
    uniq = sorted(set(labels))
    if not uniq:
        return {}
    golden = 0.61803398875
    result = {}
    for i, lab in enumerate(uniq):
        hue = (i * golden) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.5, 0.95)
        result[lab] = (r, g, b, 1.0)
    return result
