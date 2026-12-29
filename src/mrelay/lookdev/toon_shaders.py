# SPDX-License-Identifier: GPL-3.0-only
"""Parts of the toon core written as shader code; shader_nodes draws them. What each does was learnt from
the character shading of Arknights: Endfield, the code and values are our own.
"""

COMMON = """
const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
float light(vec3 c) { return dot(c, LUMA); }
float most(vec3 c) { return max(c.x, max(c.y, c.z)); }
float least(vec3 c) { return min(c.x, min(c.y, c.z)); }
vec3 rich(vec3 c, float amount) { return max(mix(vec3(light(c)), c, amount), vec3(0.0)); }
"""

# Greys take the colour of the shade, strong colours keep their hue and get deeper: red cloth turns wine red,
# not grey. A table, if there is one, says it for every colour.
SHADE = (
    COMMON
    + """
void main(vec3 base, vec3 raw, vec3 tint, float keep, vec3 table, float use, out vec3 shade, out vec3 deep)
{
    float pure = (most(base) - least(base)) / max(most(base), 0.001);
    vec3 own = rich(base * light(tint) * 1.08, 1.35);
    shade = mix(base * tint, own, keep * smoothstep(0.1, 0.55, pure));
    vec3 asked = base * clamp(table / max(raw, vec3(0.004)), 0.0, 4.0);
    shade = mix(shade, asked, use);
    deep = mix(shade * tint, rich(shade * 0.62, 1.2), max(keep, use));
}
"""
)

# The picture says which hue the edge of the light has. Its grey stretches change nothing, and the brightness
# stays what it was, so a red band warms skin without a dark ring. The gain lifts what is lit, less the
# brighter it is, so skin glows and never burns out.
BAND = (
    COMMON
    + """
void main(sampler2D ramp, float use, float alpha, float at, float gate, float lit, vec3 lit_color,
          vec3 shade, float gain, out vec3 color, out float reached)
{
    vec4 band = texture(ramp, vec2(clamp(at, 0.002, 0.998), 0.5));
    reached = mix(lit, band.a * gate, use * alpha);
    lit_color *= gain / (1.0 + (gain - 1.0) * most(lit_color));
    vec3 plain = mix(shade, lit_color, reached);
    vec3 tinted = plain * mix(vec3(1.0), band.rgb, (most(band.rgb) - least(band.rgb)) * use);
    color = tinted * clamp(light(plain) / max(light(tinted), 0.001), 0.0, 1.5);
}
"""
)

# Kajiya and Kay's strands with two lobes. The first is pale and dies away towards the outline of the head,
# the second is coloured, lies nearer to the roots and shows only where the first does not. Fine dark lines
# run through the band between them, as if drawn with a pen.
HAIR = """
float lobe(float lean, float width) { return exp(-lean * lean / (width * width)); }

void main(vec3 normal, vec3 strand, vec3 halfway, vec3 view, vec3 up, float streak, float bars,
          float width, float shift, float shift2, float fade, float gap, float lines,
          sampler2D ramp, float use, vec3 pale, vec3 base, vec3 tint, vec3 tint2,
          out vec3 shine, out float dark)
{
    float lean = dot(strand, halfway) + streak;
    vec3 out_flat = normalize(normal - up * dot(normal, up));
    vec3 eye_flat = normalize(view - up * dot(view, up));
    float ahead = max(dot(out_flat, eye_flat), 0.0);
    float first = lobe(lean + shift, width) * mix(1.0, ahead * ahead, fade);
    float second = lobe(lean + shift2, width) * (1.0 - gap * first) * mix(1.0, ahead, fade);
    vec3 color = mix(pale * tint * 0.5, texture(ramp, vec2(first, ahead)).rgb, use);
    shine = color * first + base * tint2 * (0.6 * second);
    dark = lines * bars * lobe(lean + (shift + shift2) * 0.5, width * 2.0) * (1.0 - first);
}
"""

# A table of colours laid out as a strip: blue picks the square, red runs across it, green up.
TABLE = """
vec3 coded(vec3 c)
{
    vec3 low = c * 12.92, high = 1.055 * pow(max(c, vec3(0.0)), vec3(0.4167)) - 0.055;
    return clamp(mix(low, high, step(vec3(0.0031308), c)), 0.0, 1.0);
}
void main(vec3 color, vec3 row0, vec3 row1, vec3 row2,
          sampler2D table, float n, float upward, out vec3 result)
{
    vec3 c = coded(vec3(dot(row0, color), dot(row1, color), dot(row2, color)));
    float slice = c.b * (n - 1.0), low = floor(slice);
    float across = (c.r * (n - 1.0) + 0.5) / n;
    float high = (c.g * (n - 1.0) + 0.5) / n;
    if (upward < 0.5) high = 1.0 - high;
    vec3 a = texture(table, vec2((low + across) / n, high)).rgb;
    vec3 b = texture(table, vec2((min(low + 1.0, n - 1.0) + across) / n, high)).rgb;
    result = mix(a, b, slice - low);
}
"""
