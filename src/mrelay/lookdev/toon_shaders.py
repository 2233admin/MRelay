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
# stays what it was, so a red band warms skin without a dark ring. The gain lifts what is lit and
# eases off above white, so skin glows and pale cloth does not burn out.
BAND = (
    COMMON
    + """
void main(sampler2D ramp, float use, float alpha, float at, float gate, float cast, float lit,
          vec3 lit_color, vec3 shade, float gain, out vec3 color, out float reached)
{
    vec4 band = texture(ramp, vec2(clamp(at, 0.002, 0.998), 0.5));
    reached = mix(lit, band.a * gate, use * alpha);
    float before = most(lit_color), after = before * gain, knee = max(0.8, before);
    float held = knee + 0.7 * (1.0 - exp(-max(after - knee, 0.0) / 0.7));
    lit_color *= mix(after, held, step(knee, after)) / max(before, 0.001);
    vec3 plain = mix(shade, lit_color, reached);
    // The hue belongs to the turn of the light. Where something stands in the way there is only the shade.
    vec3 tinted = plain * mix(vec3(1.0), band.rgb, (most(band.rgb) - least(band.rgb)) * use * cast);
    color = tinted * clamp(light(plain) / max(light(tinted), 0.001), 0.0, 1.5);
}
"""
)

# Shade is not flat. A soft light goes along with the camera, a little to its side and at least 32 degrees up:
# what it reaches keeps the colour of the cloth or skin, only what turns away from it takes the shade colour.
# Without it a figure against the light is all shade colour. Angles as in Character Material Bridge.
FORM = (
    COMMON
    + """
void main(vec3 base, vec3 normal, vec3 view, sampler2D ramp, float alpha, float open,
          out vec3 color, out float amount)
{
    vec3 flat_view = normalize(vec3(view.x, view.y, 0.0) + vec3(0.0, 0.00001, 0.0));
    vec3 ahead = flat_view * 0.9848 + vec3(-flat_view.y, flat_view.x, 0.0) * 0.1736;
    float up = max(view.z, 0.53);
    vec3 toward = ahead * sqrt(max(1.0 - up * up, 0.0)) + vec3(0.0, 0.0, up);
    float at = clamp(dot(normal, toward) * 0.5 + 0.5, 0.002, 0.998);
    float drawn = texture(ramp, vec2(at, 0.5)).a;
    amount = mix(smoothstep(0.5, 1.0, at), drawn, alpha) * open;
    color = rich(base, 1.2);
}
"""
)

# Shade in a film frame belongs to the shot and not only to the thing: it takes the colour of the air around.
WASH = (
    COMMON
    + """
vec3 main(vec3 shade, vec3 air, vec3 bounce, vec3 normal, float wash)
{
    // What looks up takes the sky, what looks sideways or down takes the light that comes off the ground.
    air = mix(bounce, air, smoothstep(-0.35, 0.85, normal.z));
    return mix(shade * air, air * (0.05 + 0.75 * light(shade)), wash);
}
"""
)

# A painted face: a point falls into shade once the light has gone further round than its grey says. Soft
# while the light stands at the side, and brighter all over while it stands in front.
FACE = """
float main(float painted, float ahead)
{
    float round = clamp(0.5 - 0.5 * ahead, 0.001, 0.999);
    float low = max(2.0 * round - 1.0, 0.0), high = min(2.0 * round, 1.0);
    return smoothstep(low, high, painted) + 0.5 * max(ahead, 0.0);
}
"""

PAIR = """
vec3 main(float x, float y)
{
    float a = x * 2.0 - 1.0, b = y * 2.0 - 1.0;
    return vec3(x, y, 0.5 + 0.5 * sqrt(max(1.0 - a * a - b * b, 0.0)));
}
"""

# Which way the strands run: down the head, or along the picture where locks are unwrapped along their length.
STRAND = """
vec3 main(vec3 normal, vec3 up, vec3 along, float by_uv)
{
    vec3 fall = normalize(up - normal * dot(up, normal));
    vec3 drawn = normalize(along - normal * dot(along, normal));
    return normalize(mix(fall, drawn, by_uv));
}
"""

# A film curve for the whole frame: dark parts sink, bright skin rolls off instead of burning out. The numbers
# were fitted to greys before and after the grade that comes with Character Material Bridge, exposure 0.15.
TONE = """
vec3 main(vec3 color, float amount)
{
    vec3 x = max(color, vec3(0.0));
    vec3 film = clamp(x * (x * 1.214 + 0.0816) / (x * (x + 0.2778) + 0.5253), 0.0, 1.0);
    film = mix(vec3(dot(film, vec3(0.2126, 0.7152, 0.0722))), film, 0.92);
    return mix(color, film, amount);
}
"""

# What polished metal mirrors in a photo studio: a dark floor, a pale sky, a big soft box and a strip of
# light. It turns with the camera, so metal reads as metal in an empty scene, in the shade, from every side.
STUDIO = """
float main(vec3 mirrored, vec3 view, vec3 normal, float rough)
{
    vec3 up = vec3(0.0, 0.0, 1.0);
    vec3 right = normalize(cross(up, view) + vec3(0.0001, 0.0, 0.0));
    vec3 ahead = cross(right, up);
    float x = dot(mirrored, right), y = dot(mirrored, ahead), z = mirrored.z;
    float soft = 0.05 + rough * 0.7;
    float sky = mix(0.06, 0.42, smoothstep(-soft, soft, z - 0.05)) + 0.2 * max(z, 0.0);
    vec3 lamp = vec3(-0.5, 0.55, 0.67);
    float box = smoothstep(0.8 - soft, 0.8 + soft * 0.4, dot(vec3(x, y, z), lamp));
    float strip = smoothstep(0.62 - soft, 0.68, x) * (1.0 - smoothstep(0.82, 0.88 + soft, x));
    return sky + box * mix(2.4, 0.7, rough) + strip * mix(0.9, 0.2, rough);
}
"""

# The colours heat leaves on steel and titanium: light from the top and the bottom of a clear skin of oxide,
# film nanometres thick, cancels at a wavelength that shifts with the angle.
FILM = """
vec3 main(float film, float facing)
{
    vec3 path = 4.8 * film * sqrt(1.0 - (1.0 - facing * facing) / 5.8) / vec3(650.0, 530.0, 450.0);
    vec3 color = 0.55 + 0.45 * cos(6.28318 * path);
    return mix(vec3(1.0), color, smoothstep(0.0, 20.0, film));
}
"""

# Kajiya and Kay's strands with two lobes. The first is pale and dies away towards the outline of the head,
# the second is coloured, lies nearer to the roots and shows only where the first does not. Fine dark lines
# run through a wide band round both, as if drawn with a pen, and make way where the shine is bright.
HAIR = """
float lobe(float lean, float width) { return exp(-lean * lean / (width * width)); }
float tilt(float along, float facing, float shift)
{
    return (along + shift * facing) * inversesqrt(1.0 + shift * shift);
}

void main(vec3 normal, vec3 strand, float mask, vec3 halfway, vec3 view, vec3 up, float streak, float bars,
          float width, float shift, float shift2, float fade, float gap, float lines,
          sampler2D ramp, float use, vec3 pale, vec3 base, vec3 tint, vec3 tint2,
          out vec3 shine, out float dark)
{
    float along = dot(strand, halfway) + streak, facing = dot(normal, halfway);
    vec3 out_flat = normalize(normal - up * dot(normal, up));
    vec3 eye_flat = normalize(view - up * dot(view, up));
    float ahead = mix(1.0, max(dot(out_flat, eye_flat), 0.0), fade);
    float first = lobe(tilt(along, facing, shift), width) * mask;
    vec3 band = texture(ramp, vec2(clamp(first, 0.002, 0.998), clamp(ahead * ahead, 0.002, 0.998))).rgb;
    vec3 color = mix(pale * tint * 0.5, band * tint, use) * first * ahead;
    float bright = max(color.x, max(color.y, color.z));
    first *= ahead;
    float hidden = gap * mix(first, min(bright * 4.0, 1.0), use);
    float second = lobe(tilt(along, facing, shift2), width) * mask * (1.0 - hidden) * ahead;
    shine = color + base * tint2 * (0.6 * second);
    float third = tilt(along, facing, -0.16 * step(0.001, lines));
    float wide = max(1.0 - third * third, 0.0);
    dark = lines * bars * mask * wide * wide * (1.0 - min(bright * 2.0, 1.0));
}
"""

# A table of colours laid out as a strip: blue picks the square, red runs across it, green up. Read texel by
# texel and mixed here: left to itself the renderer takes a shrunk copy of the picture wherever the place read
# jumps from square to square, and the colours of the neighbours run in.
TABLE = """
vec3 coded(vec3 c)
{
    vec3 low = c * 12.92, high = 1.055 * pow(max(c, vec3(0.0)), vec3(0.4167)) - 0.055;
    return clamp(mix(low, high, step(vec3(0.0031308), c)), 0.0, 1.0);
}
vec3 texel(sampler2D table, float n, float upward, float square, float x, float y)
{
    float high = (y + 0.5) / n;
    high = mix(1.0 - high, high, upward);
    return texture(table, vec2((square * n + x + 0.5) / (n * n), high)).rgb;
}
vec3 square(sampler2D table, float n, float upward, float at, float x, float y)
{
    float left = floor(x), low = floor(y), right = min(left + 1.0, n - 1.0), up = min(low + 1.0, n - 1.0);
    vec3 a = texel(table, n, upward, at, left, low), b = texel(table, n, upward, at, right, low);
    vec3 c = texel(table, n, upward, at, left, up), d = texel(table, n, upward, at, right, up);
    return mix(mix(a, b, x - left), mix(c, d, x - left), y - low);
}
void main(vec3 color, vec3 row0, vec3 row1, vec3 row2,
          sampler2D table, float n, float upward, out vec3 result)
{
    vec3 c = coded(vec3(dot(row0, color), dot(row1, color), dot(row2, color))) * (n - 1.0);
    float first = floor(c.b), second = min(first + 1.0, n - 1.0);
    result = mix(square(table, n, upward, first, c.r, c.g), square(table, n, upward, second, c.r, c.g),
                 c.b - first);
}
"""
# How brightly a polished surface answers one lamp: the usual microfacet lobe with its cheap visibility term.
METAL = """
float main(vec3 normal, vec3 halfway, vec3 view, float rough)
{
    float a = max(rough * rough, 0.02);
    float facing = max(dot(normal, halfway), 0.0), across = max(dot(view, halfway), 0.0);
    float d = facing * facing * (a * a - 1.0) + 1.00001;
    return min(a * a / (d * d * max(across * across, 0.1) * (4.0 * a + 2.0)), 6.0);
}
"""
# What a face shadow map would say, for faces that have none: how far round the light may go before a point
# falls into shade. Height does not count, so light from above leaves no smear on the mouth. The far side of
# the nose goes first; a triangle under the far eye holds out longest. point: from the middle of the head,
# front is -Y. eyes: how high they sit, as the z of a direction.
DRAWN_FACE = """
float main(vec3 point, float left, float eyes)
{
    vec3 p = normalize(point);
    float below = eyes - p.z;
    float across = p.x / max(length(vec2(p.x, p.y)), 0.05) * mix(-1.0, 1.0, left);
    float map = 0.5 + 0.5 * across;
    float front = smoothstep(0.2, 0.6, -p.y);
    float nose = smoothstep(0.17, 0.05, abs(across + 0.07)) * smoothstep(0.13, 0.05, abs(below - 0.26));
    map -= 0.12 * nose * front;
    float down = clamp((below - 0.18) / 0.28, 0.0, 1.0);
    float wide = mix(0.24, 0.03, down);
    float cheek = smoothstep(wide + 0.05, wide - 0.03, abs(across + 0.46));
    cheek *= smoothstep(0.14, 0.2, below) * smoothstep(0.48, 0.42, below);
    return max(map, mix(map, 0.6, cheek * front));
}
"""
