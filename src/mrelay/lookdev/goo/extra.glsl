/* SPDX-License-Identifier: GPL-3.0-only
 *
 * Written for MRelay: colours mixed in OKLab (the numbers are Björn Ottosson's,
 * https://bottosson.github.io/posts/oklab/, public domain) and five kinds of moving water.
 */

float cube_root(float x) { return sign(x) * pow(abs(x), 1.0 / 3.0); }

vec3 to_lab(vec3 c)
{
  float l = cube_root(dot(c, vec3(0.4122214708, 0.5363325363, 0.0514459929)));
  float m = cube_root(dot(c, vec3(0.2119034982, 0.6806995451, 0.1073969566)));
  float s = cube_root(dot(c, vec3(0.0883024619, 0.2817188376, 0.6299787005)));
  vec3 k = vec3(l, m, s);
  return vec3(dot(k, vec3(0.2104542553, 0.7936177850, -0.0040720468)),
              dot(k, vec3(1.9779984951, -2.4285922050, 0.4505937099)),
              dot(k, vec3(0.0259040371, 0.7827717662, -0.8086757660)));
}

vec3 from_lab(vec3 c)
{
  vec3 k = vec3(dot(c, vec3(1.0, 0.3963377774, 0.2158037573)),
                dot(c, vec3(1.0, -0.1055613458, -0.0638541728)),
                dot(c, vec3(1.0, -0.0894841775, -1.2914855480)));
  k = k * k * k;
  return vec3(dot(k, vec3(4.0767416621, -3.3077115913, 0.2309699292)),
              dot(k, vec3(-1.2684380046, 2.6097574011, -0.3413193965)),
              dot(k, vec3(-0.0041960863, -0.7034186147, 1.7076147010)));
}

/* The formulas are for linear Rec.709. r, g and b are its three lights as this file holds colours. */
vec3 to_rec709(vec3 c, vec3 r, vec3 g, vec3 b)
{
  return vec3(dot(c, cross(g, b)), dot(c, cross(b, r)), dot(c, cross(r, g))) / dot(r, cross(g, b));
}

vec3 from_rec709(vec3 c, vec3 r, vec3 g, vec3 b)
{
  return max(r * c.x + g * c.y + b * c.z, vec3(0.0));
}

float along(float fac, float a, float b, int how)
{
  if (how == 2) {
    return step(b, fac);
  }
  float k = clamp((fac - a) / max(b - a, 0.00001), 0.0, 1.0);
  return how == 1 ? k * k * (3.0 - 2.0 * k) : k;
}

vec3 cell_noise(vec2 c, float turn) { return hash_vec3_to_vec3(vec3(c, turn)); }

float soft_noise(vec2 p)
{
  vec2 c = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(cell_noise(c, 0.0).x, cell_noise(c + vec2(1.0, 0.0), 0.0).x, f.x),
             mix(cell_noise(c + vec2(0.0, 1.0), 0.0).x, cell_noise(c + vec2(1.0, 1.0), 0.0).x, f.x),
             f.y);
}

void water(vec3 co, float time, float scale, float intensity, float speed, float detail, float bias,
           int mode, out vec3 moved, out float mask)
{
  vec2 p = co.xy * scale;
  float now = time * speed;
  vec2 push = vec2(0.0);
  mask = 0.0;
  if (mode <= 1) {
    /* Rings from one point in every cell. A drop falls somewhere else each time and leaves a train of
     * waves; a ripple keeps its place and is one soft ring. */
    float tight = mix(15.0, 45.0, detail);
    for (int j = -1; j <= 1; j++) {
      for (int i = -1; i <= 1; i++) {
        vec2 c = floor(p) + vec2(float(i), float(j));
        vec3 own = cell_noise(c, 0.0);
        float age = now * mix(0.7, 1.3, own.z) + own.x;
        vec2 at = mode == 0 ? cell_noise(c, floor(age) + 1.0).xy : own.xy;
        age = fract(age);
        vec2 away = p - c - at;
        float far = max(length(away), 0.0001);
        float behind = age - far;
        float ring = behind > 0.0 ? sin(behind * tight) * exp(-behind * mix(12.0, 3.0, bias)) : 0.0;
        if (mode == 1) {
          ring = sin(behind * tight) * smoothstep(0.35, 0.0, abs(behind - 0.2));
        }
        ring *= (1.0 - age) * (1.0 - age);
        push += away / far * ring;
        mask += abs(ring);
      }
    }
    push *= 0.1;
  }
  else if (mode == 2) {
    float fine = mix(1.0, 4.0, detail);
    push = vec2(sin(p.y * 3.0 + now) + 0.5 * sin(p.y * 5.0 * fine - now * 1.7 + p.x),
                cos(p.x * 2.5 + now * 0.8) + 0.5 * cos(p.x * 6.0 * fine + now * 1.3 + p.y));
    mask = smoothstep(0.9, 1.6, length(push)) * 0.7;
    push *= 0.06;
  }
  else if (mode == 3) {
    /* The light under water gathers where two wandering cells meet. */
    float near = 9.0;
    float next = 9.0;
    vec2 q = p + 0.15 * vec2(sin(p.y * 3.0 + now), cos(p.x * 3.0 + now));
    for (int j = -1; j <= 1; j++) {
      for (int i = -1; i <= 1; i++) {
        vec2 c = floor(q) + vec2(float(i), float(j));
        vec3 own = cell_noise(c, 0.0);
        float far = length(c + 0.5 + 0.4 * sin(now + 6.2831853 * own.xy) - q);
        next = min(next, max(near, far));
        near = min(near, far);
      }
    }
    mask = pow(clamp(1.0 - (next - near), 0.0, 1.0), mix(2.0, 14.0, detail));
  }
  else {
    float fine = mix(1.0, 5.0, detail);
    vec2 q = p * fine + vec2(0.0, now);
    push = vec2(soft_noise(q), soft_noise(q + vec2(37.2, 17.9))) - 0.5;
    mask = smoothstep(0.25, 0.55, length(push));
    push *= 0.3;
  }
  moved = co + vec3(push * intensity / max(scale, 0.001), 0.0);
  mask = clamp(mask * abs(intensity), 0.0, 1.0);
}
