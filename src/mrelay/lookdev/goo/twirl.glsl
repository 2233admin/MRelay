/* SPDX-License-Identifier: GPL-3.0-only
 *
 * From Goo Engine 4.4 by DillonGoo Studios (GPL-2.0-or-later, commit 745be868b640),
 * source/blender/gpu/shaders/material/gpu_shader_material_twirl.glsl.
 *
 * Changed here: joined into one file, helpers of Blender written out at the top, a hash without integer
 * bits, unused parts left out. Goo Engine names these sources of the distance functions:
 *
 * The MIT License, Copyright 2018-2021 Inigo Quilez
 *   https://www.iquilezles.org/www/articles/distfunctions2d/distfunctions2d.htm
 * The MIT License, Copyright 2011-2021 Mercury Demogroup
 *   http://mercury.sexy/hg_sdf/
 */

void node_twirl(vec3 vector, vec3 center, float amount, out vec3 result)
{
  /* Only use X/Y for 2D twirl, Z is passed through. */
  float uv_x = vector.x - center.x;
  float uv_y = vector.y - center.y;
  float radius = sqrt(uv_x * uv_x + uv_y * uv_y);
  float angle = atan(uv_y, uv_x);  // Changed from atan2 to atan
  angle += radius * amount;
  float shifted_x = cos(angle) * radius;
  float shifted_y = sin(angle) * radius;
  result.x = shifted_x + center.x;
  result.y = shifted_y + center.y;
  result.z = vector.z;
}
