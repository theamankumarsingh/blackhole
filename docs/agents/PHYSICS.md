# Physics & Rendering Mathematics Writeup

Companion to [`../../AGENTS.md`](../../AGENTS.md). This file consolidates all
equations, constants, pseudocode, and rendering math implemented in
`src/physics.rs`, `shaders/common.wgsl`, `shaders/ray_common.wgsl`,
`shaders/compact.wgsl`, `shaders/geodesic.wgsl`, `shaders/bloom.wgsl`, and
`shaders/tonemap.wgsl`.

Units: `G = c = 1`, Schwarzschild radius `r_s = 2M`. Lengths are in `r_s`
unless a function takes explicit `rs`. The renderer is Schwarzschild only;
`spin_a` is reserved.

## 1. Null geodesics in Cartesian form

State per ray: position `x ∈ R³`, direction/velocity `v = dx/dλ`, conserved
specific angular momentum vector `h = x × v`, squared magnitude
`h2 = |h|² = dot(h, h)` computed once at the camera start and held constant.

Equations integrated:

```text
dx/dλ = v
dv/dλ = -1.5 * r_s * (h² / r⁵) * x
```

Shader form:

```wgsl
fn acceleration(x: vec3<f32>, h2: f32, rs: f32) -> vec3<f32> {
    let r2 = dot(x, x);
    let r = sqrt(r2);
    let inv_r5 = 1.0 / max(r2 * r2 * r, 1.0e-12);
    return x * (-1.5 * rs * h2 * inv_r5);
}
```

Because acceleration is radial (`parallel to x`), torque `x × a = 0`, so `h`
is conserved analytically and `h2` is constant throughout each ray's
integration. This Cartesian Binet form is independent of the spin hook; a Kerr
implementation can replace `acceleration`/`rk4_step` while keeping the rest of
the compaction/geodesic pipeline and `RayState` layout.

### RK4 integrator

Classical fourth-order Runge–Kutta for `x' = v`, `v' = a(x)`:

```text
k1x = v0
k1v = acceleration(x0, h2, rs)

k2x = v0 + k1v * (dt/2)
k2v = acceleration(x0 + k1x * (dt/2), h2, rs)

k3x = v0 + k2v * (dt/2)
k3v = acceleration(x0 + k2x * (dt/2), h2, rs)

k4x = v0 + k3v * dt
k4v = acceleration(x0 + k3x * dt, h2, rs)

next.x = x0 + (k1x + 2*k2x + 2*k3x + k4x) * (dt/6)
next.v = v0 + (k1v + 2*k2v + 2*k3v + k4v) * (dt/6)
```

State is f32; precision limits accuracy near the horizon and after long
integration.

### Adaptive step

General rule (shared by Rust and WGSL):

```text
dt = clamp(k * (r - 0.8 * r_s), step_min, step_max)
```

Where `r = length(x)` at the start of the step (the current state):

| Pass | k | step_min | step_max | max steps |
| --- | ---: | ---: | ---: | ---: |
| Coarse (`compact.wgsl`) | `frame.params.z` = `COARSE_STEP_K` = 0.11 | 0.02 | 2.5 | `frame.flags.y` = 96 |
| Fine (`geodesic.wgsl`) | `mix(0.045, 0.16, smoothstep(2*rs, 6*rs, r))` | 0.004 | 3.0 | `frame.flags.z` = 256 |

The coarse pass uses a slightly softer k but wider max step to classify
quickly; the fine pass keeps the original 0.045 k through the strong field
(including the photon sphere and inner disk) and coarsens toward 0.16 on the
long approach and escape legs, where the spacetime is nearly flat. This cuts
fine step counts substantially while preserving photon-ring accuracy.
If a coarse ray is still unresolved/active after 96 steps it is appended to the
active list; fine rays stop at 256 steps with no sky contribution.

### Hit/escape termination

- Absorbed/captured: `r_next < 1.01 * r_s` (inside/near horizon; no sky, keep
  accumulated disk color in fine pass; coarse pass writes black and increments
  absorbed counter).
- Escaped: `r_next > escape_r`; coarse writes sky directly and increments
  escaped counter; fine adds transmittance-weighted sky and breaks.
- `escape_r` is computed per frame in `Engine::render`:
  `max(length(pose.position) * 1.6, preset.r_out * 2.5, 12.0 * preset.rs)`.
  Native test uses `preset.camera_distance` (default pose distance equals it).
- Photon sphere: `r_ps = 1.5 * r_s` (Rust `photon_sphere(rs)`).
- Critical impact parameter: `b_c = (3*sqrt(3)/2) * r_s = 1.5*sqrt(3)*r_s ≈
  2.598076 * r_s` (Rust `critical_impact_parameter(rs)`). Rust tests verify
  `b_c > r_ps` and scaling with `rs`.

### Disk plane crossing

The disk is the equatorial plane `y = 0` with normal `+Y` (`WORLD_UP` /
`DISK_NORMAL = (0,1,0)`). A crossing between `x_prev = state.x` and
`x_curr = next_state.x` is detected when:

```text
y_prev * y_curr <= 0 && y_prev != y_curr
t = -y_prev / (y_curr - y_prev)
x_hit = mix(x_prev, x_curr, t) = x_prev + (x_curr - x_prev) * t
r_hit = length(x_hit)
```

This exact condition and interpolation are mirrored in Rust
`physics::disk_crossing` and `physics::interpolate_hit`. Edge cases tested:
both zero -> `None`; equal non-zero -> `None`; one zero -> `t = 0` or `t = 1`;
normal sign change -> exact fraction.

Band checks differ by pass:

- Coarse: `disk_lo = r_isco * 0.97`, `disk_hi = r_out * 1.03` (conservative
  expanded band), plus near-plane safety: if
  `|y_prev| < margin || |y_curr| < margin` where
  `r_min = max(min(r_curr, r_next) - 0.5*length(state.v)*dt, 2.4*rs)`,
  `accel = 1.5*rs*h2 / r_min^5`,
  `margin = max(0.02*rs, 2.0*accel*dt*dt)` (bounds the curvature bow of the
  segment), check cylindrical radii `length(xz)` of prev/next against
  `[disk_lo, disk_hi]`; if any in band, mark active for fine pass.
- Fine: exact `r_isco <= r_hit <= r_out`. On hit:
  - `shade = disk_shade(x_hit, normalize(next.v), r_hit)`
  - `color += transmittance * shade.emission`
  - `transmittance *= (1 - shade.alpha)`
  - stop if `1 - transmittance > 0.985` (nearly opaque coverage).
- Fine horizon/escape checks happen after disk crossing in the same step, so a
  disk hit can accumulate before capture/escape break.

## 2. Relativistic disk factors

Constants/definitions for disk radius `r`:

```text
r_safe = max(r, 1e-4)
```

### Orbital speed (Keplerian, Schwarzschild circular orbit)

```text
beta = clamp( sqrt( r_s / (2 * max(r - r_s, 1e-4)) ), 0, 0.99 )
```

At `r = 3*r_s` (ISCO for rs=1): `beta = sqrt(1 / 4) = 0.5` (0.5c). Rust test
checks `0.5` at `rs=1, r=3`, clamp 0.99 near horizon, `< 0.5` at r=10.

### Gravitational redshift factor

```text
alpha = sqrt( max( 1 - r_s / max(r, 1e-4), 0 ) )
```

At `r = 2*r_s, rs=1`: `sqrt(0.5)`; at horizon `r = r_s`: 0; at r=100:
`sqrt(0.99)`.

### Disk tangent and combined redshift/Doppler factor

Disk rotation is in the equatorial plane. At hit point `x_hit`:

```text
xz_len = length(x_hit.xz)
r_hat = vec3(x_hit.x / max(xz_len, 1e-5), 0, x_hit.z / max(xz_len, 1e-5))
tangent_raw = cross(WORLD_UP, r_hat)
tangent_dir = tangent_raw / max(length(tangent_raw), 1e-5)
beta_vec = tangent_dir * beta
ray_dir = normalize(v)          # photon direction from camera toward hit
g = alpha * sqrt(max(1 - beta^2, 0)) / max(1 + dot(beta_vec, ray_dir), 0.05)
```

Rust `doppler_factor(rs, r, beta_vec, ray_dir)` implements the same with
explicit `beta_vec` argument (computes `beta` and `alpha` internally from
`rs, r`) and denominator clamp `0.05`. Tests verify:

- approaching `g > static g > receding g`
- ratio `g_approach / g_recede = (1 + beta) / (1 - beta)`
- product `g_approach * g_recede = alpha²`
- extreme clamp behavior and finiteness near horizon.

### Temperature profile

Thin-disk Novikov–Thorne-like emission profile with smooth inner edge:

```text
r_ratio = max(r_isco / r_safe, 0)
profile = r_ratio^0.75 * max(1 - sqrt(r_ratio), 0)^0.25
edge = smoothstep(0, max(inner_fade, 0.001), r_safe - r_isco)
T_emit = max(t_peak * profile * edge, 1.0)
T_obs = g * T_emit
```

`smoothstep(edge0, edge1, x)` implemented in WGSL/Rust: if `edge1 <= edge0`
returns step; else `t=clamp((x-edge0)/(edge1-edge0),0,1)`, `t*t*(3-2t)`. At
`r = r_isco`, `edge=0` so `T_emit = 1.0`; peak of the profile is at
`r/r_isco = (49/36) ≈ 1.361`, tested within ±0.04 around 1.36. Rust
`disk_temperature(rs, risco, t_peak, r, inner_fade)` ignores `rs` (parameter
kept for signature parity) and returns the same max(...,1.0).

### Intensity / Doppler exponent

Weights: `doppler = pow(max(g, 1e-5), preset.doppler_exp)`. Default
`doppler_exp = 4.0` corresponds to bolometric intensity (`I_obs = g^4 I_emit`);
`3.0` corresponds to specific intensity at fixed frequency (`I_obs = g^3
I_emit`). UI input clamps 0..6 step 0.1. `sanitize()` clamps 0..6.

Bolometric emitted-temperature factor:

```text
bol = pow(max(t_emit / max(t_peak, 1.0), 0.0), 4.0)
```

Rust `bolometric_intensity(t_emit, t_peak) = powi(max(t_emit,0) /
max(t_peak,1e-4), 4)`; tests verify 0 at 0 and 16× for 2× temperature.

### Disk radiance and opacity

```text
rgb = blackbody_linear(T_obs)
density = disk_pattern_density(x_hit, r_hit)
alpha = clamp(density * 0.85, 0, 1)
gain = 3.5
radiance = rgb * (bol * doppler * gain)
emission = radiance * alpha
```

`DiskShade { emission, alpha }`; geodesic composites emission over transmittance
and multiplies transmittance by `1 - alpha`. Density is evaluated once per
crossing.

## 3. Blackbody LUT

- `BLACKBODY_LUT_SIZE = 64`, `BLACKBODY_T_MIN = 1000.0`,
  `BLACKBODY_T_MAX = 40000.0`.
- Sampling is logarithmic in temperature:
  `u = ln(clamp(T,1000,40000)/1000) / ln(40000/1000)`;
  `f = clamp(u,0,1) * 63`; `i0 = floor(f)`;
  `i1 = min(i0 + 1, 63)`; `w = f - i0`;
  output `mix(LUT[i0], LUT[i1], w)` (RGB linear sRGB chromaticity).
- LUT generation (comment in `common.wgsl`): linear sRGB chromaticity of a
  Planck blackbody normalized so brightest linear channel = 1; CIE 1931 2°
  color matching functions, 5 nm spectral integration of Planck's law, linear
  sRGB D65. Table entries are identical in `src/physics.rs` and
  `shaders/common.wgsl`; parity unit test parses WGSL and checks all 64×3
  values within `1e-4`.
- Endpoints: 1000 K `(1.0000, 0.0286, 0.0000)`; 40000 K
  `(0.3445, 0.4800, 1.0000)`. Index i temperature
  `1000 * 40^(i/63)` K; e.g. index 31 ≈ 6142 K `(1.0000, 0.9137, 0.9099)`,
  index 32 ≈ 6512 K `(1.0000, 0.9453, 0.9955)`.
- Rust helpers: `blackbody_lut_position(T) -> (i0,i1,w)`,
  `blackbody_lut_sample(&LUT,T) -> [f32;3]`, `blackbody_lut(T)`.
- WGSL `luminance(c) = dot(c, (0.2126,0.7152,0.0722))` (Rec.709).

## 4. Procedural disk texture

`disk_pattern_density(x_hit, r_hit)` combines two Keplerian-sheared layers of
3D value noise. Noise is periodic in azimuth via `cos/sin(phase)` and evolves
with simulation time from `frame.params.x`:

```text
rs = max(preset.rs, 1e-4)
r_isco = max(preset.r_isco, 0.5*rs)
r_safe = max(r_hit, 1e-4)
time = frame.params.x
phi = atan2(x_hit.z, x_hit.x + 1e-8)
omega = sqrt(0.5 * rs / max(r_safe^3, 1e-6))     # Keplerian angular speed
r_ratio = max(r_safe / r_isco, 1e-3)
log_r = log(r_ratio)
r_coord = r_safe / rs

# Layer A: slower, larger features
phase_a = phi - omega*time*1.0 + 2.6*log_r
ang_a = vec3(cos(phase_a), sin(phase_a), 0) * 2.4
qa = ang_a + vec3(0, 0, r_coord*1.9)
na = 0.55*value_noise3(qa)
   + 0.30*value_noise3(qa*2.07 + vec3(13.1,7.3,4.9))
   + 0.15*value_noise3(qa*4.11 + vec3(5.7,19.3,11.1))

# Layer B: faster, finer radial streaks
phase_b = phi - omega*time*2.35 + 4.9*log_r
ang_b = vec3(cos(phase_b), sin(phase_b), 0) * 4.1
qb = ang_b + vec3(0, 0, r_coord*3.7 + 7.0)
nb = 0.65*value_noise3(qb)
   + 0.35*value_noise3(qb*2.11 + vec3(3.7,9.1,15.3))

f_a = smoothstep(0.42, 0.78, na)
f_b = smoothstep(0.48, 0.80, nb)
filaments = clamp(0.62*f_a + 0.48*f_b, 0, 1)

fade_start = max(r_out - 0.8*rs, r_isco)
fade_end = max(r_out, fade_start + 1e-3)
outer_fade = 1 - smoothstep(fade_start, fade_end, r_safe)
inner_edge = smoothstep(0, max(inner_fade, 0.001), r_safe - r_isco)
radial_env = outer_fade * (0.35 + 0.65*inner_edge)
density = filaments * radial_env * clamp(preset.disk_density, 0, 2)
return clamp(density, 0, 1)
```

Noise:

- `hash33(p)`: fract-based 3D hash returning three values in `[0,1)`.
- `value_noise3(p)`: trilinear interpolation of `hash33(corner).x` at eight
  integer corners, with smoothstep weights `u = f*f*(3 - 2*f)`.

Disk texture is purely procedural; no external textures.

## 5. Procedural sky and starfield

`sky_color(dir)`:

1. Equirectangular coordinates:
   `u = atan2(d.z, d.x + 1e-8)/TAU + 0.5`;
   `v = acos(clamp(d.y,-1,1))/PI`.
2. Two star layers:
   - Layer A: cells `(140, 70)`, probability 0.30, brightness 1.0, seed 3.17
   - Layer B: cells `(280, 140)`, probability 0.22, brightness 0.45, seed 71.3
3. `star_layer(uv, cells_x, cells_y, probability, brightness, seed)`:
   - `star_gain = clamp(preset.star_density, 0, 2)`; return 0 if `<= 0`.
   - `p = uv * vec2(cells_x, cells_y)`; `cell = floor(p)`; check the current
     cell plus an edge neighbor only when the fractional coordinate is within
     0.04 of that boundary (other neighbors are below the Gaussian tail).
   - Wrap x: `cx = c.x - floor(c.x / cells_x) * cells_x`.
   - `h = hash33(vec3(cx, c.y, seed))`; if `h.x < clamp(probability,0,1)`:
     - `h2 = hash33(vec3(cx, c.y, seed + 19.19))`
     - `jitter = (h2.xy - 0.5) * 0.56`
     - `center = c + 0.5 + jitter`
     - `delta = p - center`
     - `falloff = exp(-dot(delta,delta) * 140.0)`
     - `temp = mix(2500.0, 12000.0, h.y)`
     - `mag = (0.25 + 0.75 * h.z^3) * brightness * star_gain`
     - accumulate `star_color(temp) * (falloff * mag)`, where `star_color` is
       a piecewise cubic fit of the LUT over 2500–12000 K (split at 6500 K,
       error <0.5%) avoiding a dynamically indexed const LUT in the loop.
4. Faint Milky Way-like band:
   - `band_normal = normalize(vec3(0.42, 0.78, -0.46))`
   - `lat = dot(d, band_normal)`
   - `band = exp(-lat*lat / 0.055)`
   - `cloud = value_noise3(d*3.1 + vec3(4.2,1.7,9.3))`
   - `fine = value_noise3(d*8.3 + vec3(11.1,23.4,5.6))`
   - `mw_shape = band * (0.35 + 0.65*cloud) * (0.45 + 0.55*fine)`
   - `mw_tint = mix(vec3(0.009,0.011,0.018), vec3(0.016,0.011,0.007), cloud)`
   - `mw = mw_tint * mw_shape`
5. Return `clamp(layer_a + layer_b + mw, 0, 1.5)` per channel.

## 6. Camera ray math

```wgsl
fn camera_ray(pixel: vec2<f32>) -> vec3<f32> {
    let dims = frame.viewport.xy;
    let ndc = (pixel + vec2<f32>(0.5, 0.5)) / dims * 2.0 - vec2<f32>(1.0, 1.0);
    let sx = ndc.x * frame.cam_right.w * frame.cam_up.w;
    let sy = -ndc.y * frame.cam_right.w;
    let dir = frame.cam_forward.xyz + frame.cam_right.xyz * sx + frame.cam_up.xyz * sy;
    return normalize(dir);
}
```

- `cam_right.w = tan(vertical FOV / 2) = tan(22.5°) ≈ 0.41421356`.
- `cam_up.w = aspect = width / height`.
- Negative `sy` flips NDC Y for top-left WebGPU texture rows.
- `pixel` is integer (or clamped float) pixel coordinate; pixel center offset is
  `+0.5`.

## 7. Bloom mathematics

Tiled separable Gaussian on active half-resolution region (`bw =
ceil(rw/2)`, `bh = ceil(rh/2)`):

```text
BW = 8, BH = 8
RADIUS = 6  (13 taps per axis: k = -6..6)
SIGMA = 3.0
weight(k) = exp(-0.5 * (k / 3)^2)
normalized(k) = weight(k) / sum_{j=-6..6} weight(j)
```

Shared tile dimensions:

- Horizontal: `H_SW = 8 + 2*6 = 20`, `SH = 8`, tile length `160`; halo in X.
- Vertical: `V_SW = 8`, `V_SH = 8 + 2*6 = 20`; halo in Y.
- Barrier `workgroupBarrier()` between tile fill and tap reads.

Horizontal (from full-res HDR):

1. Threads cooperatively fill 20×8 tile with 2×2 box-downsampled source values
   at half-res coordinates `(origin + (tx - 6, ty))`, clamped to
   `[0, bw-1] × [0, bh-1]`, source texels `2*c, 2*c+1` clamped to active
   `rw-1, rh-1`.
2. High-pass threshold `bloom_threshold`:
   - `cpos = max(c, 0)`, `luma = dot(cpos, Rec709)`
   - `k = max(luma - threshold, 0) / max(luma, 1e-4)`
   - `c = cpos * k`.
3. Tap blur along X using tile row `lid.y`, normalized by sum of weights.

Vertical (from horizontal bloom result):

1. Fill 8×20 tile with already blurred source at `(origin + (tx, ty - 6))`
   clamped to active half-res bounds (no downsample/threshold).
2. Tap blur along Y using tile column `lid.x`, normalized by sum of weights.

Bloom target textures are preallocated 1920×1080 Rgba16Float; active region is
top-left `bw × bh`. Engine runs both passes with workgroup 8×8. Tonemap samples
bloom using `floor(render_dims * 0.5)` active dims over `BLOOM_TARGET = (1920,
1080)`.

## 8. Tonemap and color output

- Inputs: linear HDR (`Rgba16Float`), bloom (`Rgba16Float`), linear clamp
  sampler.
- UV aspect mapping is **cover**: canonical `scene_uv` is stretched/cropped to
  fill canvas aspect without distortion:
  - `scene_aspect = render_w / render_h`, `canvas_aspect = extra.z`
  - if canvas narrower (`canvas_aspect < scene_aspect`), narrow scene `u`
    around 0.5 by `canvas_aspect / scene_aspect`
  - else narrow scene `v` around 0.5 by `scene_aspect / canvas_aspect`
- HDR lookup maps `scene_uv` into active top-left `render_dims` of the
  preallocated 4K target with half-texel center clamping.
- Bloom lookup maps `scene_uv` into `floor(render_dims * 0.5)` active region of
  the preallocated 1920×1080 bloom target with half-texel clamping.
- Combine + exposure:
  `combined = hdr + bloom * preset.bloom_intensity`;
  `exposed = max(combined * preset.exposure, 0)`.
- ACES fitted tone map:
  ```text
  num = exposed * (2.51 * exposed + 0.03)
  den = exposed * (2.43 * exposed + 0.59) + 0.14
  color = clamp(num / max(den, 1e-5), 0, 1)
  ```
- sRGB output: if `frame.extra.w < 0.5` (surface not sRGB), manually convert
  `lo = c*12.92`, `hi = 1.055*pow(c,1/2.4)-0.055`, blend by
  `step(0.0031308, c)`. If surface is sRGB (`extra.w = 1.0`), hardware target
  performs the encoding and fragment returns linear ACES output directly.
- Final alpha 1.0.

## 9. Pure Rust reference API (`src/physics.rs`)

Exported functions/constants mirrored from WGSL:

- `BLACKBODY_LUT_SIZE = 64`, `BLACKBODY_T_MIN = 1000.0`,
  `BLACKBODY_T_MAX = 40000.0`, `BLACKBODY_LUT: [[f32;3];64]`
- `photon_sphere(rs)`, `critical_impact_parameter(rs)`
- `adaptive_step(r, rs, k, step_min, step_max)`
- `disk_crossing(y_prev, y_curr) -> Option<f32>`
- `interpolate_hit(prev, curr, t) -> [f32;3]`
- `keplerian_beta(rs, r)`, `gravitational_alpha(rs, r)`, `dot3(a,b)`
- `doppler_factor(rs, r, beta_vec, ray_dir)`
- `disk_temperature(rs, risco, t_peak, r, inner_fade)`
- `bolometric_intensity(t_emit, t_peak)`
- `blackbody_lut_position(t)`, `blackbody_lut_sample(lut,t)`,
  `blackbody_lut(t)`

When changing shader equations, update these reference functions and their
tests in the same change; the host test suite does not compile shaders except
Naga syntax/validation, so formula parity must be maintained deliberately.
