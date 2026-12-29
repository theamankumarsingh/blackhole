# GPU Pipeline Writeup

Companion to [`../../AGENTS.md`](../../AGENTS.md). Focus: WebGPU resources,
bindings, shader assembly, compaction, indirect dispatch, workgroup probe,
telemetry rings, and the native validation mirror.

## 1. Device and surface setup (`src/engine.rs`)

1. `wgpu::Instance::new(&InstanceDescriptor::default())`.
2. Create canvas surface `SurfaceTarget::Canvas(canvas)`.
3. Request adapter: `PowerPreference::HighPerformance`,
   `compatible_surface: Some(&surface)`, `force_fallback_adapter: false`.
   Failure -> `"No compatible WebGPU adapter was found."`.
4. Probe adapter features:
   - always request none initially; add `TIMESTAMP_QUERY` if adapter has it,
     `SHADER_F16` if present, `SUBGROUP` if present.
   - `request_device` with those; if it fails, retry with `Features::empty()`;
     if that fails return `"WebGPU device request failed: {e}"`.
   - Actual `device.features()` determines `FeatureReport` and
     `timestamps_enabled`.
5. `supports_16x16 = WorkgroupSize::allow_16x16(limits.max_compute_invocations_per_workgroup,
   limits.max_compute_workgroup_size_x, limits.max_compute_workgroup_size_y)`
   (requires all three: invocations >= 256, x >= 16, y >= 16).
6. Device lost callback -> `platform::show_device_lost()`.
7. Surface format: first sRGB capability format if any, else first format.
   `srgb_surface = format.is_srgb()`.
   `get_default_config(&adapter, 1, 1)`, override `format`,
   `present_mode = Fifo`, `desired_maximum_frame_latency = 2`,
   `usage = RENDER_ATTACHMENT`, `alpha_mode = first capability` if present.
8. `FeatureReport` stores timestamp/f16/subgroups/supports_16x16/probe_ran
   false/adapter name/backend debug string.
9. Push validation error scope before creating resources; pop after all
   pipelines/bind groups; return init validation error if any.

Shader math is f32; `SHADER_F16` and `SUBGROUP` are requested and reported but
not used by specialized shader paths. 16×16 pipelines are only created when
`supports_16x16 && timestamps_enabled` because the startup timing probe needs
timestamp queries to choose between 8×8 and 16×16.

## 2. Resources

### Textures

| Texture | Size | Format | Usage |
| --- | --- | --- | --- |
| HDR | 3840×2160 | `Rgba16Float` | `STORAGE_BINDING | TEXTURE_BINDING` |
| Bloom A | 1920×1080 | `Rgba16Float` | `STORAGE_BINDING | TEXTURE_BINDING` |
| Bloom B | 1920×1080 | `Rgba16Float` | `STORAGE_BINDING | TEXTURE_BINDING` |

Allocated once at startup; tier changes never reallocate, only change uniforms
and the active top-left viewport. Bloom flow: HDR -> Bloom A (horizontal) ->
Bloom B (vertical) -> tonemap combines HDR + Bloom B.

### Buffers

| Buffer | Size | Usage |
| --- | ---: | --- |
| `frame_buffer` | 144 B | `UNIFORM | COPY_DST` |
| `preset_buffer` | 64 B | `UNIFORM | COPY_DST` |
| `compact_indices` | `MAX_PIXELS * 4` = 33,177,600 B | `STORAGE` |
| `counters` | 16 B | `STORAGE | COPY_DST | COPY_SRC` |
| `dispatch_buffer` | 16 B | `STORAGE | INDIRECT | COPY_DST` |

`MAX_PIXELS = 3840 * 2160 = 8,294,400`.

### Bind group layouts and bind groups

Group 0 shared `globals_layout`:
- 0 `GLOBAL_FRAME`: uniform, min 144, all stages
- 1 `GLOBAL_PRESET`: uniform, min 64, all stages

Group 1 `ray_layout` (compact + finalize):
- 0 `RAY_COMPACT_INDICES`: storage RW, no min, compute
- 1 `RAY_COUNTERS`: storage RW, min 16, compute
- 2 `RAY_DISPATCH_ARGS`: storage RW, min 16, compute
- 3 `RAY_HDR_OUT`: write-only storage texture `rgba16float` D2, compute

Group 1 `geodesic_layout`:
- 0 `RAY_COMPACT_INDICES`
- 1 `RAY_COUNTERS`
- 3 `RAY_HDR_OUT`
- **No binding 2.** The geodesic pipeline consumes `dispatch_buffer` as
  indirect dispatch args in the same dispatch; WebGPU forbids using a buffer as
  storage while it is also the indirect args source. The WGSL binding 2 lives
  only in `shaders/compact.wgsl`.

Group 1 `bloom_layout`:
- 0 `BLOOM_SRC_TEXTURE`: sampled float filterable texture, compute
- 1 `BLOOM_DST_TEXTURE`: write-only storage texture `rgba16float`, compute

Group 1 `tonemap_layout`:
- 0 `TONEMAP_HDR_TEXTURE`: sampled float, fragment
- 1 `TONEMAP_BLOOM_TEXTURE`: sampled float, fragment
- 2 `TONEMAP_SAMPLER`: filtering sampler, fragment

Sampler: linear mag/min, nearest mipmap, clamp-to-edge U/V/W.

## 3. Shader assembly (`src/shaders.rs`)

WGSL is assembled at compile time (`include_str!`):

- `compact_source(wg)` = `common.wgsl` + `\n` + `ray_common.wgsl` + `\n` +
  `compact.wgsl`, replacing `{{WG_X}}`/`{{WG_Y}}` with workgroup dimensions.
- `geodesic_source(wg)` = same with `geodesic.wgsl`.
- `bloom_source()` = `common.wgsl` + `\n` + `bloom.wgsl`.
- `tonemap_source()` = `common.wgsl` + `\n` + `tonemap.wgsl`.

`common.wgsl` has no bindings/entry points; it provides constants, uniform
structs, LUT, `blackbody_linear`, `luminance`. `ray_common.wgsl` provides
bindings group0 frame/preset and group1 bindings 0/1/3, camera ray, RK4, noise,
disk, sky/shading. `compact.wgsl` adds binding 2 `dispatch_args` and
`compact_main`/`finalize_main`.

Naga tests validate every variant with `Capabilities::empty()` and
`ValidationFlags::all()`, catching WGSL syntax/validation issues on host before
wasm build.

## 4. Pipelines and pass dispatch

Pipelines created in `Engine::new`:
- `compact_8`, `geodesic_8` from 8×8 modules
- `finalize` from compact_8 module entry `finalize_main` (workgroup (1))
- optional `compact_16`, `geodesic_16` from 16×16 modules
- `bloom_h` (`bloom_horizontal`), `bloom_v` (`bloom_vertical`)
- `tonemap` render pipeline: `vs_main` fullscreen triangle, no vertex buffers,
  triangle list, no cull, no depth/stencil, no blend, output surface format.

Mesh-less ray workgroup selection:
- Default `active_wg = WG_8X8` (64 threads).
- Probe can switch to `WG_16X16` (256 threads) if `compact_16`/`geodesic_16`
  exist and probe reports ≥3% win.
- Bloom always uses 8×8 workgroup regardless of ray workgroup.

Compaction condition: `pixels(tw, th) > COMPACTION_BYPASS_PIXELS` where
`COMPACTION_BYPASS_PIXELS = MAX_PIXELS = 8,294,400` (4K). Strict `>`. Every
supported tier 0–15 (through 4K) bypasses and uses the direct geodesic dispatch;
only resolutions above 4K would compact. The compaction shaders remain built
and are exercised by the native tests.

### Compaction pass details (`compact.wgsl`)

Coarse classification per pixel:
- bounds check; camera ray; state init; `h2 = dot(cross(cam_pos, dir), ...)`.
- loop max `frame.flags.y = 96`:
  - if step exhausted -> active
  - step with `adaptive_step(r, rs, frame.params.z=0.11, 0.02, 2.5)` + RK4
  - `r_next < 1.01*rs`: mark absorbed, store black HDR
  - `r_next > escape_r`: mark escaped, store sky HDR
  - `r_curr < 2.4*rs || r_next < 2.4*rs`: active, break
  - expanded crossing band `[0.97*r_isco, 1.03*r_out]` sign-change check ->
    active, break
  - near-plane margin check
    `r_min = max(min(r_curr,r_next) - 0.5*length(v)*dt, 2.4*rs)`,
    `accel = 1.5*rs*h2/r_min^5`,
    `margin = max(0.02*rs, 2.0*accel*dt*dt)`, cylindrical radius in expanded
    band -> active, break
  - advance state/step
- workgroup aggregation: zero shared atomic counters (`lid == 0`) +
  `workgroupBarrier()`; after classification active threads take a local slot,
  others increment local absorbed/escaped counters; barrier; `lid == 0`
  reserves one contiguous global range with `atomicAdd(counters[0],
  active_count)` and adds local absorbed/escaped totals once; barrier; active
  threads write `compact_indices[base_active + slot] = gid.y*dims.x + gid.x`.
  Global atomics are thus one per workgroup instead of one per pixel.

`finalize_main` (1 thread):
`dispatch_args.x = max(1, ceil(active_count / max(flags.w, 1)))`; y=z=1; pad=0.
Always at least one workgroup so empty list is a valid indirect dispatch (fine
kernel returns immediately when `linear >= active_count`).

Indirect fine pass (`geodesic.wgsl`, `flags.x == 1`):
`linear = wid.x * flags.w + lid`; return if `linear >= active_count`; decode
index `% dims.x` / `/ dims.x`; bounds check; integrate `max_steps =
flags.z=256` with `fine_step(r, rs)` (`k = mix(0.045, 0.16, smoothstep(2*rs,
6*rs, r))`, `dt = clamp(k*(r-0.8*rs), 0.004, 3.0)`), exact disk band, composite
with transmittance, break on capture/escape/opacity; store HDR.

Direct pass (`flags.x == 0`): same fine kernel dispatched 2D over active
viewport; pixel = gid; no counter/compaction usage.

### Frame encoding order (`Engine::render`)

1. `poll_probe()`
2. resize surface
3. construct/write frame + preset uniforms (`queue.write_buffer`)
4. acquire surface output (error handling -> Skipped or OOM error)
5. acquire timestamp ring slot; if compaction enabled and `frame_index % 15 ==
   0` acquire counter ring slot
6. encode passes:
   - compaction: clear counters; compact pass; finalize pass; geodesic
     indirect pass
   - direct: geodesic direct pass
   - bloom horizontal; bloom vertical
   - tonemap render pass to swapchain with timestamp end query
7. copy counters to staging (if slot); resolve timestamp queries to staging
   (if slot)
8. if `frame_index == 3` and probe exists: encode probe (4 compact passes:
   8×8, 8×8, 16×16, 16×16; clear counters each; timestamp query indices 0/1
   for 8×8 pair, 2/3 for 16×16 pair; resolve + copy to probe staging)
9. submit; present
10. async map staging slots; map probe on frame 3 using timestamp period

Timestamp queries bracket the frame from start of ray work (compact or direct
geodesic pass beginning) to end of tonemap render pass (`TIMESTAMP_QUERY_COUNT
= 2`, query 0 start, query 1 end). Probe uses its own 4-query set.

## 5. Telemetry rings (`src/gpu_telemetry.rs`)

All readback is asynchronous; frames never wait on map callbacks.

Shared state (`SharedGpu = Rc<RefCell<SharedGpuState>>`):
`gpu_ms: Option<f32>`, `gpu_is_timestamp: bool`, `gpu_sample_seq: u64`,
`counters: Option<[u32;4]>`, `features: FeatureReport`.

Generic ring slot (`READBACK_RING_SIZE = 4`):
- buffer `MAP_READ | COPY_DST`
- pending `Rc<Cell<bool>>`
- `take_slot` scans from next slot for first non-pending, marks pending,
  advances next pointer; if all pending returns None (skip sample).

`TimestampRing`:
- if feature disabled: no query/buffers, `period_ns = 1.0`.
- enabled: `QuerySet` Timestamp count 2; resolve buffer 16 B
  `QUERY_RESOLVE | COPY_DST | COPY_SRC`; 4 staging slots 16 B.
- `encode_resolve`: `resolve_query_set(0..2)` into resolve buffer; copy 16 B to
  slot.
- `map_slot`: map read 16 B; read two little-endian `u64` timestamps; compute
  `ms = (end.saturating_sub(start) as f32) * period_ns / 1_000_000`; if finite
  update `gpu_ms`, set `gpu_is_timestamp = true`, increment `gpu_sample_seq`
  (wrapping). Always unmap/clear pending.

`CounterRing`:
- 4 staging slots 16 B.
- `encode_copy` copies counters buffer (16 B) into slot.
- `map_slot` maps and reads `[u32;4]` little-endian into `shared.counters`.

Counter meanings: `[0] = active`, `[1] = absorbed`, `[2] = escaped`,
`[3] = reserved (always 0)`. For compaction pass each pixel classified exactly
once, so `c0+c1+c2 == width*height`. Counter sampling occurs every 15 frames
when compaction is active.

Probe readback:
- `QuerySet` Timestamp count 4, resolve buffer 32 B, staging buffer 32 B,
  `ProbeState { started, resolved, prefer_16x16: Option<bool> }`.
- `encode_begin` refuses if pending/started.
- `map(period_ns)`: on success read `[u64;4]`, `ms8 = (s1-s0)*period/1e6`,
  `ms16 = (s3-s2)*period/1e6`; set `resolved = true`; if both finite positive
  `prefer_16x16 = Some(ms16 < ms8 * 0.97)` (3% win required); otherwise
  `Some(false)`. On map error `Some(false)`.
- `Engine::poll_probe` applies decision (only switch to 16×16 if pipeline
  exists) and sets `features.probe_ran = true`.

Probe runs on engine `frame_index == 3` after main frame work in same command
encoder. It times two compact dispatches per variant (pairs include launch
latency). It temporarily overwrites HDR/counters after tonemap/counter copy, but
the next frame clears counters and rewrites active HDR pixels. If frame 3 is
skipped due to surface acquisition failure, probe is not encoded.

## 6. Native validation mirror (`tests/native_render.rs`)

Purpose: validate real WGSL pipelines and resource layout on a native Vulkan
adapter without a browser; skip cleanly if no Vulkan adapter.

- Builds all resources/pipelines (both 8×8 and 16×16; output `Rgba8UnormSrgb`
  offscreen texture).
- `Features::empty()`, default limits, Vulkan backend only, high-performance
  adapter, no surface.
- `render_frame` mirrors `Engine::render` pass sequence but uses an offscreen
  output target and blocking readback for assertions:
  - Builds frame uniforms with default camera pose and
    `extra = [tw,th,aspect,1.0]`.
  - Compaction path clears counters, runs compact/finalize/geodesic indirect;
    direct path clears counters and runs geodesic direct.
  - Runs bloom H/V and tonemap.
  - Copies output to padded readback buffer (`bytes_per_row` aligned to 256 B)
    and counters to 16 B readback; maps and `device.poll(Maintain::Wait)`.
- Checks image non-darkness and counter conservation:
  - 854×480 compaction 8×8: max > 32, nonblack > 1000, sum counters[0..2] =
    409920, counters[3] = 0.
  - 854×480 compaction 16×16: max > 32, counter sum total.
  - 426×240 direct 8×8: max > 32, nonblack > 500.
  - 1920×1080 compaction 8×8 (test explicitly exercises compaction even though
    the engine currently bypasses it): max > 32.
- Writes PPMs to `/tmp/opencode/blackhole_{854x480,426x240,1920x1080}.ppm`
  for visual inspection. Slow on software Vulkan; still validates.

When changing engine resources/bindings/passes, update this mirror in the same
change or it will drift and fail to compile/validate.

## 7. Pipeline invariants and debugging checklist

- Uniform struct sizes/offsets must match Rust and WGSL:
  `FrameUniforms` 144 B (9 vec4 rows), `BlackHolePreset` 64 B, `DispatchArgs`
  16 B. Rust `target` == WGSL `hdr_target`.
- Binding constants in `src/layout.rs` are shared with engine and shaders:
  group0 0 frame / 1 preset; group1 ray 0 indices / 1 counters / 2 dispatch /
  3 hdr; bloom 0 src / 1 dst; tonemap 0 hdr / 1 bloom / 2 sampler.
- `dispatch_buffer` must not be bound as storage to geodesic dispatch.
- HDR/bloom storage textures are `rgba16float` write-only; bloom/tonemap sampled
  textures are filterable float.
- `frame.extra.w` color encoding flag: `1.0` for sRGB swapchain (shader skips
  manual sRGB), `0.0` for non-sRGB swapchain (shader manually encodes).
- Workgroup tokens `{{WG_X}}`/`{{WG_Y}}` in compact/geodesic must be replaced
  for both 8×8 and 16×16; Naga validation catches malformed generated WGSL.
- Optional feature request fallback to `Features::empty()` must stay intact for
  browsers/drivers lacking optional features.
- Readback rings must remain async in runtime; only native test may block.
- Fullscreen tonemap draws 3 vertices and relies on `@builtin(position)` pixel
  coordinates and `frame.extra.xy` canvas size; do not add vertex buffers.
- Native test expects output target sRGB semantics (`extra.w=1.0`); if you
  change test target format, update the flag accordingly.
- On any pipeline validation error in browser, check console for
  `blackhole init failed: WebGPU validation failed during init: ...` and rerun
  native test; WebGPU validation catches binding/layout mismatches before
  rendering.
