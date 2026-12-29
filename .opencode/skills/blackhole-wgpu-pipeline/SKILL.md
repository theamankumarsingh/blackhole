---
name: blackhole-wgpu-pipeline
description: Use when changing WebGPU/wgpu resources, bind groups, pipelines, shader assembly, compaction passes, indirect dispatch, render passes, or native pipeline validation in this repository. Covers exact layouts, binding indices, storage/indirect rules, frame pass ordering, and test mirror requirements.
---

# WebGPU Pipeline Skill

Read first:
- `AGENTS.md` §5–§7
- `docs/agents/GPU_PIPELINE.md`
- `src/layout.rs`, `src/engine.rs`, `src/shaders.rs`, `src/gpu_telemetry.rs`
- `tests/native_render.rs` (must mirror engine layout)

## Layout / binding contract

- Textures (preallocated once; tiers change viewport only):
  - HDR `3840×2160 Rgba16Float`, usage `STORAGE_BINDING | TEXTURE_BINDING`
  - Bloom A/B `1920×1080 Rgba16Float`, same usage
- Buffers:
  - frame uniform 144 B (`FrameUniforms`, 9 vec4 rows; Rust `target` == WGSL
    `hdr_target`)
  - preset uniform 64 B (`BlackHolePreset`, 16 f32)
  - `compact_indices` `MAX_PIXELS*4` = 33,177,600 B storage
  - `counters` 16 B storage + copy dst/src (4 u32: active/absorbed/escaped/reserved)
  - `dispatch` 16 B storage + `INDIRECT` + copy dst (`DispatchArgs`)
- Bind groups:
  - Group 0 both: 0 frame uniform, 1 preset uniform
  - Group 1 compact+finalize: 0 indices storage, 1 counters storage, 2
    dispatch_args storage, 3 HDR write-only storage texture `rgba16float`
  - Group 1 geodesic: 0 indices, 1 counters, 3 HDR — **omit binding 2**
    because WebGPU forbids binding the indirect dispatch buffer as storage in
    the same dispatch. Binding 2 WGSL declaration lives only in
    `shaders/compact.wgsl`.
  - Group 1 bloom: 0 sampled src texture (compute), 1 write-only dst storage
    texture `rgba16float`
  - Group 1 tonemap: 0 HDR sampled, 1 bloom sampled, 2 filtering sampler
- Constants live in `src/layout.rs`: `GROUP_GLOBALS=0`, `GROUP_PASS=1`,
  `GLOBAL_FRAME=0`, `GLOBAL_PRESET=1`, `RAY_COMPACT_INDICES=0`,
  `RAY_COUNTERS=1`, `RAY_DISPATCH_ARGS=2`, `RAY_HDR_OUT=3`,
  `BLOOM_SRC_TEXTURE=0`, `BLOOM_DST_TEXTURE=1`, `TONEMAP_HDR_TEXTURE=0`,
  `TONEMAP_BLOOM_TEXTURE=1`, `TONEMAP_SAMPLER=2`.

## Shader assembly

- `src/shaders.rs` embeds WGSL with `include_str!` and replaces `{{WG_X}}`/
  `{{WG_Y}}`.
- `compact_source(wg)`/`geodesic_source(wg)` = `common.wgsl` +
  `ray_common.wgsl` + pass file with tokens replaced.
- `bloom_source()`/`tonemap_source()` = `common.wgsl` + pass file.
- Naga host tests validate compact/geodesic 8×8 and 16×16 + bloom + tonemap with
  `Capabilities::empty()`; keep no unreplaced tokens.

## Frame graph (`Engine::render`)

1. `poll_probe` (switch 8×8 -> 16×16 only if probe decision ready and pipelines
   exist; set `features.probe_ran`).
2. Resize surface if canvas dims changed (clamp to device max 2D dimension).
3. Build/write frame + preset uniforms. Escape radius:
   `max(|cam_pos|*1.6, r_out*2.5, 12*rs)`. `frame.flags = [compact?1:0, 96, 256,
   active_wg.area()]`.
4. Acquire swapchain texture: Lost/Outdated -> reconfigure + `Ok(Skipped)`;
   Timeout/Other -> `Ok(Skipped)`; OutOfMemory -> Err.
5. Acquire async rings: timestamp slot each frame; counter slot only if compact
   and frame_index % 15 == 0.
6. Compaction path iff `pixels(tw,th) > COMPACTION_BYPASS_PIXELS`
   (`MAX_PIXELS`, i.e. above 4K; none of the supported tiers): clear counters;
   compact compute dispatch 2D on active wg (workgroup-aggregated
   counters/indices); finalize compute `(1,1,1)`; geodesic indirect dispatch
   offset 0. Else direct 2D geodesic dispatch (all supported tiers 0–15; no
   counters clear/copy; telemetry says bypassed).
7. Bloom H and V always 8×8 workgroup over `(ceil(tw/2), ceil(th/2))` using
   preallocated targets `HDR -> bloom_a -> bloom_b`.
8. Tonemap render pass draws 3 vertices to swapchain, clear black, timestamp end
   query.
9. Copy counters to counter staging ring; resolve timestamp queries into
   timestamp staging ring.
10. If frame_index == 3 and probe exists: append probe (4 compact passes:
    8×8×2 then 16×16×2, clear counters each, timestamp query indices 0/1 and
    2/3, resolve + copy to probe staging).
11. Submit + present; async `map_async` for acquired slots and probe on frame 3.

Pipelines: compact_8, finalize (from compact_8 module), geodesic_8, optional
compact_16/geodesic_16 only when `supports_16x16 && timestamps_enabled`,
bloom_h/bloom_v, tonemap render pipeline matching surface format.

## Compaction / indirect rules

- Coarse pass classifies definitely absorbed/escaped pixels and writes HDR;
  marks active pixels. Counters/indices are aggregated per workgroup with
  shared atomics + `workgroupBarrier()`: `lid == 0` zeroes shared counters,
  each active thread takes a local slot, then `lid == 0` reserves one global
  range via `atomicAdd(counters[0], active_count)` and adds local
  absorbed/escaped totals; after a second barrier active threads write
  `compact_indices[base_active + slot]`. This avoids one global atomic per
  pixel. All invocations (including out-of-bounds tail threads) must reach the
  barriers—no early `return`.
- `finalize_main` writes `dispatch_args.x = max(1, ceil(active/area))`, y=z=1,
  pad=0 (always >=1 workgroup).
- Geodesic indirect linear id `wid.x * frame.flags.w + lid`; uses counters[0] as
  active count; decodes index `% dims.x`, `/ dims.x`.
- Coarse expanded band `0.97*r_isco..1.03*r_out`; curvature-bounded near-plane
  margin `max(0.02*rs, 2.0*accel*dt^2)` with
  `r_min = max(min(r_curr,r_next) - 0.5*|v|*dt, 2.4*rs)`,
  `accel = 1.5*rs*h2/r_min^5`; strong field `<2.4*rs`; conservative false
  positives only.

## Telemetry rules

- Never block runtime frames on GPU readback; only native test may block.
- Rings have 4 slots; slot pending skip is intentional. `TimestampRing` reads
  two u64 stamps with `queue.get_timestamp_period`; `CounterRing` reads 4 u32.
- `ProbeReadback` 4 stamps; prefer 16×16 only if `ms16 < ms8 * 0.97` (>=3%
  faster); probe failure/tie -> false.
- `FeatureReport`: timestamp_query, shader_f16, subgroups, supports_16x16,
  probe_ran, adapter_name, backend. SHADER_F16/SUBGROUPS reported/requested but
  not used by shader paths.

## Required procedure for changes

1. Update `src/layout.rs` constants/structs + tests if layout changes.
2. Update WGSL structs/bindings in `shaders/common.wgsl`/pass file exactly.
3. Update `src/engine.rs` layouts, bind groups, pipelines, encode order,
   uniform construction.
4. Update `tests/native_render.rs` in the same way; it is the native validation
   mirror and asserts counter conservation + image stats.
5. Run `cargo test --lib` (Naga + layout/workgroup tests) and
   `cargo test --test native_render -- --nocapture` if Vulkan available.
6. Keep `feature request` fallback to `Features::empty()`; keep surface format
   preference sRGB, `Fifo`, latency 2, alpha first cap.
7. Watch `frame.extra.w`: `1.0` means sRGB swapchain (shader skips manual
   sRGB), `0.0` means non-sRGB (shader manually encodes). Native test uses
   `extra.w=1.0` with `Rgba8UnormSrgb` output.
8. Keep `COUNTER_SAMPLE_INTERVAL=15`, `PROBE_FRAME_INDEX=3`,
   `COMPACTION_BYPASS_PIXELS=MAX_PIXELS`, coarse/fine step constants aligned
   with `AGENTS.md` (fine uses `fine_step`, k 0.045→0.16, max 3.0).
