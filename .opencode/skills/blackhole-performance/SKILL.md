---
name: blackhole-performance
description: Use when working on adaptive quality tiers, frame timing/telemetry, workgroup selection, compaction thresholds, pacing, UI controls, or performance tuning. Covers the 16-tier MP/s-sorted ladder, continuous frame-time AdaptiveController, timestamp/counter rings, probe behavior, footer UI/render separation, and tuning recipes.
---

# Black Hole Performance & Adaptive Quality Skill

Read first:
- `AGENTS.md` §4.3–§4.6, §5.7–§5.8, §7.4
- `docs/agents/ARCHITECTURE.md`, `docs/agents/OPERATIONS.md`
- `src/adaptive.rs`, `src/gpu_telemetry.rs`, `src/app.rs`, `src/engine.rs`,
  `src/ui.rs`, `src/workgroup.rs`, `index.html`

## Tier ladder

`throughput_mps = width*height*fps / 1e6`. 16 tiers sorted strictly by
increasing MP/s (tier: label, resolution, fps, MP/s):

0: 144p@30 256×144 1.106 (default start)
1: 144p@60 256×144 2.212
2: 240p@30 426×240 3.067
3: 240p@60 426×240 6.134
4: 360p@30 640×360 6.912
5: 480p@30 854×480 12.298
6: 360p@60 640×360 13.824
7: 540p@30 960×540 15.552
8: 480p@60 854×480 24.595
9: 720p@30 1280×720 27.648
10: 540p@60 960×540 31.104
11: 720p@60 1280×720 55.296
12: 1080p@30 1920×1080 62.208
13: 1080p@60 1920×1080 124.416
14: 4K@30 3840×2160 248.832
15: 4K@60 3840×2160 497.664 (max)

Tier table is duplicated in `index.html` `<option>` labels; keep aligned.

## AdaptiveController

Defaults: index 0 (`144p @ 30`), adaptive performance true, no GPU EMA, empty
load window, zero over/healthy counters, search inactive. Tiers are sorted by
increasing MP/s.

`start_sweep()` clears metrics and always sets `current_index=0` (144p30).
Each probe measures 2 frames (plus waits for 2 GPU samples when
`gpu_timing_available`, max 8 frames); fails when 2 frame samples exceed
`expected*1.15` OR avg GPU > budget. Fit -> step up one tier (`+1`, return
Some(next)); fit at max -> finish. Fail -> settle previous tier (`-1`) and
finish; at tier 0 stay floor. Finish enters continuous monitoring.

`on_frame_sample(frame_ms, gpu_ms: Option<f32>)`:
1. Ignore non-finite/<=0 frame samples; ignore invalid GPU values.
2. Search active -> probe climb above.
3. Monitor: update GPU EMA alpha 0.15 when GPU sample present.
4. Normalize `frame_ratio = clamp(frame_ms, expected*1.35)/expected`,
   `gpu_ratio = clamp(gpu_ms, budget*1.35)/budget`, `load = max(...)`; push
   into 8-sample rolling window. `expected` mirrors rAF gate with display
   refresh quantization.
5. Manual mode stops after telemetry update.
6. `avg_load > 1.08` increments `over_frames`, else resets 0; after 6
   consecutive over-budget (and index > 0) step down one tier (`-1`), reset
   metrics, return transition. At tier 0 reset metrics.
7. Healthy `avg_load <= 1.05` increments `healthy_frames`, else resets 0.
8. Upgrade:
   - GPU EMA present and healthy_frames >= 20: extrapolate next tier GPU time
     by pixel ratio; if `<= next.budget * 0.85` step up one tier (`+1`), reset
     metrics, return transition.
   - No GPU timing and healthy_frames >= 120: trial-step up one tier.
   - GPU timing enabled but no sample yet: wait.
   Hysteresis 0.85 upgrade target vs 1.08 downgrade threshold settles both
   directions without oscillation.

`set_adaptive_performance` keeps tier, clears metrics, cancels search.
`select_manual_tier` clamps `min(index,15)`, clears metrics, cancels search.
`set_gpu_timing_available(bool)`, `on_pause()` clears metrics/partial probe,
`average_load_ratio()`, `capacity_mps()` exist.

## App pacing and sample feeding

- `TIME_SCALE=2.0` (sim time per wall sec), `FPS_WINDOW_MS=500`,
  `PAUSE_GAP_MS=200`.
- rAF gate `gate = max(1000/tier.fps - 3, 0)`; skip tick until elapsed >= gate.
  Simulation is never throttled by UI activity. Display refresh period is
  estimated from rAF deltas (minimum over 60 rAF; immediate on first/higher
  refresh) and passed via `set_display_period_ms`.
- Apply UI dirty flags before sampling (adaptive/tier/doppler/reset). Adaptive
  enable starts a pending sweep. Manual tier cancels sweep and sets skip=2.
- Consume fresh GPU timestamp only when `gpu_sample_seq` changed AND
  `gpu_tier_index == current_index` (stale old-tier timestamps filtered); always
  feed `raw_dt_ms` as frame pacing sample (unless paused). No transition skip
  frames. Pause gap >200 ms calls `on_pause`, resyncs seq.
- Simulation/UI separation: render tick never touches DOM or reads layout.
  Canvas size comes from `ResizeObserver`/window handlers via shared Cell; app
  writes `UiSnapshot`; `Ui::refresh(1000/tier.fps, now)` runs at the start of
  every rAF before the simulation pacing gate and follows the simulation tier
  cadence (30 fps tier -> 30 Hz UI, 60 fps tier -> 60 Hz UI) with cached element
  refs, syncing controls/telemetry only when values change. UI listeners update
  controls immediately and UI refresh runs before simulation pacing so it is
  prioritized without throttling the simulation. Drawer CSS has no
  `backdrop-filter` blur over the live canvas.
- FPS measured over 500 ms from presented frames; telemetry format in
  `AGENTS.md` §4.6.

## Telemetry / workgroup tuning

- Workgroup default 8×8 (64 threads); 16×16 (256) only if device limits
  `max_invocations>=256, max_x>=16, max_y>=16`, TIMESTAMP_QUERY enabled on
  device, 16×16 pipelines built (`supports_16x16 && timestamps_enabled`), and
  startup probe prefers it.
- Probe on engine frame index 3: two compact 8×8 passes vs two compact 16×16
  passes, bracketed by 4 timestamps; requires `ms16 < ms8 * 0.97` (>=3% faster)
  else stays 8×8. Probe times coarse compact classification only, not full
  frame/geodesic. Decision applied asynchronously in next render's `poll_probe`.
- Compaction active iff `pixels > MAX_PIXELS = 8,294,400` (strict). All
  supported tiers 0–15 (through 4K) bypass (direct geodesic dispatch); only
  resolutions above 4K would compact. Threshold single constant
  `COMPACTION_BYPASS_PIXELS` in `src/engine.rs`; not runtime-adapted. With the
  adaptive radius-dependent fine step, the direct path is faster and more
  accurate at every supported tier; the coarse compaction pass aggregates
  counters/indices per workgroup to avoid contended global atomics and keeps a
  tighter curvature-bounded near-plane margin.
- Counter sampling: compaction pages acquire counter readback slot when
  `frame_index % 15 == 0`; counters active/absorbed/escaped/reserved (slot 3
  must stay 0); telemetry shows active percentage
  `active*100/(active+absorbed+escaped)` and "Bypassed at this tier" otherwise.
- Timestamp/counter rings size 4; if all slots pending, that sample is skipped.
  Never introduce blocking readback in runtime.
- Optional features SHADER_F16/SUBGROUP requested when adapter supports and
  reported, but no shader fast path uses them currently. Device request falls
  back to `Features::empty()` on failure.
- HDR target preallocated 3840×2160, bloom 1920×1080; tier changes only alter
  active viewport/UV region (no texture reallocations). Canvas sharpness is
  independent: CSS size × DPR clamped [1,2] then max texture dimension.
- Native Vulkan reference on an AMD Radeon Rembrandt iGPU (RADV), engine-selected
  direct path, 8×8 workgroups: 1080p ray+post ≈ 9 ms/frame (~111 fps equivalent,
  ~27% of the 30 fps budget); 4K ≈ 34 ms; 16×16 measured slower than 8×8, so the
  probe keeps 8×8. Re-measure with timestamp queries after shader changes.

## Tuning procedure & tests

1. Change tiers/constants/controller in `src/adaptive.rs`; update `index.html`
   options/labels and its default selected option if default changes; update
   README tier table and AGENTS/docs; update unit tests.
2. If changing compaction crossover, change only `COMPACTION_BYPASS_PIXELS` in
   `src/engine.rs` and update telemetry bypass logic (which already reads the
   constant), native test if needed, docs.
3. If changing probe thresholds/order, update `src/gpu_telemetry.rs`,
   `src/engine.rs`, docs, and verify native mirror only builds both variants
   unconditionally; probe behavior is wasm-only.
4. Run `cargo test --lib`; adaptive tests cover MP/s order, initial climb, continuous up/down adaptation,
   continuous up/down adaptation, floor clamp, manual
   mode, pause, and invalid samples. Run `cargo test --test native_render` if
   Vulkan available (checks counter conservation and rendered non-darkness).
5. Preserve `DEFAULT_TIER=0`, max 15, and no duplicate tier thresholds in
   shaders/UI.
