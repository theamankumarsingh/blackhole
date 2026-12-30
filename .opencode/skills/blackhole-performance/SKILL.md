---
name: blackhole-performance
description: Use when working on adaptive resolution tiers, frame timing/telemetry, workgroup selection, compaction thresholds, pacing, UI controls, or performance tuning. Covers the 8-resolution fixed-60fps ladder, stabilized one-tier AdaptiveController, timestamp/counter rings, probe behavior, footer UI/render separation, and tuning recipes.
---

# Black Hole Performance & Adaptive Resolution Skill

Read first:
- `AGENTS.md` §4.3–§4.6, §5.7–§5.8, §7.4
- `docs/agents/ARCHITECTURE.md`, `docs/agents/OPERATIONS.md`
- `src/adaptive.rs`, `src/gpu_telemetry.rs`, `src/app.rs`, `src/engine.rs`,
  `src/ui.rs`, `src/workgroup.rs`, `index.html`

## Resolution ladder

The engine is locked to a 60 fps target; every tier is 60 fps and only
resolution changes. `throughput_mps = width*height*60 / 1e6`. 8 tiers sorted by
increasing pixel count (tier: label, resolution, MP/s):

0: 144p 256×144 2.212 (default start)
1: 240p 426×240 6.134
2: 360p 640×360 13.824
3: 480p 854×480 24.595
4: 540p 960×540 31.104
5: 720p 1280×720 55.296
6: 1080p 1920×1080 124.416
7: 4K 3840×2160 497.664 (max)

Tier table is duplicated in `index.html` `<option>` labels; keep aligned.
Minimum acceptable delivered rate is 50 fps (`MIN_GOOD_FPS=50`, 20 ms frame
interval). GPU budget is 16.67 ms.

## AdaptiveController

Defaults: index 0 (`144p`), adaptive performance true, no GPU EMA, empty load
window, zero over/healthy counters, search inactive.

`start_sweep()` clears metrics and sets `current_index=0` (`144p`). Startup
discovery waits for 4 GPU samples (or max 10 frames), takes their median to
ignore warmup spikes, and jumps once to the highest tier predicted within
`budget*0.85`; if GPU timing is unavailable/stalled it finishes after 2 frames
and enters monitoring/trial upgrades.

`on_frame_sample(frame_ms, gpu_ms: Option<f32>)`:
1. Ignore non-finite/<=0 frame samples; ignore invalid GPU values.
2. Update GPU EMA alpha 0.20 when a sample is present. Missing samples with
   `gpu_timing_available` accumulate; after `GPU_STALL_FRAMES=60` timing is
   stalled and EMA cleared, so upgrades use the trial path until a sample arrives.
3. Push load `max(frame_ratio, gpu_ratio)` into an 8-sample rolling window
   initialized to a healthy baseline. `frame_ratio = clamp(frame_ms /
   display_interval_ms, 0, 1.35)`; when GPU measurements are live,
   `gpu_ratio = clamp(gpu_ema_ms / gpu_budget_ms, 0, 1.35)` catches Safari/GPU
   backlog even while submissions continue at 60 Hz. `display_interval_ms` caps
   bogus >20 ms estimates; `gpu_budget_ms = min(16.67 ms, display_interval_ms)`.
   `SETTLE_FRAMES=6` after every transition skip load/decisions and only update
   GPU samples so stale queued frames from the old tier cannot cascade
   downgrades.
4. Search active -> startup discovery above.
5. Manual mode stops after telemetry update.
6. Over budget when rolling average > 1.15; severe when frame > 40 ms. Three
   consecutive over-budget samples or two consecutive severe frames step down
   exactly one tier. Isolated spikes and alternating-frame noise are absorbed;
   GPU EMA prevents single timestamp spikes from causing drops.
7. Healthy when rolling average <= 1.08 and not severe, incrementing
   `healthy_frames` (reset otherwise). After any downgrade,
   `UPGRADE_COOLDOWN_FRAMES=90` monitored frames reset healthy counting before
   upgrades can resume. With usable GPU timing and
   `healthy_frames >= upgrade_frames` (45 shifted by failed backoff up to 8x),
   step up exactly one tier if next-tier predicted GPU time fits within 85% of
   `gpu_budget_ms`. Without usable GPU timing, trial-step up one tier after 18
   healthy frames shifted by the same backoff. Runtime transitions are always
   one tier.
8. A downgrade within `UPGRADE_PROBATION_FRAMES=180` frames after an upgrade, or
   any downgrade without an actual GPU measurement (advertised-but-empty
   timestamps count as unmeasured), increments failures. The first failed
   upgrade/trial locks upgrades (`upgrades_locked`) so camera motion cannot
   cause bounce/thrash on Safari/iOS. Surviving probation, manual tier
   selection, adaptive toggle, new discovery, or first/recovered timestamp
   samples resets the lock.

`set_adaptive_performance` keeps tier, clears metrics, cancels search.
`select_manual_tier` clamps `min(index,7)`, clears metrics, cancels search.
`set_gpu_timing_available(bool)`, `on_pause()` clears metrics/partial search,
`average_load_ratio()`, `capacity_mps()`, `paced_frame_interval_ms()` exist.

## App pacing and sample feeding

- `TIME_SCALE=2.0` (sim time per wall sec), `FPS_WINDOW_MS=500`,
  `PAUSE_GAP_MS=200`.
- rAF gate uses `controller.expected_frame_interval_ms() - 3 ms`
  (`paced_frame_interval_ms` caps overestimated display periods at 16.67 ms,
  then picks integer display ticks closest to 60 fps and never below 50 fps when
  a faster cadence exists; e.g. 75 Hz renders every tick at 75 fps). Display
  refresh period is estimated from rAF deltas (minimum over 60 rAF; immediate on
  first/higher refresh) and passed via `set_display_period_ms`.
- Apply UI dirty flags before sampling (adaptive/tier). Adaptive enable starts a
  pending discovery sweep. Manual tier cancels search.
- Consume fresh GPU timestamp only when `gpu_sample_seq` changed AND
  `gpu_tier_index == current_index` (stale old-tier timestamps filtered); always
  feed `raw_dt_ms` as frame pacing sample (unless paused). No transition skip
  frames. Pause gap >200 ms calls `on_pause`, resyncs seq.
- Simulation/UI separation: render tick never touches DOM or reads layout.
  Canvas size comes from `ResizeObserver`/window handlers via shared Cell; app
  writes `UiSnapshot`; `Ui::refresh(expected_frame_interval_ms, now)` runs at the
  start of every rAF after display-period estimation and before the simulation
  pacing gate, with cached element refs, syncing controls/telemetry only when
  values change. UI listeners update controls immediately and UI refresh runs
  before simulation pacing so it is prioritized without throttling the
  simulation. Drawer CSS has no `backdrop-filter` blur over the live canvas.
- Footer color via `data-fps` on `performance-config` / `tier-select`: adaptive
  white stable, flash green on resolution up, flash yellow on down, stays red at
  tier 0 below 50 fps; manual green when meeting 50–60+ fps, yellow when short
  at higher tier, red at tier 0 below 50 fps.
- FPS measured over 500 ms from presented/submitted frames, then capped by
  `1000 / gpu_ema_ms` when live GPU timestamps are available so telemetry/status
  reflect GPU throughput rather than queued submissions; swapchain
  `desired_maximum_frame_latency=1` reduces mobile input lag and reflects
  backpressure promptly. Telemetry format in `AGENTS.md` §4.6.
- On iOS Safari, Low Power Mode throttles `requestAnimationFrame` to 30 fps at
  the WebKit level (nothing the app can do); ProMotion is normally rAF-capped
  at 60 Hz.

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
  supported tiers 0–7 (through 4K) bypass (direct geodesic dispatch); only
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
  ~54% of the 60 fps budget); 4K ≈ 34 ms; 16×16 measured slower than 8×8, so the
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
4. Run `cargo test --lib`; adaptive tests cover resolution ordering, paced
   intervals and overestimate capping, high-refresh GPU budgets, display-jitter
   tolerance, median-robust startup jumps, one-tier up/down stepping,
   rolling-load downgrade, severe fast downgrade, noisy GPU spike rejection,
   single-spike and alternating-drop detection, trial upgrades, no-GPU failure
   locking, backoff, stall fallback/recovery, floor clamp, manual mode, pause,
   search cancel, and invalid samples. Run `cargo test --test native_render` if
   Vulkan available (checks counter conservation and rendered non-darkness).
5. Preserve `DEFAULT_TIER=0`, max 7, and no duplicate tier thresholds in
   shaders/UI.
