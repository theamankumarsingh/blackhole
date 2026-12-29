---
name: blackhole-performance
description: Use when working on adaptive quality tiers, frame timing/telemetry, workgroup selection, compaction thresholds, pacing, UI controls, or performance tuning. Covers the 16-tier throughput ladder, AdaptiveController state machine, timestamp/counter rings, EMA fallback, probe behavior, and tuning recipes.
---

# Black Hole Performance & Adaptive Quality Skill

Read first:
- `AGENTS.md` §4.3–§4.6, §5.7–§5.8, §7.4
- `docs/agents/ARCHITECTURE.md`, `docs/agents/OPERATIONS.md`
- `src/adaptive.rs`, `src/gpu_telemetry.rs`, `src/app.rs`, `src/engine.rs`,
  `src/ui.rs`, `src/workgroup.rs`, `index.html`

## Tier ladder

`throughput_mps = width*height*fps / 1e6`. 16 tiers sorted strictly by
throughput (tier: label, resolution, fps, MP/s):

0: 144p@30 256×144 1.106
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
12: 1080p@30 1920×1080 62.208 (default)
13: 1080p@60 1920×1080 124.416
14: 4K@30 3840×2160 248.832
15: 4K@60 3840×2160 497.664 (max)

Tier table is duplicated in `index.html` `<option>` labels; keep aligned.

## AdaptiveController

Defaults: index 12, auto true, no EMA, zero counters/cooldown.
On sample (`gpu_ms`):
1. Ignore non-finite / <=0 (no state change).
2. EMA alpha 0.15 (first sample = value).
3. If manual mode, stop after EMA update.
4. Downgrade threshold: `budget = 1000/fps`; if `ema > budget*1.10` increment
   `over_frames` else reset. After 8 consecutive over -> tier-1 (if >0), reset
   EMA/counters, cooldown=20, return transition. Downgrade checked before
   cooldown; downgrades work during cooldown.
5. Cooldown handling: `was_cooling = cooldown>0`; decrement if cooling.
6. Upgrade eligibility: index<15, `ema <= budget*1.10`, and
   `capacity_mps*0.80 > next.throughput_mps` where
   `capacity_mps = w*h/(ema*1000)` (MP/s).
7. Accumulate `under_frames` only if eligible AND not cooling before/after
   (`!was_cooling && cooldown==0`); else reset to 0. Sample that started in
   cooldown never counts.
8. After 50 consecutive under -> tier+1 (if <15), reset EMA/counters,
   cooldown=90, return transition.
9. Otherwise None.

`set_auto_optimize` keeps tier, clears EMA/counters/cooldown.
`select_manual_tier` clamps `min(index,15)`, clears EMA/counters/cooldown, does
not flip auto flag. `cooldown_remaining` alias exists.

Hysteresis band `[budget, 1.10*budget]` neither downgrades nor upgrades;
downgrade fast, upgrade slow with 90-sample upgrade cooldown. Clamp at 0 and 15.

## App pacing and sample feeding

- `TIME_SCALE=2.0` (sim time per wall sec), `FPS_WINDOW_MS=500`,
  `TELEMETRY_INTERVAL_MS=250`, `PAUSE_GAP_MS=200`,
  `FALLBACK_EMA_ALPHA=0.10`.
- rAF gate `gate = max(1000/tier.fps - 3, 0)`; skip tick until elapsed >= gate.
- Apply UI dirty flags before sampling (auto/tier/doppler/reset). Manual tier
  sets `skip_gpu_samples=2`, clears fallback EMA. Transition also sets skip=2.
  Pause gap >200 ms discards sample, clears fallback/skip, resyncs sequence.
- With working timestamps (`timestamps_enabled && gpu_is_timestamp && seq>0`):
  consume only when `gpu_sample_seq` changed; skip countdown or feed
  `on_gpu_sample(ms)`.
- If timestamps enabled but seq==0 and `rendered_frames<12`: wait (grace for
  first readback). Otherwise fallback EMA on clamped raw dt `[0.1,250]` ms.
- Fallback only sees paced frame intervals; can downgrade on stalls, cannot
  discover GPU headroom. Timestamps are the only real GPU-time source.
- FPS measured over 500 ms from presented frames; telemetry DOM updated every
  250 ms when enabled; text formats in `AGENTS.md` §4.6.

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
4. Run `cargo test --lib`; adaptive tests cover sorting, downgrade/upgrade,
   clamps, hysteresis, cooldown, manual mode, invalid samples, downgrade during
   cooldown. Run `cargo test --test native_render` if Vulkan available (checks
   counter conservation and rendered non-darkness).
5. Preserve `DEFAULT_TIER=12`, max 15, and no duplicate tier thresholds in
   shaders/UI.
