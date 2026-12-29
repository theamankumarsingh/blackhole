# Operations, Testing, Deployment & Troubleshooting Writeup

Companion to [`../../AGENTS.md`](../../AGENTS.md). Use this for build commands,
validation workflows, deployment, debugging, and known limitations.

## 1. Local workflow

```sh
rustup target add wasm32-unknown-unknown
cargo install trunk --locked
trunk serve
```

`Trunk.toml` serves on `127.0.0.1:8080`, does not auto-open a browser, outputs
to `dist/`, uses `public_url = "./"`, and ignores `dist`/`pkg` in watch.

For release static bundle:

```sh
trunk build --release --public-url ./
```

Generated `dist/` contains hashed JS/WASM/CSS plus `index.html` (and `.nojekyll`
in CI). `dist/` is gitignored; never hand-edit it.

Host tests:

```sh
cargo test           # all tests including native Vulkan integration test
cargo test --lib     # 43 pure-library tests (fast, ~ms)
```

Native offscreen pipeline test:

```sh
cargo test --test native_render -- --nocapture
```

It uses only the Vulkan backend and skips cleanly with
`skipping native pipeline test: no Vulkan adapter available` if no adapter is
present. It writes `blackhole_854x480.ppm`, `blackhole_426x240.ppm`,
`blackhole_1920x1080.ppm` into `/tmp/opencode/`; ensure that directory exists.
It allocates 4K HDR + 1080p bloom targets and may be slow on software Vulkan.

## 2. Repository/branch workflow expectations

- Tracked source in `src/`, `shaders/`, `index.html`, `style.css`,
  `Cargo.toml`, `Trunk.toml`, `tests/`, `.github/workflows/deploy.yml`,
  `README.md`, `LICENSE`, `AGENTS.md`, `docs/agents/`, `.opencode/skills/`.
- `target/` and `dist/` are build outputs; do not commit.
- Keep `README.md` and `AGENTS.md` in sync for user-visible behavior,
  architecture, physics, or deployment changes.
- Pure Rust/WGSL data parity is enforced partly by tests (blackbody LUT and
  constants, uniform layout sizes/offsets, tier table ordering, shader Naga
  validation). Update both sides deliberately.

## 3. CI / deployment

Workflow `.github/workflows/deploy.yml`:

- Trigger: push to `main`, manual `workflow_dispatch`.
- Permissions: `contents: read`, `pages: write`, `id-token: write`.
- Concurrency: group `pages`, `cancel-in-progress: false`.
- Build job `ubuntu-latest`:
  1. `actions/checkout@v7` (needed for SHA-256 Git object format repos per
     comment)
  2. `dtolnay/rust-toolchain@stable` with target `wasm32-unknown-unknown`
  3. `Swatinem/rust-cache@v2` workspace `. -> target`
  4. `taiki-e/install-action@v2` tool `trunk`
  5. `trunk build --release --public-url ./`
  6. `touch dist/.nojekyll`
  7. `actions/configure-pages@v5`
  8. `actions/upload-pages-artifact@v3` path `dist`
- Deploy job needs build, environment `github-pages`, `actions/deploy-pages@v4`.

Runtime must make no external asset requests: WGSL embedded at compile time via
`include_str!`, CSS/JS/WASM bundled by Trunk, blackbody LUT embedded, starfield
procedural.

## 4. Debugging playbook

### Startup / unsupported overlay

The overlay `#unsupported` shows "WebGPU not supported in this browser" with
detail line. Causes and details:

- Browser has no `navigator.gpu`: detail remains HTML default
  ("Use a current version of Chrome, Edge, Safari, or Firefox with WebGPU
  enabled.").
- `Engine::new` returns adapter-related error: detail is adapter/hardware
  acceleration guidance.
- Other init/device error: detail is
  `"WebGPU could not start on this device. {error}"`.
- Device lost callback: `"The graphics device was lost. Reload the page to try
  again."`
- Outer `lib.rs` error: console error + overlay default.

Console logs:
- Init failure warning: `blackhole init failed: ...`
- Startup feature line: `blackhole gpu: adapter=... backend=...
  timestamp_query=... shader_f16=... subgroups=...
  workgroup16_capable=...`

`platform::show_unsupported` sets `HALTED=true`, stopping `App::frame` and rAF
rescheduling.

### Controls not working / startup errors mentioning missing IDs

`Ui::new` and `platform` look up exact IDs from `index.html`:
`viewport`, `settings-toggle`, `drawer-close`, `drawer-backdrop`,
`auto-optimize`, `tier-select`, `telemetry-toggle`, `telemetry`,
`doppler-exp`, `reset-view`, and platform-only `settings-drawer`,
`unsupported`, `unsupported-detail`, `telemetry-tier`,
`telemetry-workgroup`, `telemetry-compaction`, `telemetry-gpu`,
`telemetry-fps`. A renamed/removed element produces `missing ...` JS errors or
silently disables behavior. Keep `style.css` classes `drawer`, `drawer open`,
etc., consistent with `platform::set_drawer_open`.

### Black screen / dark render

- Check telemetry GPU time and FPS. If no frame presented, surface acquisition
  may return `Skipped` (Lost/Outdated/Timeout/Other); Lost/Outdated trigger
  reconfigure and skip that frame.
- Check camera framing: default distance 20, pitch 0.2, yaw 0, forward to
  origin, FOV 45°, distance clamp [4, 80].
- Check escape radius formula and horizon `1.01*rs`; check disk band and
  crossing condition in both coarse and fine.
- Fine loops that exhaust 256 steps add no sky; unresolved pixels stay dark
  (accumulated disk color retained). If fine k/steps shrink drastically, expect
  darker frames/aliasing.
- Verify `frame.extra.w` color flag matches surface format:
  `1.0` when sRGB surface (hardware encodes; shader skips manual sRGB),
  `0.0` when non-sRGB (shader manually encodes). Wrong flag desaturates/darkens
  or double-encodes output.
- HDR target `Rgba16Float`; bloom targets `Rgba16Float`; sampled textures must
  be filterable float.

### Compaction / counters wrong

- Conservation invariant in native test:
  `counters[0] + counters[1] + counters[2] == width * height` (for compaction
  pass) and `counters[3] == 0`.
- Coarse classification must stay conservative: expanded band
  `[0.97*r_isco, 1.03*r_out]`, curvature-bounded near-plane margin
  `max(0.02*rs, 2.0*accel*dt^2)` with
  `r_min = max(min(r_curr,r_next) - 0.5*|v|*dt, 2.4*rs)`,
  `accel = 1.5*rs*h2/r_min^5`, and strong-field trigger `r < 2.4*rs` (current
  or next). Tightening these can produce false negatives (missing
  disk/deflection); validate direct-vs-compact image parity when changing them.
- Compaction is bypassed when `pixels <= MAX_PIXELS = 8,294,400` (strict `>` to
  enable). All supported tiers 0–15 (through 4K) bypass; only resolutions above
  4K would compact. Telemetry displays "Bypassed at this tier". Only change
  `COMPACTION_BYPASS_PIXELS` in `src/engine.rs`.
- Counter readback only acquired when compaction active and frame index % 15 ==
  0; if all 4 ring slots pending sample skipped; telemetry shows "Sampling"
  until data lands.

### Workgroup probe doesn't switch to 16×16

- Requires device limits all >= 16/16/256, `TIMESTAMP_QUERY` feature enabled on
  device, 16×16 pipelines built (`supports_16x16 && timestamps_enabled`), probe
  encoded on frame index 3 with presented surface, async resolve/map completes,
  and 16×16 compact time `< 0.97 * 8×8` compact time (≥3% win). Otherwise stays
  8×8.
- Probe times only compact passes (two per variant), not full frame/geodesic.
- `probe_ran` feature flag/telemetry "(... threads, probed)" appears once
  decision applied in `poll_probe`.

### Adaptive tier oscillates or never upgrades

- Downgrade: after 8 consecutive EMA samples with
  `ema_gpu_ms > budget_ms * 1.10` (one tier down; cooldown 20; downgrades allowed
  during cooldown).
- Upgrade: after 50 consecutive eligible samples where
  `capacity_mps * 0.80 > next.throughput_mps`, with `ema <= budget*1.10`.
  `capacity_mps = w*h / (ema_ms * 1000)` (MP/s). Cooldown 90 after upgrade; sample
  starting inside cooldown never counts. Transition clears EMA/counters.
- Manual mode updates EMA but never transitions; toggling auto clears EMA and
  counters while keeping current tier; selecting manual tier clamps to 15 and
  clears adaptation state.
- Fallback (no timestamp data): uses paced rAF interval EMA alpha 0.10, clamp
  [0.1, 250] ms; cannot discover GPU headroom beyond paced display interval and
  can downgrade after stalls. App discards samples if gap >200 ms, starts
  fallback after 12 rendered frames if timestamp feature enabled but no sample
  arrived, and skips 2 samples after tier transitions or manual tier changes.
- Invalid samples (NaN/inf/<=0) are ignored.

### Shader compile/validation failures

- Run `cargo test --lib` first: Naga parses/validates compact and geodesic for
  both workgroup sizes plus bloom/tonemap with `Capabilities::empty()`.
- Check generated tokens `{{WG_X}}`/`{{WG_Y}}` were replaced.
- Check struct layout parity between `src/layout.rs`/`src/preset.rs` and
  `shaders/common.wgsl`; WGSL uniform alignment requires every row 16 B.
- Check binding numbers/visibility match `src/layout.rs` constants and bind
  group layouts in `src/engine.rs`.
- Geodesic shader must not declare/bind `dispatch_args` (binding 2).
- Browser init validation returns error and overlay if pipeline creation fails.

### Native test skips or fails

- Skip is normal in headless environments without a Vulkan adapter.
- If it runs and shader validation/layout fails, fix mirror and engine together
  (`tests/native_render.rs` should match engine resources/bindings/passes).
- PPM outputs go to `/tmp/opencode/`; create directory if missing.
- On software Vulkan 1080p/4K allocation can be slow; allow time.

## 5. Known limitations / non-goals

- Schwarzschild only. `spin_a` reserved, sanitized to 0.0, shaders ignore it.
- Thin disk: zero vertical thickness (`disk_thickness` reserved/unused), no
  self-shadowing, no radiative transfer beyond local blackbody + Doppler/
  gravitational factors.
- f32 geodesic state limits accuracy near horizon/after long integration.
- Photon ring aliasing at lowest tiers (144p–360p); adaptive ladder intended to
  raise capable devices.
- EMA fallback cannot find GPU headroom; only timestamp telemetry can.
- SHADER_F16 and SUBGROUP are requested/reported but no fast shader paths exist.
- Bloom uses fixed half-res target and one separable radius/sigma; stylized core
  glow, not physical lens bloom.
- Test blocking readback is native-test-only; runtime is asynchronous.
- Coarse/fine constants are separate: coarse k from `frame.params.z` (.11), step
  [0.02,2.5], max 96; fine k = `mix(0.045, 0.16, smoothstep(2*rs, 6*rs, r))`,
  step [0.004,3.0], max 256.
- Workgroup probe only targets compact pass timing, not geodesic/full frame.
- Some reserved fields/constants are intentionally defined but unused:
  `disk_thickness`, `pad0`, `pad1`, `spin_a`, `cam_forward.w`, `target.zw`,
  `HALF_PI`, `DISK_NORMAL`.

## 6. Pre-handoff checklist for agents

- [ ] `cargo test --lib` passes (43 tests currently).
- [ ] If GPU code/shader/resources changed, `cargo test --test native_render`
      attempted (passes or skips cleanly with reason).
- [ ] Updated Rust/WGSL parity tables/layouts/tests together.
- [ ] Updated `index.html` options/labels if tiers changed; updated README and
      AGENTS.md/docs for behavior changes.
- [ ] No external runtime assets introduced.
- [ ] No blocking GPU readback in `src/engine.rs`/`src/app.rs`.
- [ ] No edit to generated `dist/` or `target/`.
- [ ] Checked `git diff` for accidental formatting/generated artifacts.
