# Dream (Dream Engine)

Rust 2024 Vulkan engine (Vulkan 1.3, ash) targeting Windows (macOS + Metal support is on the `macos-metal` branch; Linux is not supported). Custom renderer: shadow cascades -> scene pass (colour, velocity, surface, depth) -> sky, fog, screen-space AO/GI/reflections -> TAA or FSR 3.1 -> tonemap blit; see `dream::render`. BedFrame (`dream::bedframe`, re-exported as `dream::ui`) is the UI and HUD framework. WGSL shaders are validated at build time by `build.rs` via naga; do not move `.wgsl` files without updating `include_str!` paths.

## Agent pipeline

All tooling in this repository is Rust. Do not add Python, PowerShell or shell
scripts. Use the `dream_agent` binary for fast checks and visual measurements:

- `cargo run --release --bin dream_agent -- verify` — changed-file loop: reads
  `git status --porcelain`, runs `rustfmt --check` on changed Rust files, runs
  `cargo check --all-targets`, and runs targeted `cargo test --lib <module>`,
  `--bin`, `--example` or `--test` checks derived from changed paths. Logs are
  written to `target/agent/logs/`; failures print only the last 60 lines.
  `--json` prints one structured result.
- `cargo run --release --bin dream_agent -- verify --full` — the complete gate:
  `cargo fmt --all -- --check`, `cargo check --all-targets`,
  `cargo test --all-targets`, `cargo test --doc` and `cargo doc --no-deps --lib`.
- `cargo run --release --bin dream_agent -- frames sequence <frames-dir> --mask sky --json`
  — measures changed pixels/frame, mean absolute difference, oscillating pixels
  (`osc >= 2`), luma std and bounding boxes directly from PNG/JPEG frames. Use
  `frames stats <image>` and `frames diff <a> <b> --out diff.png` for stills and
  pairs. Optional gates `--max-changed N` and `--max-osc PCT` exit non-zero.
  Use this instead of ad-hoc image scripts for flicker, UI and render checks.
- `cargo run --release --bin dream_agent -- help` lists usage.

`zstd-sys` is built without C debug records in dev/test profiles so MSVC
`cl.exe` D8050 does not block debug tests. Prefer targeted tests while
iterating; run `verify --full` before finishing.

## Verify

- `cargo test --all-targets` — lib tests plus `tests/public_api.rs` (public path compatibility).
- `cargo test --doc` — doc tests.
- `cargo doc --no-deps --lib` — docs; keep intra-doc links resolving.
- `cargo check --all-targets`
- `cargo fmt --all -- --check`
- `cargo clippy --all-targets` — warnings are permitted; do not add new ones.

## Testing

Run only the tests a change can realistically affect while iterating;
the full suite is the final confirmation, not the edit loop.

- `cargo test --lib <substr>` filters by name/module path — e.g.
  `cargo test --lib bedframe::widgets::tests::` for the widget suite,
  `cargo test --lib text_field` for one feature.
- `cargo test --test public_api` runs just that integration target.
- Keep this selectable: tests live in the module they cover
  (`widgets/tests.rs` for `widgets/`, inline `mod tests` otherwise) and
  names carry a feature prefix (`text_field_…`) so a change maps to a
  filter.

## Rules

- Keep public API paths, GPU layouts (vertex/uniform/descriptor), archive formats, and queue synchronization stable. Structural changes must not alter behavior.
- Small private child modules with explicit imports; parent facades re-export moved public items at their old paths.
- No new dependencies without a concrete use. Comments and docs move with their code.
- To start a new app, copy `examples/hello.rs` and run it with `dream::ui::app::run` (`src/bedframe/app.rs`); do not hand-write a winit event loop.

## Building apps with BedFrame

- Declarative layout (`ui.layout_root`, `ui.row`/`column`/`container`, `ui.add(adapter)`) is the default; manual `Ui::widget(rect, ..)` calls are for custom widgets.
- Unkeyed containers are identified by call site plus occurrence, so conditional siblings never disturb a scroll view's or an animation's state. Give a container `Style::key` only when its position among same-site siblings changes (a reorderable list).
- Never guess a scroll height: use `.scroll_y()` on a layout container, or `Ui::scroll_begin_auto(label, rect)` for manual views. `scroll_begin(label, rect, h)` is only for content whose height is known exactly.
- Stock chrome is borderless (buttons, panels, surfaces, resting text fields); add a ring explicitly with `Paint::border`, `PanelStyle::border` or `ButtonStyle::border`.
- Shapes and text snap to the physical pixel grid; call `DrawList::set_pixel_snap(false)` (resets each frame) only for content that must move in sub-pixel steps.
- To see UI changes, run `cargo run --release --bin bedframe_check` and open `target/bedframe-check/gallery/{dark,light}-{1x,2x}.png`.
- Tests that write to `std::env::temp_dir()` (audio decode, impostor archives) fail with PermissionDenied in sandboxes that deny `%TEMP%`; that is environmental, not a regression.

## Rendering features

- `dream::render` (`src/render/mod.rs`) has the frame order, measured costs, the custom-shader contract and the known limitations. Read it before changing a pass.
- `RenderSettings::{off, low, medium, high, ultra}` are one-call starting points; `AaMode::Taa` native, `AaMode::Fsr` upscaling.
- `RenderSettings::path_tracing` (`PathTracingSettings::medium/high/ultra`, off in every preset) supersedes AO/GI/reflections with multi-bounce path-traced indirect light plus a progressive reference mode; see the path-tracing section in `dream::render`. Check with `cargo run --release --bin scene_check -- --only pt` (`pt_vs_rt.png`, `pt_furnace.png`).
- Baked lightmaps: `Material.lightmap` with `lightmap_strength`/`lightmap_scale` and `Mesh.uvs_lightmap` feed PBR attribute `@location(5) uv_lightmap` and material bindings 11/12 (`t_lightmap`/`s_lightmap`). Map flag bit 5 selects `lighting_eval_baked`, which replaces dynamic diffuse sun, sky and local lights with baked irradiance/pi while keeping direct sun specular, sky reflections and ambient specular. Single-level atlases upload through `map_texture_with_mips(..., Some(1))`.
- `dream::world::World` is the scene container: models with LODs and impostors, instancing, culling and every pass behind `World::render`. Start from `examples/game.rs` (3D) or `examples/hello.rs` (UI).
- Scene shaders write three colour outputs: colour, velocity and the surface encoding (`surface_encode`, `lighting.wgsl`). Shadow passes are depth-only: check `ctx.pass()`. Alpha-blended geometry belongs to `ScenePass::Transparent` (after sky and fog; write no velocity or surface). LoD crossfades are opaque: mesh and impostor both draw in the main pass and split pixels with `lod_dither` (`lighting.wgsl`), never by alpha. Call `lighting_begin` before `lighting_eval`.
- Checks: `cargo run --release --bin scene_check` (per-feature and preset images, CPU references) and `cargo run --release --bin world_check` (culling, LOD and instancing).

## Models

- `.d3m` (`dream::model::d3m`, `src/model/d3m/`, spec in `docs/d3m.md`) is the runtime model format, labelled Dream 3D Model (Alpha): BC7 mip chains (`dream::texture::PreparedTexture`), quantised and cache-ordered meshes, CRC-checked sections. `Model::load_d3m` / `Model::to_d3m`; there is one version and no legacy reader. While it is Alpha the layout may change; update `docs/d3m.md` and the tests with it rather than adding compatibility code.
- Textures from `.d3m` may hold only `DecodedTexture::prepared` with empty `pixels`: read texels through `rgba8()` or `with_pixels()`, never index `pixels` directly.
- Checks: `cargo test --lib d3m`, `cargo run --release --bin d3m_check` (GPU render vs the GLB, PSNR floors; PNGs in `target/d3m-check/`), `cargo run --release --bin d3m_convert -- in.glb --bench 9` (size, load time, memory, quantisation error).

## Media

- `dream::media` (feature `media`, off by default; `cargo check --features media`): still images, video and audio through external FFmpeg processes. `VideoPlayer` and `Image::upload` hand frames to Dream as GPU textures. Source: `src/media/`.
- Needs `ffmpeg` and `ffprobe`, found in this order:
  1. `DREAM_FFMPEG` and `DREAM_FFPROBE` (file paths)
  2. `DREAM_FFMPEG_DIR` (a folder containing both)
  3. an `ffmpeg/` folder next to the executable, then the executable's folder
  4. `PATH`

  To skip discovery, pass paths to `Tools::from_paths`.
- Tests: `cargo test --features media media` (unit), and `cargo test --features media --test media_player` (plus `media_alloc`, `media_perf`). Tests that need FFmpeg skip when it is absent.

## Profiling

- `cargo run --release --bin bedframe_bench -- --apps --unicode` — CPU frame-build timings, allocation counts, cache pressure, animated controls, and editor workloads at 1x/2x. No Vulkan renderer; requested Rust heap and process working set are separate measurements. Portable Unicode workloads without registered script fonts intentionally hide unsupported clusters.
- `cargo test --release --lib preparation_profile -- --ignored --nocapture` — CPU geometry preparation for instanced, gradient, and mixed frames.
- `cargo test --release --lib long_text_layout_profile -- --ignored --nocapture` — direct text-layout scaling with warmed glyphs.
- `cargo run --release --bin bedframe_gpu_bench` — real Vulkan UI-only versus scene-under-opaque-UI CPU recording/submission timings and live allocator bytes. These are not GPU execution timings or complete driver memory.
- `cargo run --release --bin bedframe_check` — GPU readback/pixel regressions; screenshots go under `target/bedframe-check/`. Any readback tool must call `Renderer::set_frame_capture(true)` before rendering the frames it reads.
- `cargo run --release --bin bedframe_mem_probe` — resident memory of a UI-only Vulkan app at each start-up stage, then the hot set after `dream::memory::trim_working_set`.
- `cargo run --release --bin scene_check` — renders the 3D feature test scene per configuration to `target/scene-check/*.png`.
- `cargo run --release --bin world_check` — culling and LOD world: culling on/off frame diffs, frustum and occlusion effectiveness, LOD dolly popping, impostor disk cache and timings; PNGs and failing-frame diagnostics go to `target/world-check/`.
