//! Scene render settings and the cascaded sun-shadow maths.
//!
//! Set options with [`crate::gfx::Renderer::set_render_settings`]. Nothing is
//! allocated for a setting that is off, so UI-only apps pay nothing.
//!
//! # Starting points
//!
//! [`RenderSettings::off`], [`RenderSettings::low`], [`RenderSettings::medium`],
//! [`RenderSettings::high`] and [`RenderSettings::ultra`] are one-call
//! starting points. Each documents what it enables; edit them field by field.
//! Pair a preset with [`AaMode::Taa`](crate::settings::AaMode::Taa) for native
//! rendering, or [`AaMode::Fsr`](crate::settings::AaMode::Fsr) when upscaling.
//!
//! # Optional hardware rays
//!
//! Request ray-traced AO, GI and reflections independently of the presets:
//!
//! ```no_run
//! # fn enable(renderer: &mut dream::gfx::Renderer) {
//! use dream::render::{RayTracingSettings, RenderSettings};
//! let mut settings = RenderSettings::high();
//! settings.ray_tracing = Some(RayTracingSettings::default());
//! renderer.set_render_settings(settings);
//! # }
//! ```
//!
//! [`crate::world::World`] registers the selected static mesh levels within
//! [`RayTracingSettings::distance`], including objects outside the view or
//! hidden by others. It uses meshes for rays even when the view uses impostors.
//! Per-mesh acceleration structures are cached; the per-frame structure is
//! rebuilt in its frame slot after the slot fence signals. The GPU timing
//! breakdown includes this work as `TLAS build`.
//!
//! Custom scene owners can register buffers and stage instances through
//! [`crate::gfx::Renderer::ray_tracing_scene_mut`]. Unsupported devices and
//! scenes with no registered instances use the screen-space traces. Support
//! requires the full ray-query and triangle-position-fetch feature set; check
//! [`crate::gfx::GpuContext::ray_tracing_supported`]. RT resources are created
//! on demand. Turning RT off releases its geometry cache; call
//! [`crate::gfx::Renderer::clear_ray_tracing_scene`] when discarding a world
//! while keeping RT enabled. World re-registers after a reset; manual handles
//! must be registered again.
//!
//! The RT ambient pass shares one cosine-weighted ray per working pixel for AO
//! and GI, followed by the same spatial and temporal filters. Reflections use
//! one roughness-dependent GGX ray and reuse the current scene radiance when a
//! hit agrees with its depth. Other hits use material factors, emission, sky
//! and a shadow-tested sun. Both tiers feed the next frame's forward shading.
//!
//! # The frame
//!
//! [`crate::gfx::Renderer::render_scene`] runs these stages in order. Each
//! stage is on only when its setting is `Some` (or `true`) in
//! [`RenderSettings`].
//! The optional per-frame ray-tracing structure is built before these passes.
//!
//! 1. **Shadow cascades** ([`RenderSettings::shadows`]): the scene is drawn
//!    depth-only once per cascade that updates this frame, with
//!    [`crate::gfx::DrawCtx::pass`] returning [`crate::gfx::ScenePass::Shadow`].
//! 2. **Scene pass** ([`ScenePass::Main`](crate::gfx::ScenePass::Main)): opaque
//!    and alpha-masked geometry is drawn into the scene colour, velocity and
//!    surface attachments and the depth buffer. Alpha-blended geometry waits for
//!    step 6.
//! 3. **Hi-Z** ([`RenderSettings::occlusion`]): the depth is reduced to a small
//!    grid, read back a few frames later for [`crate::cull::OcclusionBuffer`].
//! 4. **Sky** ([`RenderSettings::atmosphere`]): the physically based sky is drawn
//!    where depth is still the far plane. With the atmosphere on, the sky-view LUT
//!    and the cloud panorama also fill a 256 x 128 equirectangular environment map
//!    with a mip chain (one per frame slot). Ambient specular and rough reflections
//!    read it, so they see the sky and a low-resolution version of the clouds.
//!    Lighting reads the map recorded in the previous frame, as it reads the
//!    screen-space results.
//! 5. **Clouds** ([`RenderSettings::clouds`]): the view clouds are ray-marched per
//!    pixel at quarter resolution, reprojected into a half-resolution history, and
//!    composited over the sky. They stop at the scene's depth, so geometry in or
//!    behind a cloud is hidden by it. Before this pass, a top-down shadow map of
//!    the cloud layer is recorded, and lighting and fog read it.
//! 6. **Fog** ([`RenderSettings::fog`]): volumetric in-scatter and transmittance
//!    blended over the scene colour, using the depth buffer.
//! 7. **Transparent pass** ([`ScenePass::Transparent`](crate::gfx::ScenePass::Transparent)):
//!    alpha-blended geometry is composited over the sky and fog. It loads colour,
//!    velocity, surface and depth, tests depth without writing it, and writes
//!    colour only. Begun only when something draws in it. It runs after fog, so
//!    blended surfaces are not fogged (see the limitations).
//! 8. **AO and GI** ([`RenderSettings::ao`], [`RenderSettings::gi`],
//!    [`RenderSettings::indirect_quality`]): a horizon march over the depth and
//!    surface data, or a scene ray query when RT ambient is enabled.
//! 9. **Reflections** ([`RenderSettings::reflections`]): a screen-space trace of
//!    the current scene's lit colour, denoised over time and space.
//!    RT reflections replace the screen trace with a scene ray query.
//! 10. **Anti-aliasing**: native TAA ([`RenderSettings::taa`]) or FSR 3.1
//!     upscaling, chosen by [`crate::settings::AaMode`].
//! 11. **Tone curve and blit** ([`RenderSettings::tonemap`],
//!     [`RenderSettings::exposure`], [`RenderSettings::dither`]) to the
//!     swapchain.
//! 12. **UI**: the [`crate::ui`] frame is drawn last, on top.
//!
//! Linear depth is recorded at the start of the post work, before the sky and
//! the clouds, because the view clouds read it per pixel. It is full resolution
//! whenever the clouds are on.
//!
//! The order is deliberate. Transparent draws must sit over the sky and fog,
//! so they come after both. They must not touch the surface and velocity data
//! that the screen-space chains and TAA read, so their pipelines mask those
//! two attachments and the pass never writes depth. The chains therefore see
//! the opaque surfaces only, and a blended pixel's colour enters them as the
//! colour it was composited to.
//!
//! # Feedback is one frame late
//!
//! AO, GI and reflections are computed from this frame's buffers, but the
//! forward shading of frame N+1 reads their results. Shading therefore lags a
//! fast change in the camera or the light by one frame, and the indirect
//! results converge over several frames.
//!
//! # Frame Warp
//!
//! Frame warp (NVIDIA Reflex 2 calls the technique Frame Warp) closes the
//! last stretch of camera latency: the camera sampled when the app built
//! the frame is stale by the whole GPU render, so motion that arrives
//! during rendering normally shows up a frame late. With warp on, the
//! finished, anti-aliased frame is re-projected to the newest camera just
//! before it is displayed.
//!
//! Enable it with
//! [`crate::gfx::Renderer::set_frame_warp`] and supply where the newest
//! camera comes from with
//! [`crate::gfx::Renderer::set_view_latch`] (see [`crate::latency`] for the
//! mouse-look latch). The execution model, only on frames with a scene
//! while a latch is set and answering:
//!
//! 1. The slot's work splits into two submissions. The first carries
//!    everything up to and including the post chain (scene, AA), with no
//!    semaphores and its own fence. It never touches the swapchain image;
//!    that transition moves to the second submission, after the warp
//!    dispatch, so the warp runs while the image is still being acquired.
//! 2. The second command buffer (warp dispatch, blit, UI, present pass) is
//!    recorded completely before the CPU waits the first submission's
//!    fence, so only the warp uniform write remains after the latch.
//! 3. The CPU waits the scene fence (100 ms bound; on a timeout it latches
//!    anyway, since the second buffer queues behind the first), samples
//!    the latch, writes the warp parameters from the latched view composed
//!    with the rendered camera's projection, submits the late buffer
//!    behind the first, and presents.
//!
//! The warp itself is a gather solve per output pixel at blit-source
//! resolution: from the point at infinity inward, then from the nearest
//! depth around that guess, it finds the source pixel whose surface lands
//! on the output pixel, falling back to the previous warped output in
//! disocclusions. Rotation about the camera centre is exact at every
//! depth. The colour it reads is the post chain's blit source (after TAA
//! or FSR), the depth and velocity are the scene targets at render
//! resolution, and its output becomes the blit source. The UI overlay is
//! drawn after the warp, unwarped.
//!
//! This is a low-latency mode with a serialisation cost: the CPU blocks
//! until the scene GPU work finishes before presenting, so frames stop
//! overlapping and a GPU-bound frame runs at GPU speed with the warp pass
//! added. [`crate::gfx::FramePhases`] reports `latch_wait_us` (the wait)
//! and `latch_to_submit_us` (latch sample to the late submit). Measured on
//! the development machine (RTX 5080) by `latency_probe --preset medium`
//! at 2560x1440 over 300 frames: the warp pass costs 0.07 ms GPU,
//! latch-to-present CPU time is 0.09 to 0.21 ms, and the GPU idles 0.4 to
//! 1.0 ms per frame between the two halves while the CPU sees the scene
//! fence, latches and submits (the pass timer's "latch gap"). Camera
//! motion that arrives while the scene renders reaches the screen in the
//! same frame instead of the next. At 1280x720 (scene_check), an identity
//! latch reproduced the unwarped frame with mean diff 0.000/255 (max
//! 4/255), a 3-degree yaw matched a direct render at the latched pose to
//! 0.103/255 mean abs diff outside the newly exposed edge band, and a
//! 0.3 m strafe to 0.194/255.
//!
//! Limitations:
//!
//! - Rotation is exact; translation is only as good as the depth buffer.
//!   Pixels no source texel can land on (disocclusions beside foreground
//!   edges, content the camera turned toward that was never rendered) are
//!   filled from the previous warped output, then the background or the
//!   clamped edge; [`FrameWarpSettings::debug_holes`] tints them magenta.
//! - The UI is not warped. HUD elements stay put while the scene moves
//!   under them, which is usually what a HUD wants.
//! - Transparent surfaces warp with the depth behind them: they write no
//!   depth, so a blended surface is carried by the opaque surface it was
//!   composited over. The same applies to anything else the depth buffer
//!   does not describe, such as the sky (which warps correctly only
//!   because rotation is exact) and the clouds.
//! - A latch answering `None` shows the frame as rendered. Without a
//!   latch, or with warp off (the default), the frame is the ordinary
//!   single submission, unchanged.
//!
//! # Frame generation
//!
//! Frame generation raises the *presented* rate above the *real* rate
//! without holding any frame back. Real frames present the moment they
//! finish (with frame warp applied when that is on); between them, a
//! presenter thread re-projects the newest finished real frame to the
//! newest latched camera and presents the result, extrapolating dynamic
//! objects along the scene velocity buffer. Input latency is therefore
//! the real frame's latency — lower than an insertion model that waits
//! for the next real frame before showing a generated one — at the cost
//! of generated frames being predictions: accelerating objects smear,
//! disoccluded regions fill from history, and transparency warps with
//! the depth behind it (the same limits as frame warp, plus object
//! prediction error).
//!
//! Enable it with [`crate::gfx::Renderer::set_frame_generation`] and
//! [`FrameGenSettings`]; it needs the same view latch as frame warp and
//! stays inactive without one (or without timeline semaphores). How it
//! works:
//!
//! 1. The render thread copies each finished frame's post-chain colour,
//!    depth and velocity into a double-buffered snapshot ring in its own
//!    small submission after the scene half of the split submission, and
//!    renders the UI into a matching layer image in the late half (then
//!    composites that layer over the real frame as usual). Keeping the
//!    copies out of the scene submission means scene GPU work never
//!    waits on the presenter. Timeline semaphores publish both halves;
//!    the presenter waits them, so it never reads a snapshot mid-copy.
//!    The presenter signals a slot's `free` from its last generated
//!    submit on that slot, so the render thread's next copy into the
//!    slot waits on the GPU only, never on presenter-thread progress.
//! 2. The presenter thread (`dream-presenter`) paces generated frames
//!    inside the measured real interval — evenly by default
//!    ([`FramePacing::Even`]), or as soon as warped with
//!    [`FramePacing::AsSoonAsPossible`] — sampling the latch fresh for
//!    each one. Dynamic objects extrapolate by
//!    `dt_since_real / real_frame_dt` frames of velocity, stopping past
//!    [`FrameGenSettings::max_extrapolation_ms`]; the camera warp itself
//!    is the frame-warp gather (exact for rotation, depth-correct for
//!    translation) plus a wider nearest-depth seed search so displaced
//!    silhouettes are found. The UI layer is composited unwarped over
//!    every generated frame.
//! 3. Generated frames submit and present on a second queue from the
//!    same family when the device offers one (created at device
//!    creation with higher priority), so a generated frame never waits
//!    behind the scene submission; otherwise they submit on the main
//!    queue through the serial tracker. When the real frame presented
//!    direct-to-swapchain, the presenter composites the UI layer onto
//!    the generated frame direct-to-swapchain too, skipping the
//!    display-plus-present pass; otherwise the ordinary display path
//!    is used. The swapchain gains images while generation is on so
//!    the presenter finds free ones, and the presenter skips stale
//!    generations whose slot has already been superseded (a polite
//!    acquire-drain rather than stealing the render thread's next
//!    image).
//!
//! Costs, measured with `framegen_probe --visible --preset high` at
//! 2560x1440 on the development machine (RTX 5080, 360 Hz display),
//! real rate capped below the refresh rate with `--real-fps-cap`:
//! real 60.3 fps presents 125 fps at 2x and 191 fps at 3x; real
//! 90.4 fps presents 187 fps at 2x and 285 fps at 3x — in both cases
//! the real rate is unchanged from generation off, the present
//! interval standard deviation is 4-10% of its mean (FIFO and
//! MAILBOX), and no generation is skipped. Uncapped, MAILBOX
//! presents 558 fps at 2x and 802 fps at 3x against 304 fps
//! warp-only (real rate 274/258 fps, 10-15% below warp-only because
//! the extra generated GPU work lands on a saturated GPU); FIFO
//! presents at the 360 Hz refresh cap at 2x. The gather is the
//! frame-warp pass (0.07 ms GPU at that size camera-only;
//! extrapolation adds its seed search); a generated frame measures
//! 0.17 ms GPU span end to end, and latch-to-present on the
//! presenter is 0.13 to 0.26 ms in the capped runs. The presenter
//! thread raises the Windows timer resolution to 1 ms while it
//! runs: at the default 15.6 ms granularity its pacing wakes
//! overshoot their targets by several milliseconds and most
//! generations would be dropped as stale. `Renderer::frame_generation_stats`
//! reports the live counters (real/generated presented, present
//! interval mean and spread, generated CPU, latch-to-present and warp
//! times). [`FrameGenSettings::debug_tint_generated`] tints generated
//! frames cyan for eyeball verification. Without a latch, without
//! timeline semaphores, or with generation off (the default), frames
//! are the ordinary single submission, unchanged.
//!
//! The `frame_gen` case of `scene_check` verifies object
//! extrapolation: a frame with a moving cube and a yawing camera,
//! warped to t0 + dt/2 with and without extrapolation against a direct
//! render at t0 + dt/2, scored 6.1/255 mean abs diff on the cube's
//! silhouette with extrapolation against 15.4/255 without (outside the
//! exposed edge band: 0.75 against 1.19).
//!
//! # Cost
//!
//! Measured with the `preset_*` cases of `cargo run --release --bin
//! scene_check` on the development machine (NVIDIA GeForce RTX 5080) at
//! 1280x720 with TAA. Three GPU times are reported separately, each read from
//! the last frame of each case: the sun shadow cascades, the scene pass, and the
//! post-pass work (sky, fog, the transparent pass, AO, GI, reflections, TAA and
//! blit). Two full runs gave the ranges shown:
//!
//! | Preset | Shadow cascades | Scene pass | Post pass |
//! |--------|-----------------|------------|-----------|
//! | `low`    | 0.010 to 0.013 ms | 0.050 to 0.055 ms | 0.32 ms |
//! | `medium` | 0.023 ms          | 0.069 to 0.084 ms | 0.53 to 0.54 ms |
//! | `high`   | 0.025 to 0.027 ms | 0.081 to 0.082 ms | 0.74 to 1.25 ms |
//! | `ultra`  | 0.049 ms          | 0.085 to 0.087 ms | 1.82 to 2.21 ms |
//!
//! These are rough guidance for that machine, not a budget. The scene pass
//! barely changes with the preset because the test scene is small, and the
//! shadow passes are cheap at this scale. The post-pass range is the widest
//! and the least stable. The split between features was not measured
//! separately.
//!
//! Clouds add to the post pass (the cloud shadow map is recorded before the
//! scene pass). Measured by `scene_check`'s `clouds_timing` case (mean of the
//! last 60 frames) on the development machine with TAA, ground camera on the
//! horizon at 1280x720: 0.11 ms with clouds off, 0.40 ms with
//! [`CloudQuality::Low`], 0.45 ms with `Medium` and 0.48 ms with `High`.
//! Inside the layer at 1280x720: 0.12, 0.41, 0.49 and 0.54 ms. At 2560x1440
//! the horizon view measured 0.24 ms off and 0.83 to 1.02 ms with clouds on
//! across the qualities; inside the layer 0.26 ms off and 1.04 to 1.17 ms with
//! clouds on. At 1440p the fixed passes (env map, sky) vary by about 0.1 ms
//! between runs, more than the march differs between qualities. Measure on an
//! otherwise idle GPU: other GPU work inflates the full-resolution passes by
//! several milliseconds. Per pass at 720p the march is 0.035 to 0.10 ms by
//! quality and view, the resolve 0.10 to 0.22 ms, the panorama refresh about
//! 0.02 ms and the cloud shadow map about 0.002 ms; at 1440p the march is
//! 0.17 to 0.41 ms.
//! The view cost scales with render size and view steps; the panorama and the
//! shadow map are fixed-size.
//!
//! # Custom scene shaders
//!
//! A shader that draws into the scene pass writes three colour outputs, in
//! this order:
//!
//! - `@location(0)`: linear HDR colour;
//! - `@location(1)`: velocity, `prev_uv - curr_uv` in the offscreen targets'
//!   texture space, from the current and previous unjittered matrices;
//! - `@location(2)`: the surface encoding from `surface_encode` in
//!   `lighting.wgsl` (octahedral normal, roughness, and a class: 1 dielectric,
//!   2 or 3 metallic). Zero is reserved for "no surface", so a shader that
//!   writes it must write a non-zero class.
//!
//! Shadow passes need depth only. Check `ctx.pass()` (or
//! [`crate::gfx::DrawCtx::is_shadow_pass`]) and skip the colour work there; the
//! shadow pipelines have no colour attachments. A fragment that shades calls
//! `lighting_begin(frag_coord.xy)` first and then `lighting_eval(...)`, so the
//! screen-space noise and feedback reads use the right pixel.
//!
//! `lighting_eval` reads the sky environment map through set 3 bindings 8 (the
//! map) and 9 (its sampler), so a shader that includes the lighting module needs
//! no change for it. The binding table is on [`crate::lighting::Lighting`]. When
//! the atmosphere drives the lighting, the sky colours are irradiance over pi,
//! and diffuse ambient uses them through `sky_irradiance`.
//!
//! Transparent geometry has its own pass. When
//! [`crate::gfx::DrawCtx::has_transparent_pass`] is true (always, under
//! `render_scene`), draw alpha-blended geometry only when `ctx.pass()` is
//! [`ScenePass::Transparent`](crate::gfx::ScenePass::Transparent), and opaque
//! geometry only in `Main`. The transparent pipeline must blend colour and
//! mask both the velocity and the surface attachments to zero writes, as
//! [`crate::model::render::ModelRenderer`]'s transparent pipelines do. The
//! built-in vertex helpers ([`crate::gfx::DrawCtx::draw_indexed`] and the
//! pulled draws) do nothing in the transparent pass, because they bind the
//! opaque scene pipeline; `DrawCtx::raw` does not check the pass.
//!
//! # Local lights
//!
//! Besides the sun, a scene can carry local point and spot lights
//! ([`crate::lighting::LocalLight`]), set for the coming frames with
//! [`crate::gfx::Renderer::set_local_lights`](crate::gfx::Renderer::set_local_lights).
//! They shade by clustered forward shading: a compute pass before the scene
//! pass assigns each light to the clusters of a 16 x 9 x 24 froxel grid over
//! the render target (at most 128 lights per cluster, at most
//! [`MAX_LOCAL_LIGHTS`](crate::lighting::MAX_LOCAL_LIGHTS) lights in all),
//! and the forward shading adds each cluster's lights with the sun's GGX
//! BRDF and a windowed inverse-square falloff. Local lights also scatter in
//! the volumetric fog (scaled per light by its `volumetric` multiplier). They
//! are unshadowed unless ray-traced lighting is on; the shading routes every
//! light through a visibility hook the ray-traced pass will fill. With no
//! local lights set, nothing is allocated or dispatched for them. The light
//! records and cluster indices reach shaders at set 3 bindings 11 and 12
//! (see the binding table on [`crate::lighting::Lighting`]).
//!
//! # Known limitations
//!
//! - The default screen-space AO, GI and reflections only see what is on screen. Off-screen
//!   geometry neither occludes nor bounces light. GI has no off-screen bounce.
//!   Where a reflection ray leaves the screen or misses, the result falls back
//!   to the sky environment map (or the gradient with no atmosphere).
//! - The feedback is one frame late (see above).
//! - Impostors receive sun shadows but do not cast them. [`crate::world::World`]
//!   draws a mesh level in shadow passes instead.
//! - The cloud shadow map covers a 16 km square around the camera at 62.5 m a
//!   texel, with one sun path of 12 samples per texel. It is redrawn every frame.
//!   Clouds beyond the square, and shadows of geometry on clouds, are not
//!   modelled. Clouds do not shadow the sky or the sun's disk.
//! - The view clouds blend valid history with a weight of 0.94 (an effective
//!   history of about seventeen frames). The
//!   reprojection assumes each cloud point stays at its marched distance, so a
//!   cloud seen at a new parallax smears while the camera translates fast. Cloud
//!   motion has no velocity in the TAA buffers (sky velocity is rotation-only), so
//!   TAA does not correct it.
//! - Reflection misses use the sky environment map, a 256 x 128 panorama of the
//!   clouds refreshed a sixteenth of its texels per frame. It is not reprojected,
//!   so reflected clouds lag a translation and are blurrier than the view clouds.
//!   Local geometry does not show in it: the map is sky only, so a reflection
//!   that leaves the screen shows the sky where a building stands. With the
//!   atmosphere off, misses use the three-colour gradient.
//!   Enable RT reflections to trace registered local geometry outside the view.
//! - RT geometry is static and opaque: skinned and alpha-blended meshes are
//!   skipped, and alpha masks are treated as solid triangles. Instance transforms
//!   can move each frame, but mesh deformation is not traced. Secondary hits use
//!   flat triangle normals and material factors without textures or normal maps.
//!   GI gathers one diffuse bounce; there are no recursive specular reflections.
//!   The registration radius bounds which objects can cast secondary shadows or
//!   contribute to rays, and meshes outside it are absent. RT still has temporal
//!   convergence noise and the one-frame feedback delay.
//! - Inside the layer the cloud in front of a surface is treated as homogeneous
//!   between the front and back distances, so the in-scatter of a short path
//!   is an approximation of the marched radiance.
//! - Skinned meshes use the simple non-PBR path ([`crate::model::render::ModelRenderer::draw`]).
//!   [`crate::model::render::ModelRenderer::draw_pbr`] and its instanced form
//!   skip them.
//! - Occlusion culling under fast camera motion relies on bounds inflation
//!   (three times the camera motion plus a quarter of the radius). Without it,
//!   silhouettes show slivers, which the `world_check` culling diff measures.
//! - Alpha-blended surfaces are not fogged. The transparent pass runs after
//!   fog, so the fog integral never sees them. A blended surface is drawn over
//!   the fogged opaque scene, and the fog it would carry is missing.
//! - Alpha-blended pixels keep the motion vectors and surface data of the
//!   opaque surface behind them, so TAA reprojects a blended pixel with the
//!   background's motion. Screen-space AO, GI and reflections see the blended
//!   colour, but the depth and surface data behind it.
//! - LoD crossfades are dithered, not blended: the mesh and the impostor each
//!   keep a per-pixel share of the object, so there is no see-through halo and
//!   both write depth, velocity and surface. The fade is a stipple until TAA
//!   or FSR integrates it. Without temporal AA the stipple stays visible on
//!   the crossfading band.

mod atmosphere;
mod clouds;
mod fog;
mod frame_gen;
mod settings;
mod shadows;
mod warp;

pub use atmosphere::{
    AtmosphereModel, AtmosphereSettings, SKY_ENV_MIPS, SKY_ENV_SIZE, SKYVIEW_SIZE,
    sky_env_direction, sky_env_uv, sky_view_direction, sky_view_uv,
};
#[cfg(not(target_os = "macos"))]
pub(crate) use atmosphere::{
    MULTISCATTER_SIZE, PlanetKm, SKY_IRRADIANCE_SCALE, TRANSMITTANCE_SIZE,
};
pub use clouds::{CloudQuality, CloudSettings};
#[cfg(not(target_os = "macos"))]
pub(crate) use clouds::{
    MAX_MARCH_DISTANCE, PANORAMA_SIZE, PANORAMA_STEPS, PANORAMA_STRIDE, quality_params,
    refresh_offset,
};
pub use fog::{FogResolution, FogSettings};
pub use frame_gen::{FrameGenSettings, FrameGenStats, FramePacing};
pub use settings::{
    AoSettings, GiSettings, IndirectQuality, OcclusionSettings, RayTracingSettings,
    ReflectionSettings, RenderSettings, ShadowFilter, ShadowSettings, TaaSettings, Tonemap,
};
#[cfg(not(target_os = "macos"))]
pub(crate) use shadows::{CascadeFit, fit_cascades};
pub use warp::FrameWarpSettings;
