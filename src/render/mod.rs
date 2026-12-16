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
//! rendering, [`AaMode::Fsr`](crate::settings::AaMode::Fsr) or
//! [`AaMode::Dsr`](crate::settings::AaMode::Dsr) when upscaling, or
//! [`AaMode::Drr`](crate::settings::AaMode::Drr) for path-traced frames.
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
//! # Sun shadow cache
//!
//! Each sun-shadow cascade layer caches what it holds: its fitted light
//! matrix, the sun direction bits and the scene content hash. A scheduled
//! layer re-renders only when one of those changes (far-cascade staggering
//! still applies); when nothing changed the frame records no shadow pass and
//! no barrier for that layer, and untouched layers stay readable. When every
//! layer is clean the shadow stage emits no GPU work.
//!
//! [`crate::world::World`] hashes every active instance's model, shadow level,
//! culling state and transform, and supplies `None` while any active instance
//! is animating (deforming vertices cannot be hashed cheaply), which disables
//! the cache for that frame. Direct [`crate::gfx::Renderer::render_scene`]
//! callers also run without a hash, so custom draw callbacks always render.
//! Geometry added through [`crate::world::World::render_with`]'s extra callback
//! is not part of the hash: call [`crate::gfx::Renderer::invalidate_shadows`]
//! when it moves or changes shape. Camera motion changes the cascade fits, so
//! the map follows the camera.
//!
//! # Ray-traced shadows
//!
//! Direct-light shadows can also be ray-traced: set
//! [`RayTracingSettings::shadows`] to a [`RtShadowSettings`] (presets
//! [`RtShadowSettings::low`], [`RtShadowSettings::medium`] and
//! [`RtShadowSettings::high`]) and the sun and local point/spot lights test
//! visibility with ray queries against the same acceleration structures,
//! inline in the forward scene pass. Dream shades forward and has no depth
//! prepass, so there is no screen-space shadow mask; the rays leave from each
//! shaded point, offset by [`RtShadowSettings::normal_bias`] plus
//! [`RtShadowSettings::distance_bias`] times the camera distance.
//!
//! The sun term traces toward the sun (averaged over
//! [`RtShadowSettings::soft_samples`] directions in a cone of
//! [`RtShadowSettings::sun_angular_radius_deg`] when soft), falling back to
//! the cascade shadow beyond [`RtShadowSettings::sun_max_distance`] only when
//! a cascade map was rendered; with cascades skipped, RT sun shadows stay at
//! full strength at every distance (they do not fade out). Disc directions
//! below the surface horizon count as occluded instead of being traced, which
//! avoids self-intersection speckle and softens terminator penumbrae. Local
//! lights trace only the [`RtShadowSettings::max_local_shadow_rays`] lights
//! with the largest unshadowed luminance contribution at the pixel among
//! those whose record asks for shadows, skipping contributions below
//! [`RtShadowSettings::local_min_contribution`]; soft local shadows sample
//! the light's source radius with the same horizon check. Soft patterns rotate
//! with the frame index and integrate under temporal AA, like the cascade
//! filter noise. The raster cascade filter picks the cascade covering a point
//! by camera view depth against each slice's far plane (`cascade_params.z`)
//! instead of projecting every cascade, skips shadow lookups when strength is
//! zero, and far cascades are staggered in every preset (cascade 2 every other
//! frame, cascade 3 every fourth).
//!
//! Pipelines are built once per device: on a ray-tracing device the built-in
//! PBR and impostor pipelines carry the ray-query lighting variant (set 3
//! binding 13, the scene TLAS, bound per frame slot with a dummy structure
//! when no scene is registered), and the `LightingFrame` RT fields gate the
//! tracing at runtime. With RT shadows off the output is identical to the
//! stub variant every shader gets from [`crate::lighting::SHADER`]. The TLAS
//! is built whenever RT shadows are on, even with reflections and ambient
//! off, and [`crate::world::World`] registers its mesh levels for shadow
//! rays exactly as for reflections; manual owners register through
//! [`crate::gfx::Renderer::ray_tracing_scene_mut`] as usual.
//!
//! With [`RtShadowSettings::skip_cascades`] on (the default) and RT sun
//! shadows tracing, the cascade passes are skipped unless volumetric fog or
//! god rays are on, because both sample the cascade map directly and do not
//! trace. Even when the map is kept for them, `skip_cascades` keeps RT sun
//! visibility at full strength at every distance (it does not fall back to the
//! cascades). If no instances are registered the RT trace is gated off and the
//! cascades (when configured) shadow the sun as before.
//!
//! Limitations: traced geometry is opaque, so alpha masks cast as solid
//! triangles; occluders are limited to the
//! [`RayTracingSettings::distance`] registration radius; impostor cards are
//! not traced (they receive RT shadows at their reconstructed positions,
//! and a `World` impostor's mesh level is what casts). Measured scene-pass
//! GPU time on the primary dev machine (RTX 5080, `scene_check`, minimum of
//! three runs; the machine had about 15 of 16 GB of VRAM in use by other
//! jobs, which did not move the repeats): at 1280x720 the cascade baseline
//! is 0.033 ms plus 0.020 ms of cascade rendering, hard RT sun is 0.042 ms
//! plus 0.045 ms for the TLAS build interval, 4-sample soft sun is 0.099 ms,
//! and RT local shadows over the 68-light night scene are 0.654 ms against
//! 0.242 ms unshadowed. At 2560x1440 the same numbers are 0.118 + 0.030,
//! 0.137 + 0.049, 0.378 (one contended run reached 0.890) and 2.051 against
//! 0.752 unshadowed. The TLAS rebuild is the fixed cost; the rays scale with
//! pixels and traced lights.
//!
//! # Path tracing
//!
//! [`PathTracingSettings`] enables multi-bounce path-traced indirect
//! lighting: recursive paths with next-event estimation at every bounce
//! (sun plus sampled local lights, shadow-tested), emissive hits, Russian
//! roulette, and both a diffuse (cosine) and a specular (GGX VNDF)
//! estimator per sample. The real-time estimator traces at
//! [`PathTracingSettings::resolution_scale`], accumulates temporally with
//! depth-checked reprojection, then a-trous filters spatially guided by
//! depth, normal and roughness, and publishes through the same feedback
//! bindings as the AO/GI and reflection chains, one frame late like them.
//! While it is on it supersedes the screen-space and ray-traced AO, GI and
//! reflection passes: those chains are neither allocated nor dispatched,
//! and ambient occlusion comes from the paths. Ray-traced direct shadows,
//! when configured, still shade direct light.
//!
//! Real-time mode adds two variance controls that the reference deliberately
//! does not run, so the reference stays an unbiased ground truth. First,
//! path-space roughness regularization (Kaplanyan & Dachsbacher 2013; OPSR
//! 2021): secondary vertices add 0.02 to alpha = roughness^2 per path depth,
//! which bounds the GGX peak of secondary sun and local-light NEE at smooth
//! metal hits, the source of extreme metal fireflies, while barely changing
//! rough surfaces. Second, first-hit screen-space radiance reuse: when the
//! first hit of a traced leg agrees with this frame's linear depth, it reads
//! the forward pass's lit colour instead of shading and tracing further (the
//! same idea as the RT reflection trace). The temporal pass clips the
//! specular history to 1.5 sigma of the current neighbourhood (SVGF-style
//! variance clipping, floor 0.015) and the a-trous passes filter both
//! estimates guided by depth, normal and roughness.
//!
//! [`PathTracingMode::Reference`] instead traces full primary rays from
//! the unjittered camera and accumulates the running mean (rgba32f) while
//! the camera, environment, lights and traced instance contents are
//! unchanged; the mean replaces the forward-shaded frame at the blit, so
//! the normal tonemap applies and UI is unaffected. It resets on camera
//! or scene signature change (including a moved traced instance at the
//! same instance count), a history reset, or a settings change.
//!
//! Limitations: secondary hits shade from the material factors stored at
//! registration (base colour, roughness, metallic, emissive), with
//! interpolated vertex normals where the mesh registered them
//! ([`crate::gfx::RayTracingScene::add_mesh_with_normals`]; `World` and
//! model meshes supply them) and the flat triangle normal otherwise;
//! textures and normal maps are not sampled at secondary hits in either
//! mode. In reference mode the primary hit substitutes the rasterized
//! G-buffer normal when the traced distance agrees with the linear
//! depth, so primary shading keeps interpolated normals, and a primary
//! miss samples the same sky the forward sky pass draws (the sky-view
//! LUT with horizon haze and the sun disk, when the atmosphere is on),
//! so the whole reference frame is comparable to the real-time frame.
//! The sun is a delta direction for NEE, so its MIS weight against BSDF
//! sampling degenerates to 1 (local lights sampled for NEE are
//! reweighted by the uniform choice); escaped BSDF rays after a vertex
//! that estimated the sun sample the sky just outside the sun disk, so
//! the disk is never counted twice (the atmosphere environment map
//! itself carries no disk term — it is sky-view LUT radiance plus the
//! night floor — which the glossy-floor check confirms: toggling the
//! exclusion changes no pixel). Registration uses
//! [`RayTracingSettings::distance`] when ray tracing is also on, or its
//! default when it is not; see [`PathTracingSettings`].
//!
//! Measured against the reference (`scene_check`, mean abs diff inside
//! the frame, /255): real-time path tracing 1.260 and the one-bounce RT
//! path 2.438, down from 3.571 and 4.904 before the
//! primary sky matched the sky pass (the grey horizon band in the
//! reference accounted for most of the gap). The white furnace stays at
//! 0.00% relative error. With first-hit reuse, the default 1280x720
//! `pt_realtime` path-tracing pass measured 0.072 to 0.075 ms against
//! 0.076 ms before it, within GPU timing noise.
//!
//! Measured path-tracing pass GPU time on the primary dev machine
//! (RTX 5080, `scene_check --only pt_costs`, 1 sample per pixel, minimum
//! of three runs at 1440p; 1440p scale-1.0 repeats varied widely with GPU
//! clocks in the hidden window): at 1280x720, resolution scale 0.5 gives
//! 0.053 / 0.228 / 0.223 ms at 1 / 3 / 5 bounces and scale 1.0 gives
//! 1.296 / 1.341 / 1.341 ms. At 2560x1440, scale 0.5 gives 0.187 / 1.400 /
//! 0.586 ms and scale 1.0 gives 0.721 / 0.851 / 0.877 ms (maxima up to
//! about 12 ms). GPU clocks in the hidden window move these numbers a lot: a
//! later run of the 1280x720 grid on the same machine measured 0.060 / 0.087 /
//! 0.097 ms at scale 0.5 and 0.193 / 0.213 / 0.221 ms at scale 1.0. Bounce
//! count matters little in this open test scene because most paths terminate
//! against the sky after one or two hits; resolution scale and samples per
//! pixel dominate.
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
//!    Skipped when ray-traced sun shadows trace and neither fog nor god rays
//!    need the map (see the ray-traced shadows section).
//! 2. **Scene pass** ([`ScenePass::Main`](crate::gfx::ScenePass::Main)): opaque
//!    and alpha-masked geometry is drawn into the scene colour, velocity and
//!    surface attachments and the depth buffer. Alpha-blended geometry waits for
//!    step 8.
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
//! 7. **God rays** ([`RenderSettings::god_rays`]): screen-space or shadow-cascade
//!    volumetric sun shafts, added over the sky, fog and opaque geometry; see
//!    the god-rays section.
//! 8. **Transparent pass** ([`ScenePass::Transparent`](crate::gfx::ScenePass::Transparent)):
//!    alpha-blended geometry is composited over the sky, fog and god rays. It loads
//!    colour, velocity, surface and depth, tests depth without writing it, and
//!    writes colour only. Begun only when something draws in it. It runs after
//!    fog, so blended surfaces are not fogged (see the limitations).
//! 9. **AO and GI** ([`RenderSettings::ao`], [`RenderSettings::gi`],
//!    [`RenderSettings::indirect_quality`]): a horizon march over the depth and
//!    surface data, or a scene ray query when RT ambient is enabled.
//! 10. **Reflections** ([`RenderSettings::reflections`]): a screen-space trace of
//!     the current scene's lit colour, denoised over time and space.
//!     RT reflections replace the screen trace with a scene ray query.
//!     Steps 9-10 are skipped while path tracing is on ([`RenderSettings::path_tracing`]),
//!     which replaces both; in reference mode it also replaces step 12's
//!     source image (see the path-tracing section).
//! 11. **Anti-aliasing**: native TAA ([`RenderSettings::taa`]), FSR 3.1 or DSR
//!     upscaling, or DRR with path tracing, chosen by [`crate::settings::AaMode`].
//! 12. **Tone curve and blit** ([`RenderSettings::tonemap`],
//!     [`RenderSettings::exposure`], [`RenderSettings::dither`]) to the
//!     swapchain.
//! 13. **UI**: the [`crate::ui`] frame is drawn last, on top.
//!
//! Linear depth is recorded at the start of the post work, before the sky and
//! the clouds, because the view clouds read it per pixel. It is full resolution
//! whenever the clouds or god rays are on.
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
//! horizon at 1280x720, fair weather, with other GPU work resident (the best
//! of several runs; single runs vary by up to 2x on a busy GPU): 0.11 ms with
//! clouds off, 0.56 ms with clouds on at `Medium` and 0.62 ms at `High`.
//! Inside the layer at 1280x720: 0.12 ms off, 0.61 ms `Medium` and 0.67 ms
//! `High`. At 2560x1440 the horizon view measured 0.24 ms off and 1.49 to
//! 1.74 ms with clouds on; inside the layer 0.26 ms off and 1.83 to 2.10 ms
//! with clouds on. Per pass at 720p `Medium` on the horizon the march is
//! 0.12 ms, the resolve 0.12 ms, the cloud environment map (which absorbs
//! the panorama refresh's execution) 0.18 ms and the cloud shadow map under
//! 0.01 ms. Each extra thick
//! layer in view adds a march of its own; a sheet layer (thinner than 1500 m)
//! costs three density samples per pixel, an ice sheet one. Other GPU work inflates the
//! full-resolution passes, so measure on an idle GPU.
//! The view cost scales with render size and view steps; the panorama and the
//! shadow map are fixed-size.
//!
//! # Clouds: layers, weather and transitions
//!
//! [`CloudSettings`] holds up to four independent layers
//! ([`MAX_CLOUD_LAYERS`], each a [`CloudLayer`]), ordered low to high plus a
//! spare. Every layer has its own altitude, thickness, type default, coverage,
//! density, scale, detail, wind, evolution, stretch, curl, tint and weather
//! settings, and the march composites them in ray order, so the camera can sit
//! below, between or above them: looking down on a low deck from an aircraft
//! works, with the high layers above the camera composited behind it. A layer
//! at coverage `0` is skipped and costs nothing. Layers thinner than 1500 m
//! (cirrus, altostratus, thin altocumulus) render as a sheet: the mean density
//! of three heights where the ray crosses the layer's mid-height, integrated
//! over the path through the layer, which cannot streak at grazing angles.
//! Thicker
//! layers are marched with steps capped by both the quality budget and the
//! layer's noise scale. Sun shadowing and the light march account for every
//! layer, so high decks dim the low ones (cloud-on-cloud shadows), and the
//! cloud shadow map multiplies all layers. Deep inside thick decks a diffuse
//! transmission term carries the sunlight the scattering octaves lose, so an
//! overcast base reads grey rather than sky-blue.
//!
//! The density follows the Horizon Zero Dawn cloud model (Schneider,
//! SIGGRAPH 2015). A 128-cubed base volume holds a Perlin-Worley shape (Perlin
//! fbm remapped onto Worley cells, then dilated by a low-frequency Worley fbm)
//! equalised through a normal CDF, so a coverage threshold of `1 - c` keeps
//! about `c` of the volume, plus 4-, 8- and 16-cell Worley fbm channels. A
//! 32-cubed detail volume holds a Worley erosion fbm and a tiling curl-noise
//! field. Per sample: coverage is applied as a remap (clouds grow outward from
//! their cores as it rises), scaled by the cloud-type height profile so each
//! cloud's cross-section tapers into lumpy domes toward its top; the
//! curl-warped detail fbm then erodes the body relative to its peak density
//! (as-is at the base for wisps, inverted above it for packed billows), and
//! density rises with altitude. The density ramp is left soft: a saturated
//! interior shades like a solid (plaster-like light with a hard terminator),
//! while density varying through the body gives the soft, mottled light of
//! real cloud. The noise's vertical axis is altitude in the layer, so it
//! follows the planet's curvature, and its vertical period never exceeds
//! twice the layer thickness, so a deck varies through its depth instead of
//! reading as an extruded 2D pattern. Sheet layers average three heights, so
//! their cloudlets thin smoothly toward their rims.
//!
//! Sheets based at 4.5 km or higher are ice cloud (cirrus, cirrostratus),
//! which the paper draws not by marching but as scrolling 2D textures of soft
//! haze laced with fine fibres. They are built procedurally in a frame along
//! and across the layer's wind: bands of the base shape stretched along the
//! wind with edges broken up by the smooth curl noise (no billowing outline),
//! gathered into fields by a low-frequency coverage scale; fibres of the curl
//! field about 8x longer than wide in three octaves plus a crossing family,
//! gently bent by the layer's curl, which also fray each band's rim into
//! trailing strands; and small brighter tufts. Ice is far thinner than water
//! cloud (a veil the sky shows through), takes one density sample and one
//! light sample, has no powder or core darkening, and its fibres fade into a
//! smooth veil as the pixel footprint (grown toward the horizon) widens past
//! them. The fibres are left out of cloud-on-cloud dimming and the shadow
//! map, which see only the bands.
//!
//! Lighting follows the same paper: Beer's law over a light march of up to six
//! cone samples (widening toward the sun) plus one long-range sample, the
//! dual-lobe Henyey-Greenstein phase with scattering octaves, the "powdered
//! sugar" darkening of the near-surface interior (`1 - exp(-2 tau)`, faded as
//! the view turns toward the sun), rain absorption that darkens wet bases,
//! and ambient light that grows with height in the cloud. Ambient also
//! darkens with depth inside the cloud's base shape (Nubis's "dimensional
//! profile"), so crevices between billows and cloud cores read darker than
//! their thin rims. The light cone's first steps are short (25 to 60 m) so
//! billows shadow their neighbours. The diffuse transmission term is weighted
//! by coverage, because isolated cumulus lose light through their sides.
//!
//! The noise frame is rotated 0.55 rad off the world axes so the 4-cell base
//! tile does not read as a square grid. The erosion's billows are 28 to 110 m
//! across near the camera; where a pixel spans more than about 1.5 detail
//! texels the erosion switches to a copy at a quarter of the frequency, so
//! distant clouds keep billows the screen resolves instead of moire, and it
//! fades out between `scale * 0.02` and `scale * 0.05` of ray step, so far
//! samples fetch less and stay stable instead of aliasing into grit. The
//! light march takes full detail on its first two steps and base shape after
//! that (base shape only once the view ray is 15% opaque, and always in the
//! panorama), upper-layer cloud-on-cloud transmittance
//! and shadow-map samples for higher layers use base shape only, and a higher
//! layer whose coverage is below 0.06 is skipped. The default
//! [`CloudSettings::fair_weather`] cumulus layer uses coverage 0.2, weather
//! scale 50 km, density 1.35, scale 9 km, detail 0.55, curl 0.3 and thickness
//! 2.5 km, with the faint cirrus layer at coverage 0.085 and density 0.16,
//! leaving broad clearings and clustered towers instead of a dense uniform
//! field.
//!
//! The weather map decides where clouds are; the 3D noise only carves detail
//! inside it. Per layer, a tileable 2D map in world XZ (coverage, cloud type,
//! wetness, top variation) is read at the layer's `weather_scale`, drifting
//! with `wind` and evolving with `evolution`; `weather_amount` sets how
//! strongly it drives coverage and type against the layer defaults. Without a
//! developer map the renderer uses [`CloudWeatherMap::procedural`], baked once
//! on the CPU and read with one texture fetch per march sample, so the weather
//! is exact at every sample. Developers can supply their own RGBA map
//! ([`CloudWeatherMap`]: R coverage, G type, B wetness, A top variation; start
//! from the procedural one and paint over it), or override regions with
//! [`WeatherCell`]s — position, radius, falloff, coverage, type and density in
//! world XZ. Cells reshape the marched layers; on sheet layers they only clear
//! coverage, so a storm cell does not fill a cirrus sheet. Move a cell each
//! frame to roll a storm in; a coverage-`0` cell burns a clear patch.
//!
//! Cloud type runs `0` (stratus) to `1` (cumulonimbus) — see [`CloudType`] for
//! named values. The height profile blends by type: flat sheet, rooted dome,
//! or dense column with an anvil shelf; a height gradient keeps bases solid
//! and flat while billows carve the tops and fine noise wisps the bases.
//! Presets: [`CloudSettings::fair_weather`] (scattered cumulus plus faint
//! cirrus, the default), [`CloudSettings::cumulus_congestus`],
//! [`CloudSettings::stratocumulus`], [`CloudSettings::overcast`] (stratus plus
//! altostratus), [`CloudSettings::altocumulus`], [`CloudSettings::cirrus`],
//! [`CloudSettings::wispy`], [`CloudSettings::storm`] (cumulonimbus with
//! anvil, dark bases) and [`CloudSettings::sea_of_clouds`] (a dense low deck
//! with altostratus above, for flying over).
//!
//! Everything is live: assign new settings any frame, no rebuild. Blend two
//! weather states with [`CloudSettings::lerp`] or drive them with
//! [`CloudWeatherTransition`]. Colour knobs sit at the top level: `albedo`,
//! `sun_tint`, `ambient_tint`, `powder`, the phase lobes (`phase_forward`,
//! `phase_back`), the multiple-scattering octaves (`scatter_octave2`,
//! `scatter_octave3`, `scatter_attenuation`), the silver lining and ambient
//! scales, plus `precipitation` (darker bases) and `storm_darkening`.
//!
//! ```no_run
//! # fn drive(renderer: &mut dream::gfx::Renderer, dt: f32) {
//! use dream::render::{CloudSettings, CloudWeatherTransition, RenderSettings, WeatherCell};
//! // A storm cell rolls in over twenty seconds while the sky darkens.
//! let mut transition = CloudWeatherTransition::new(
//!     CloudSettings::fair_weather(),
//!     CloudSettings::storm(),
//!     20.0,
//! );
//! let mut storm_cell = WeatherCell::new([-30_000.0, -40_000.0], 25_000.0);
//! storm_cell.cloud_type = 1.0;
//! // each frame:
//! let mut clouds = transition.advance(dt);
//! storm_cell.position[0] += 400.0 * dt;
//! clouds.weather_cells = vec![storm_cell.clone()];
//! let mut settings = RenderSettings::medium();
//! settings.clouds = Some(clouds);
//! renderer.set_render_settings(settings);
//! # }
//! ```
//!
//! Migration from the flat single-layer settings: `coverage`, `density`,
//! `base_altitude`, `thickness`, `scale`, `detail`, `wind` and `evolution`
//! moved into `layers[0]` (and the other layers); `silver_lining`, `ambient`,
//! `quality` and `shadow_strength` stayed at the top level. For example,
//! `settings.coverage = 0.7` becomes `settings.layers[0].coverage = 0.7`.
//! `clouds: None` remains pixel-identical to the pre-layered renderer.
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
//! no change for it. Binding 13 is the scene TLAS the ray-query variant traces
//! shadow rays against (see the ray-traced shadows section); the public
//! `SHADER` stub never reads it. The binding table is on
//! [`crate::lighting::Lighting`]. When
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
//! are shadowed only when ray-traced shadows are on (see above); the shading
//! routes every light through a visibility hook that traces in that case. With no
//! local lights set, nothing is allocated or dispatched for them. The light
//! records and cluster indices reach shaders at set 3 bindings 11 and 12
//! (see the binding table on [`crate::lighting::Lighting`]).
//!
//! # God rays
//!
//! [`RenderSettings::god_rays`] enables sun shafts with two modes, both off in
//! every preset and allocated only while set. [`GodRaySettings`] exposes the
//! artistic controls: `intensity` and `color` tint the added light (the sun
//! colour is multiplied in), `density` sets shaft opacity or extinction,
//! `anisotropy` sets the Henyey-Greenstein phase (positive values brighten the
//! shafts when looking toward the sun), `occlusion` blends the sun shadow
//! toward lit, `sun_size` widens the shaft penumbra, `steps` sets the sample
//! count and `resolution` picks full, half or quarter working size.
//!
//! - [`GodRayMode::ScreenSpace`] builds a sun-visibility mask from the depth,
//!   cascade shadow map and cloud shadow map (sky is open; surfaces carry their
//!   shadowed visibility, dimmed), then radially blurs it toward the sun's
//!   screen position with a depth test that keeps light behind a near receiver
//!   from bleeding onto it. `decay` sets the radial falloff per step. No
//!   atmosphere or fog is needed, and the shafts fade out as the sun leaves the
//!   screen.
//! - [`GodRayMode::Volumetric`] marches each view ray from the camera to the
//!   scene surface (or `max_distance`) through the cascade shadow map and cloud
//!   shadow map, with extinction `density` (1/m), height falloff
//!   `height_falloff` above `base_height`, phase `anisotropy` and `steps`
//!   slices. A temporal pass reprojects the previous frame's shafts with the
//!   surface velocity (weight `history_weight`), depth-checked and clamped to
//!   the current neighbourhood. It handles the sun off screen and real depth
//!   occlusion between objects, and normally runs together with fog.
//!
//! Both modes add their result with a fullscreen blend after the sky and fog and
//! before the transparent pass, so alpha-blended surfaces draw over the shafts.
//! Turning god rays on makes the shared linear depth run at full resolution.
//!
//! # Volumetric fog and fog volumes
//!
//! The fog ([`FogSettings`]) is a view-aligned froxel volume: an inject pass
//! shades each froxel (sun with shadows, sky ambient, local lights, animated
//! noise), an integrate pass accumulates it front-to-back, and the apply pass
//! blends it over the scene, continuing past the volume with the closed-form
//! height-fog integral. Beyond the presets, [`FogSettings`] exposes the
//! froxel [`FogSettings::resolution`], the slice-distribution exponent
//! ([`FogSettings::slice_exponent`], `1` is the exponential mapping), the
//! temporal reprojection weight ([`FogSettings::history_weight`]), the sky
//! path continuation ([`FogSettings::sky_path_factor`]), the global
//! local-light scattering multiplier
//! ([`FogSettings::local_light_scatter`]), phase anisotropy and the global
//! fog noise. All four new knobs default to the values that used to be
//! hard-coded, so existing settings render unchanged.
//!
//! On top of the global (height) fog, a scene can carry local fog volumes
//! ([`FogVolume`]): a smoky room, a mist pool, steam from a vent, a glowing
//! haze. Set them with
//! [`crate::gfx::Renderer::set_fog_volumes`](crate::gfx::Renderer::set_fog_volumes)
//! (at most [`MAX_FOG_VOLUMES`] of them); they render only while the fog
//! setting is on, and with none set nothing is allocated or dispatched for
//! them. Volumes ADD density where they overlap (there is no priority or
//! blend order). Each volume is a box or an ellipsoid with a rotation, a
//! peak extinction, an albedo for the sun/ambient/local-light scattering
//! (lit exactly like the global fog, sun shadow included), an unlit
//! emission per metre of density for glowing haze, an edge falloff as a
//! fraction of its extent, animated 3D noise (strength, scale and wind
//! speed, driven by scene time), and a height falloff from its bottom.
//!
//! On the GPU the inject pass culls volumes per workgroup: each 8x8
//! workgroup tests its froxel footprint's world AABB against every volume's
//! AABB (all threads compute the same box, so no reduction is needed) and
//! only overlapping volumes get the full shape evaluation per froxel.
//! Temporal reprojection discounts the history where a volume moved: the
//! fresh extinction is compared with the reprojected history and the
//! history weight decays where they disagree, so a moving volume does not
//! smear along its motion while a static one keeps the full smoothing.
//! Changing the volume count resets the fog history for one frame.
//!
//! Measured on the development machine (RTX 5080, with other GPU work
//! resident: about 15.1 of 16.3 GB VRAM in use by other jobs) with the
//! `fog_volumes` case of `scene_check` (medium fog grid 160x90x64) over a
//! grid of small volumes, `fog inject` pass GPU time, minimum and median
//! of three runs each: at 1280x720, 0.029 ms with no volumes, 0.052 ms
//! with 8, 0.151 ms with 64 and 0.512 to 0.523 ms with 256; at 2560x1440,
//! 0.031 ms, 0.055 ms, 0.156 to 0.158 ms and 0.530 to 0.531 ms. The inject
//! cost barely moves with render resolution because the froxel grid is
//! fixed-size (the apply pass is the resolution-scaling part). A scene
//! that keeps its volumes small pays only for the workgroups they overlap.
//!
//! Limitations: volumes are sampled at froxel centres only, so a volume
//! thinner than a froxel slice can alias or miss between slices (keep
//! volumes at least a slice thick at their distance, or raise the fog
//! resolution); there is no self-shadowing of one volume by another (the
//! sun term uses the shadow map only, as for the global fog); alpha-blended
//! geometry drawn after the fog is not fogged by volumes either (see the
//! limitations below); and the analytic continuation past the fog volume
//! knows only the global height fog, never the volumes, so a volume that
//! extends past [`FogSettings::distance`] is cut off there.
//!
//! # Known limitations
//!
//! - The default screen-space AO, GI and reflections only see what is on screen. Off-screen
//!   geometry neither occludes nor bounces light. GI has no off-screen bounce.
//!   Where a reflection ray leaves the screen or misses, the result falls back
//!   to the sky environment map (or the gradient with no atmosphere). The
//!   horizon march sums the cosine-lobe sector weights in closed form and
//!   samples only set bits; the reference AO check stays within its tolerance.
//!   Screen-space reflections trace one deterministic mirror ray below GGX
//!   alpha 0.005 (roughness 0.0707) and `samples` visible-normal GGX rays
//!   above it, march uniformly in
//!   screen space with sub-texel binary refinement, then apply a variance-
//!   and motion-aware temporal filter and a roughness-aware spatial filter.
//!   Thin geometry between coarse steps can still be missed.
//! - God rays need the cascade shadow map for shadowed shafts: with shadows off
//!   they show only the cloud-shadowed mask (screen space) or unshadowed
//!   in-scatter (volumetric). Volumetric mode is temporally reprojected with
//!   the surface velocity, so fast motion raises the fresh-frame weight and
//!   can show short-lived bits of noise; it does not scatter from local lights.
//!   Screen-space mode fades out when the sun is off screen and cannot show
//!   depth-correct occlusion beyond its depth test.
//! - The feedback is one frame late (see above).
//! - Impostors receive sun shadows but their cards do not cast them.
//!   [`crate::world::World`] draws a mesh level in shadow passes instead, and
//!   registers that mesh level in the TLAS, so a traced shadow is cast by the
//!   mesh even while the card is on screen.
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
//!   material factors without textures or normal maps (flat triangle normals in
//!   the one-bounce RT passes; interpolated vertex normals in path tracing where
//!   the mesh registered them).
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
pub use clouds::{
    CloudLayer, CloudQuality, CloudSettings, CloudType, CloudWeatherMap, CloudWeatherTransition,
    MAX_CLOUD_LAYERS, MAX_WEATHER_CELLS, WeatherCell,
};
#[cfg(not(target_os = "macos"))]
pub(crate) use clouds::{
    MAX_MARCH_DISTANCE, PANORAMA_SIZE, PANORAMA_STEPS, PANORAMA_STRIDE, quality_params,
    refresh_offset,
};
#[cfg(not(target_os = "macos"))]
pub(crate) use fog::FogVolumeRecord;
pub use fog::{FogResolution, FogSettings, FogVolume, FogVolumeShape, MAX_FOG_VOLUMES};
pub use frame_gen::{FrameGenSettings, FrameGenStats, FramePacing};
pub use settings::{
    AoSettings, GiSettings, GodRayMode, GodRayResolution, GodRaySettings, IndirectQuality,
    OcclusionSettings, PathTracingMode, PathTracingSettings, RayTracingSettings,
    ReflectionSettings, RenderSettings, RtShadowSettings, ShadowFilter, ShadowSettings,
    TaaSettings, Tonemap,
};
#[cfg(not(target_os = "macos"))]
pub(crate) use shadows::{CascadeFit, fit_cascades};
pub use warp::FrameWarpSettings;
