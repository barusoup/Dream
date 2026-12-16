//! Pre-scene work: the TLAS build, the cloud shadow map, the sun shadow
//! cascades, and the lighting block setup.

use super::super::{DrawCtx, Renderer};
use super::{FrameRecord, SceneRequest};
use crate::camera::Camera;

impl Renderer {
    /// TLAS build, cloud shadow map, sun cascades, and the lighting block
    /// the main pass reads. The cloud shadow is kept on the record for the
    /// sky and fog passes.
    pub(super) fn pre_scene(
        &mut self,
        record: &mut FrameRecord,
        camera: &Camera,
        scene: Option<&SceneRequest<'_>>,
        draw: &mut dyn FnMut(&mut DrawCtx<'_>) -> usize,
    ) {
        let device = record.device.clone();
        let cmd = record.cmd;
        let frame = record.frame;
        let scene_enabled = record.scene_enabled;
        // Content hash for this frame's shadow-cascade cache (set by World
        // just before render_scene; `None` for direct render_scene callers).
        let shadow_scene = self.shadow_scene.take();
        // The slot fence was waited above, so its TLAS and build inputs can be
        // safely rewritten. Mark the build separately in the GPU timings.
        let rt_shadow_settings = self.effective_rt_shadow_settings();
        let rt_active = self.render_settings.ray_tracing.is_some_and(|rt| {
            (rt.reflections && self.render_settings.reflections.is_some())
                || (rt.ambient
                    && (self.render_settings.ao.is_some() || self.render_settings.gi.is_some()))
                || rt.shadows.is_some_and(|shadows| shadows.active())
        }) || self.render_settings.path_tracing.is_some();
        let rt_build_recorded = scene_enabled && rt_active && self.rt_scene.is_some();
        if rt_build_recorded && let Some(rt_scene) = self.rt_scene.as_mut() {
            if self.ctx.timestamp_valid_bits() > 0 {
                self.pass_timer.mark(&device, cmd, frame, "TLAS build");
            }
            rt_scene.record_build(cmd, frame);
            if self.ctx.timestamp_valid_bits() > 0 {
                self.pass_timer
                    .mark(&device, cmd, frame, "cloud shadow map");
            }
        }
        // Sun shadows: each updated cascade is a rendering scope of its own,
        // recorded ahead of the main pass. The lighting block then carries the
        // fits those passes rendered with.
        // The cloud shadow map is recorded first: the lighting and fog of this
        // frame read it.
        if !rt_build_recorded {
            self.pass_timer
                .mark(&device, cmd, frame, "cloud shadow map");
        }
        let cloud_shadow = match scene {
            Some(request) => self.record_cloud_shadow(
                cmd,
                frame,
                camera,
                glam::Vec3::from_slice(&request.env.sun_direction[..3]),
            ),
            None => None,
        };
        record.cloud_shadow = cloud_shadow;
        if let Some(request) = scene {
            // The TLAS this slot traced shadow rays against: the build just
            // recorded (its handle is the same one the RT passes will use),
            // bound for the forward pass when RT shadows are on. Without
            // instances the dummy stays bound and RT tracing is gated off,
            // so cascades (when configured) still shadow the sun.
            let tlas = if rt_shadow_settings.is_some() {
                self.rt_scene
                    .as_ref()
                    .and_then(|rt_scene| rt_scene.tlas_handle(frame))
            } else {
                None
            };
            request.lighting.bind_rt_tlas(frame, tlas);
            let rt_bound = tlas.is_some();
            let publish_cascades = self.cascades_needed(rt_bound);
            self.pass_timer.mark(&device, cmd, frame, "sun cascades");
            let settings = self.render_settings.shadows.clone();
            if let (Some(settings), true) = (
                settings.as_ref(),
                self.shadows.is_some() && publish_cascades,
            ) {
                self.record_shadow_passes(
                    &device,
                    cmd,
                    frame,
                    camera,
                    &request.env,
                    settings,
                    shadow_scene,
                    draw,
                );
            }
            // The chains' last outputs are last frame's results: bind them for this
            // slot's forward pass, before this frame's chains overwrite anything.
            let (views, generation) = self.screen_space_views();
            request.lighting.bind_screen_space(frame, views, generation);
            // The sky environment map is the previous frame's, as the chains'
            // outputs are; its valid flag and last mip go in the block's spare slots.
            let slots = self.ctx.max_frames_in_flight();
            let env_map = self
                .atmosphere
                .as_ref()
                .and_then(|atmosphere| atmosphere.env_map((frame + slots - 1) % slots));
            request.lighting.bind_env_map(frame, env_map);
            request
                .lighting
                .bind_cloud_shadow(frame, cloud_shadow.map(|shadow| shadow.view));
            let mut block = self.lighting_frame(
                camera,
                settings.as_ref(),
                publish_cascades,
                rt_shadow_settings.filter(|_| rt_bound).as_ref(),
            );
            block.indirect[2] = if env_map.is_some() { 1.0 } else { 0.0 };
            block.indirect[3] = (crate::render::SKY_ENV_MIPS - 1) as f32;
            if let Some(shadow) = cloud_shadow {
                block.cloud_shadow = shadow.grid;
                block.cloud_layer = shadow.layer;
            }
            request.lighting.upload(frame, &request.env);
            request.lighting.upload_frame(frame, &block);
            if let Some(fog) = self.fog.as_mut() {
                fog.upload_lighting(frame, &block);
            }
            if let Some(god) = self.god_rays.as_mut() {
                god.upload_lighting(frame, &block);
            }
            self.record_light_clusters(cmd, frame, camera, request.lighting);
        }
    }
}
