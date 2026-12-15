//! The JSON manifest: every object of the model, with binary payloads named
//! by section index. Unknown fields are rejected: a file that needs a
//! feature this loader lacks fails instead of half-loading.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Default)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub generator: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub textures: Vec<MTexture>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub materials: Vec<MMaterial>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub meshes: Vec<MMesh>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes: Vec<MNode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skins: Vec<MSkin>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clips: Vec<MClip>,
}

/// One image. `format` is `bc7` or `rgba8` (a full or partial mip chain,
/// levels back to back) or `png`/`jpeg` (one encoded image, one level; the
/// loader builds the mip chain). `usage` says how mips were (or are) built:
/// `color` (sRGB, averaged in linear light), `normal` (renormalised) or
/// `data` (averaged as stored).
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct MTexture {
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub format: String,
    #[serde(default = "color")]
    pub usage: String,
    pub section: u32,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct MTransform {
    #[serde(default)]
    pub offset: [f32; 2],
    #[serde(default)]
    pub rotation: f32,
    #[serde(default = "one2")]
    pub scale: [f32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uv: Option<u32>,
}

/// A material's use of a texture.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct MTexRef {
    pub texture: usize,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub uv: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<MTransform>,
    /// S and T: `repeat`, `clamp` or `mirror`.
    #[serde(default = "repeat2")]
    pub wrap: [String; 2],
    /// Magnification and minification: `linear` or `nearest`.
    #[serde(default = "linear2")]
    pub filter: [String; 2],
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct MMaterial {
    #[serde(default)]
    pub name: String,
    #[serde(default = "one4")]
    pub base_color: [f32; 4],
    #[serde(default = "one")]
    pub metallic: f32,
    #[serde(default = "one")]
    pub roughness: f32,
    #[serde(default)]
    pub emissive: [f32; 3],
    #[serde(default = "one")]
    pub emissive_strength: f32,
    #[serde(default)]
    pub double_sided: bool,
    /// `opaque`, `mask` or `blend`.
    #[serde(default = "opaque")]
    pub alpha_mode: String,
    #[serde(default = "half")]
    pub alpha_cutoff: f32,
    #[serde(default = "one")]
    pub normal_scale: f32,
    #[serde(default = "one")]
    pub occlusion_strength: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_color_texture: Option<MTexRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic_roughness_texture: Option<MTexRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_texture: Option<MTexRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occlusion_texture: Option<MTexRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_texture: Option<MTexRef>,
    /// Source-format features the engine cannot represent, kept so tools
    /// and `Material::unsupported_reason` still see them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unsupported: Vec<String>,
}

/// One vertex attribute stream. `min`/`max` are the quantisation range of
/// `unorm16` formats.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct MAttr {
    pub section: u32,
    pub format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<Vec<f32>>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct MMesh {
    #[serde(default)]
    pub name: String,
    pub material: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<usize>,
    pub vertices: usize,
    /// Index count (a multiple of three).
    pub indices: usize,
    pub index: MAttr,
    pub position: MAttr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<MAttr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangent: Option<MAttr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uv0: Option<MAttr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uv1: Option<MAttr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joints: Option<MAttr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<MAttr>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct MNode {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub translation: [f32; 3],
    #[serde(default = "identity")]
    pub rotation: [f32; 4],
    #[serde(default = "one3")]
    pub scale: [f32; 3],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skin: Option<usize>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct MSkin {
    pub joints: Vec<usize>,
    /// Section of one column-major `f32` 4x4 matrix per joint; identity
    /// matrices when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inverse_binds: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct MChannel {
    pub node: usize,
    /// `translation`, `rotation` or `scale`.
    pub target: String,
    /// `step`, `linear` or `cubic`.
    pub interpolation: String,
    pub keys: usize,
    /// Section of `keys` `f32` times (sections may be shared).
    pub times: u32,
    /// Section of `keys` values (`f32` x3, x4 for rotation); cubic keys
    /// store in-tangent, value and out-tangent per key.
    pub values: u32,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct MClip {
    pub name: String,
    pub duration: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub channels: Vec<MChannel>,
}

fn one() -> f32 {
    1.0
}
fn half() -> f32 {
    0.5
}
fn one2() -> [f32; 2] {
    [1.0; 2]
}
fn one3() -> [f32; 3] {
    [1.0; 3]
}
fn one4() -> [f32; 4] {
    [1.0; 4]
}
fn identity() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}
fn color() -> String {
    "color".into()
}
fn opaque() -> String {
    "opaque".into()
}
fn repeat2() -> [String; 2] {
    ["repeat".into(), "repeat".into()]
}
fn linear2() -> [String; 2] {
    ["linear".into(), "linear".into()]
}
fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}
