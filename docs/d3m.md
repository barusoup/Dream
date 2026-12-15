# `.d3m` - Dream 3D Model format (version 1)

Status: loader in `dream::model::Model::load_d3m`, exporter in Lucid's
`tools/lmap_export.py` (run through `tools/build_lmap_default.py`), tests in
`src/model/d3m.rs`.

`.d3m` is Dream's own 3D model format. It is one self-contained file: geometry,
materials, images, a node tree, skins and animation clips. It is open source
with Dream, and any Dream project can use it.

## Why Dream has its own format

glTF is good for interchange, but it is not a runtime format:

- JSON accessors and buffer views add a parse and indirection layer.
- External `.bin` and image URIs break the one-file package model.
- Extensions are open-ended. A file can require behaviour the engine does not
  have.
- Implementations disagree about UVs, tangents, animation sampling and image
  color spaces.

`.d3m` fixes the layout. The loader reads typed arrays, checks them once, and
hands them to `Mesh` without a scene-graph walk per vertex. There is one
geometry layout, one image rule and one animation rule. Unsupported features
are rejected, not half-loaded.

The trade-off is deliberate: tools must convert to `.d3m`. Dream does not
decode FBX or glTF at runtime. The import step runs on a workstation, where an
extra conversion costs nothing, and the game gets a small, predictable loader.

## Space and units

- Meters.
- Right-handed, +Y up, +Z forward. This matches glTF.
- A character faces +Z in bind pose. The origin is between the feet.
- Rotations are quaternions in `[x, y, z, w]` order.

## Container

All integers are little-endian.

```text
offset  size  field
0       4     magic "D3M1"
4       2     version, 1
6       2     flags, 0 in v1
8       4     manifest length
12      n     manifest, UTF-8 JSON
       4      section count (u32)
       16*k   section table
       ...    section payload
```

Each section table entry:

```text
tag       4 bytes printable ASCII, unique
offset    u32 absolute byte offset, 4-byte aligned
length    u32 byte length
reserved  u32, 0 in v1
```

Sections must not overlap and must sit after the table. The loader rejects
duplicate tags, misaligned sections, overlapping sections, unknown versions and
non-zero flags.

The JSON manifest is small (one object per mesh, material, node and clip). The
per-vertex and per-key data stays in binary sections. JSON is easy for tools;
the hot arrays never pass through it.

## Manifest

```json
{
  "format": 1,
  "name": "LMap Default",
  "materials": [
    {
      "name": "concrete",
      "base_color": [0.72, 0.71, 0.67, 1.0],
      "metallic": 0.0,
      "roughness": 0.9,
      "emissive": [0.0, 0.0, 0.0],
      "emissive_strength": 1.0,
      "double_sided": false,
      "base_color_texture": "IMG0",
      "metallic_roughness_texture": null,
      "normal_texture": null,
      "normal_scale": 1.0,
      "occlusion_texture": null,
      "occlusion_strength": 1.0,
      "emissive_texture": null,
      "alpha_mode": "opaque",
      "alpha_cutoff": 0.5
    }
  ],
  "meshes": [
    {
      "name": "concrete",
      "material": 0,
      "node": 0,
      "vertices": 50820,
      "indices": 56388,
      "normals": true,
      "uvs": true,
      "uvs1": false,
      "tangents": false,
      "joints": false,
      "weights": false
    }
  ],
  "nodes": [
    {
      "name": "World",
      "translation": [0.0, 0.0, 0.0],
      "rotation": [0.0, 0.0, 0.0, 1.0],
      "scale": [1.0, 1.0, 1.0],
      "children": []
    }
  ],
  "skins": [],
  "clips": []
}
```

- `name` is 1-256 characters.
- Every mesh names one material. A mesh may name a node or be in object space.
- Nodes form a forest. A node has one parent at most. Every node must be
  reachable from a root; a cycle is rejected.
- `roots` are the nodes no other node names as a child.

## Mesh sections

Mesh `i` uses these tags, where `i` is three decimal digits (`000`..`999`):

| Tag | Type | Required | Meaning |
| --- | --- | --- | --- |
| `P<i>` | `[f32; 3]` | yes | positions |
| `N<i>` | `[f32; 3]` | if `normals` | normals |
| `U<i>` | `[f32; 2]` | if `uvs` | UV0 |
| `S<i>` | `[f32; 2]` | if `uvs1` | UV1 |
| `T<i>` | `[f32; 4]` | if `tangents` | tangent xyz + bitangent sign |
| `J<i>` | `[u16; 4]` | if `joints` | joint indices |
| `W<i>` | `[f32; 4]` | if `weights` | joint weights |
| `I<i>` | `u32` | yes | triangle indices |

Rules:

- Every attribute has exactly `vertices` elements; the index section has
  exactly `indices` elements.
- `indices` is a multiple of three and every index is below `vertices`.
- Positions and normals must be finite.
- Skinned meshes have both joints and weights.
- A static mesh may omit all skin data.

Vertex data is split by attribute, not interleaved. The importer can upload
each array as it is, and an optional attribute costs no space when absent.

## Images and materials

Image sections use tags `IMG0`, `IMG1`, ... and contain PNG or JPEG bytes. They
are embedded in the file and decoded once. A material names image section tags
directly. There are no paths, URLs or external files.

- Base color and emissive images are sRGB.
- Metallic-roughness, normal and occlusion images are linear data.
- Metallic-roughness packs roughness in G and metallic in B, the glTF layout.
- Alpha modes are `opaque`, `mask` and `blend`.
- Texture filtering is linear with mipmaps. v1 has no per-texture sampler
  choice; repeated wrapping is the rule.

Textures are not GPU-compressed in v1. The loader decodes RGBA8, which is the
current Dream path. KTX2/Basis is a later version, not a silent extension.

## Skins

```json
"skins": [
  {
    "joints": [1, 2, 3],
    "inverse_bind_section": "IBM0"
  }
]
```

`joints` are node indices. `IBM0` holds one column-major `mat4` (`[f32; 16]`)
per joint. If the section is missing, identity matrices are used. More than 256
joints is rejected by the playermodel importer, not by the container.

## Animations

```json
"clips": [
  {
    "name": "run",
    "duration": 0.8,
    "channels": [
      {
        "node": 1,
        "target": "rotation",
        "interpolation": "linear",
        "times_section": "K0TM",
        "values_section": "K0VL"
      }
    ]
  }
]
```

- Targets are `translation`, `rotation` or `scale`.
- Values are `[f32; 4]` per key, one per time. Rotation uses all four
  components; translation and scale use xyz.
- Times are seconds, sorted, non-negative, inside the clip duration.
- Interpolation is `linear` or `step`. `cubic` is rejected in v1 because the
  file would need per-key tangents; a future version can add a tangent section.
- Clips animate nodes of this model only. There is no runtime retargeting.

Retargeting and baking happen at import. A locomotion clip must not carry root
motion; the server moves the player.

## Limits

- Manifest: 8 MiB.
- Sections: 65,536.
- Meshes: 1,000.
- Vertices per mesh: 16,000,000.
- Indices per mesh: 48,000,000.
- Node name: 256 bytes.
- Every section length and count is checked before allocation or indexing.

## Security

- No code, no scripts, no external URIs.
- Every index is bounds checked.
- Section offsets and lengths are validated; overlaps are rejected.
- Images go through Dream's existing image decoder.
- A malformed model returns an error; it does not panic.

Fuzzing targets: header, section table, manifest decoder and each array
conversion.

## What v1 does not have

These are explicit gaps, not silent fallbacks:

- Morph targets.
- Vertex colors.
- Mesh compression or GPU texture compression.
- Multiple LOD levels in one file. Build separate `.d3m` files and add them as
  `LodModel` levels; the map importer does not need them yet.
- Cubic-spline animation keys.
- Per-texture samplers.

Each one can be added in a later version with a new manifest field and a
version bump. The loader rejects fields it does not understand only when the
version changes; within v1, unknown manifest fields are ignored for forward
compatibility of tools.

## Import

`tools/lmap_export.py` in Lucid is the reference exporter. It builds
geometry in Blender and writes the sections and manifest directly. A general
importer will:

1. Import glTF, FBX, OBJ, DAE, USD or another Blender-supported format.
2. Apply transforms and units.
3. Triangulate.
4. Bake materials to the PBR fields above and embed the images.
5. Write `.d3m`.

The runtime never sees the source format. This keeps the engine's attack
surface to one decoder and gives every source the same feature set.
