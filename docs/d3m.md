# `.d3m`: Dream 3D Model (Alpha)

Status: **Alpha**, container version 1. The layout may still change
incompatibly before the format is declared stable; there is no reader for
earlier layouts, so re-export assets from their source when it does. Reader and writer in `dream::model::d3m`
(`src/model/d3m/`): `Model::load_d3m`, `Model::load_d3m_file`,
`Model::to_d3m` and `Model::save_d3m_file`. The `d3m_convert` tool converts
glTF/GLB files, and `d3m_check` renders `.d3m` against the source on the GPU.

`.d3m` is Dream's runtime model format. One file holds a whole `Model`:
meshes, materials, textures, the node tree, skins and animation clips. It is
open source with Dream, and any Dream project can use it.

`.d3m` is proprietary to Dream. Other applications may adapt or reimplement
the format only in open-source software that is not run for profit.

## Goals

glTF is an interchange format. A glTF file needs JSON accessor resolution,
PNG/JPEG decoding and mip generation at load, then keeps four bytes per texel
in memory. `.d3m` stores what the engine uploads:

| | glTF/GLB | `.d3m` (default) |
| --- | --- | --- |
| Textures | PNG/JPEG, decoded at load, mips built on the GPU | BC7 mip chains, copied to the GPU as stored |
| Texture memory | 4 bytes per texel, no mips | 1 byte per texel, with mips |
| Vertex data | `f32` | quantised within a stated error, decoded to `f32` |
| Mesh order | as authored | vertex-cache and vertex-fetch optimised; 16-bit GPU indices when they fit |
| Compression | none | delta filter plus parallel Zstandard |
| Integrity | none | CRC-32 per section, strict validation and memory budget |

Measured with `d3m_convert --bench` (release build, median of several loads):

| Model | Source | Load | CPU memory | `.d3m` | Load | CPU memory |
| --- | --- | --- | --- | --- | --- | --- |
| DamagedHelmet (5 maps, four 2048²) | GLB 3.6 MiB | 163–360 ms | 96.6 MiB | 12.1 MiB | 15–19 ms | 27.3 MiB |
| Lucid map (44 meshes, 39 maps) | old `.d3m` 32.3 MiB | 247 ms | 356 MiB | 16.1 MiB | 22 ms | 39.6 MiB |

Host timings vary with CPU load; ratios are more stable than absolute
milliseconds. On the helmet the `.d3m` load is 11–21 times faster than the GLB
load. Textures and meshes decode in parallel across all cores, largest job
first; skins and animation channels decode in order, and section packing also
runs in parallel.

A BC7 file is larger on disk than a GLB of JPEGs, because JPEG has no GPU
equivalent: the GLB pays for its size with decode time and four times the
memory. `TextureEncoding::Png` gives the smallest lossless file and decodes at
load like glTF.

Quality: `d3m_check` renders the helmet from its GLB and from `.d3m`; BC7
frames measure 44-61 dB PSNR against the GLB frames and RGBA8 48-61 dB. The
default vertex quantisation on the helmet errs by 0.015 mm in position,
0.007 degrees in normals and 8e-6 in UV.

## Space and units

- Metres. Right-handed, +Y up, +Z forward, as glTF.
- Rotations are quaternions in `[x, y, z, w]` order.
- Matrices are column-major `[f32; 16]`.

## Container

All integers are little-endian.

```text
header (32 bytes)
  0   magic            [u8; 4]  "D3MF"
  4   version          u16      1
  6   flags            u16      0
  8   section count    u32
  12  manifest offset  u32      = 32 + count * 32 (right after the table)
  16  manifest length  u32
  20  manifest crc     u32      CRC-32 (IEEE) of the manifest bytes
  24  file length      u64      the whole file
section table (count * 32 bytes)
  0   codec            u8       0 stored, 2 Zstandard (write); other values are rejected
  1   lane             u8       delta filter lane: 0 (none), 1, 2 or 4
  2   stride           u16      element size the filter walks (0 if none)
  4   crc              u32      CRC-32 of the stored bytes
  8   offset           u64      absolute, 16-byte aligned
  16  stored length    u64
  24  raw length       u64      after inflating and unfiltering
manifest           UTF-8 JSON
payloads           in table order, each 16-byte aligned, zero padding between
```

Sections are stored in table order and never overlap. A stored section has
equal stored and raw lengths. A raw length must be whole `stride` elements.

**Compression.** Codec 0 stores raw bytes. Codec 2 is one Zstandard frame;
the writer uses level 12, with a maximum accepted window of 64 MiB. The
writer tries the section compressed and keeps it only when that saves at
least 5%.

**Filter.** Before compression, a section may be delta-filtered. The writer
picks the lane and stride from the data type, for example `2` and `6` for
`unorm16x3` positions. Each `lane`-byte little-endian integer of every
`stride`-byte element is replaced by its wrapping difference from the same
lane of the previous element. The bytes are then written as `stride` planes:
byte 0 of every element, then byte 1, and so on. Neighbouring vertices, keys
and indices are similar, so the planes hold long runs of small values that
the compressor packs well. To decode: decompress, rebuild the elements from
the planes, then take the prefix sum per lane. Mesh, skin and animation
sections apply the filter straight into their destination arrays, so the
whole unfiltered section is never materialised a second time.

## Manifest

The manifest is JSON. Unknown fields are rejected, so a file using a feature
this reader lacks fails instead of half-loading. Payloads are referenced by
section index. Omitted fields take the defaults shown in this abridged
example.

```json
{
  "name": "helmet",
  "generator": "dream 0.1.0",
  "textures": [
    { "width": 2048, "height": 2048, "levels": 12, "format": "bc7",
      "usage": "color", "section": 0 }
  ],
  "materials": [
    { "name": "Material_MR",
      "base_color": [1, 1, 1, 1], "metallic": 1, "roughness": 1,
      "emissive": [0, 0, 0], "emissive_strength": 1,
      "double_sided": false, "alpha_mode": "opaque", "alpha_cutoff": 0.5,
      "normal_scale": 1, "occlusion_strength": 1,
      "base_color_texture": { "texture": 0, "uv": 0,
        "transform": { "offset": [0, 0], "rotation": 0, "scale": [1, 1], "uv": 1 },
        "wrap": ["repeat", "repeat"], "filter": ["linear", "linear"] },
      "metallic_roughness_texture": null, "normal_texture": null,
      "occlusion_texture": null, "emissive_texture": null,
      "unsupported": [] }
  ],
  "meshes": [
    { "name": "mesh_helmet", "material": 0, "node": 0,
      "vertices": 14556, "indices": 46356,
      "index":    { "section": 1, "format": "u16" },
      "position": { "section": 2, "format": "unorm16x3",
                    "min": [-0.94, -0.9, -0.8], "max": [0.94, 0.9, 0.82] },
      "normal":   { "section": 3, "format": "oct16" },
      "uv0":      { "section": 4, "format": "unorm16x2", "min": [0, 0], "max": [1, 1] } }
  ],
  "nodes": [
    { "name": "node_damagedHelmet", "translation": [0, 0, 0],
      "rotation": [0, 0, 0, 1], "scale": [1, 1, 1], "children": [], "mesh": 0 }
  ],
  "skins": [ { "joints": [1, 2], "inverse_binds": 5 } ],
  "clips": [
    { "name": "wave", "duration": 1.0, "channels": [
      { "node": 1, "target": "rotation", "interpolation": "linear",
        "keys": 3, "times": 6, "values": 7 } ] }
  ]
}
```

### Textures

| `format` | Payload |
| --- | --- |
| `bc7` | `levels` BC7 levels, largest first, back to back; each level is `ceil(w/4) * ceil(h/4)` 16-byte blocks |
| `rgba8` | `levels` RGBA8 levels, back to back |
| `png`, `jpeg` | one encoded image; `levels` is 1 and the reader builds the chain |

Level `l` is `max(1, width >> l)` by `max(1, height >> l)`. `levels` is at
most the full chain. `usage` is `color` (sRGB: base colour and emissive; mips
average in linear light), `normal` (mips renormalise) or `data`
(metallic-roughness, occlusion). The colour space is chosen by the material
slot, as in glTF. Metallic-roughness packs roughness in G and metallic in B.

The reader shares one chain between every material that names the texture.
The writer stores identical images once per usage role (`color`, `normal`,
`data`): a hash bucket only narrows candidates and an exact byte comparison
decides, so a hash collision cannot substitute another image. Prepared chains
from a loaded `.d3m` are copied, not re-encoded. Texture sections must be
unfiltered. Devices without BC sampling get the chain decoded to RGBA8 on the
CPU at upload.

### Materials

These follow glTF's metallic-roughness model and its defaults. `alpha_mode` is
`opaque`, `mask` or `blend`. A texture reference names a texture, a UV set
(`uv`, 0 or 1), an optional `KHR_texture_transform` (`transform.uv`
overrides the set), the wrap modes for S and T (`repeat`, `clamp`, `mirror`),
and the magnification and minification filters (`linear`, `nearest`).
`unsupported` lists source features the engine cannot draw, so tools still
see them.

### Meshes

Each attribute is one section of `vertices` elements. The index section has
`indices` elements, a multiple of three, each below `vertices`.

| Attribute | Formats |
| --- | --- |
| `index` | `u16`, `u32` |
| `position` (required) | `f32x3`; `unorm16x3` with `min`/`max` |
| `normal` | `f32x3`; `oct16` |
| `tangent` | `f32x4`; `oct16s` (octahedral xy, then a sign word: negative = -1) |
| `uv0`, `uv1` | `f32x2`; `unorm16x2` with `min`/`max` |
| `joints` | `u8x4`, `u16x4` |
| `weights` | `f32x4`, `unorm16x4`, `unorm8x4` |

- `unorm16` decodes as `min + (max - min) * q / 65535` per component.
- `oct16` is a pair of `i16` octahedral coordinates scaled by 32767.
- Joints and weights come together. Joint indices must be below the joint
  count of the model's skins. The writer zeroes joints whose weight is zero.
- `mesh.node` places a static mesh in object space with that node's rest
  transform.

### Nodes, skins, clips

- Nodes form a forest: no node has two parents and there are no cycles. The
  roots are the nodes no other node names as a child.
- A skin's `inverse_binds` section holds one matrix per joint. Without it,
  every joint uses the identity.
- A channel targets `translation`, `rotation` or `scale` of a node, with
  `step`, `linear` or `cubic` interpolation. `times` is a section of `keys`
  `f32` seconds: non-negative, sorted, at most the clip duration. Channels
  with equal times share one section. `values` holds `f32` x3 (x4 for
  rotation) per key. Cubic keys store in-tangent, value and out-tangent.

## Writing

`WriteOptions::default()` writes BC7 textures, quantises, optimises and
compresses:

| Option | Default | Effect |
| --- | --- | --- |
| `textures` | `Bc7` | `Bc7`, `Rgba8` (lossless, decode-free) or `Png` (smallest lossless file) |
| `quantize` | on | the attribute formats above, within the tolerances |
| `position_tolerance` | 0.0002 | largest position error (model units); a mesh too large for unorm16 stays `f32` |
| `uv_tolerance` | 1/32768 | largest UV error |
| `optimize` | on | Forsyth vertex-cache triangle order, then first-use vertex order (unused vertices dropped) |
| `compress` | on | delta filter plus Zstandard where it saves at least 5% |

`WriteOptions::lossless()` stores `f32` attributes and RGBA8 chains in the
original order. Textures already prepared (a loaded `.d3m`) are copied, not
re-encoded. Identical images in the same role are stored once. The writer
validates the whole model before encoding: counts, references, finite values,
inverse-bind lengths, prepared texture dimensions, skinned meshes without
skins, and key-time order.

```text
cargo run --release --bin d3m_convert -- model.glb model.d3m [--textures bc7|rgba8|png]
    [--lossless] [--no-quantize] [--no-optimize] [--no-compress]
    [--position-tolerance M] [--name NAME] [--bench N]
```

The BC7 encoder searches modes 6, 1 (64 partitions, best four by estimate), 4
and 5 (all rotations), with least-squares endpoint refinement. Blocks encode
in parallel across all cores; sections are then delta-filtered and compressed
in parallel, largest first.

## Validation and limits

A malformed or hostile file returns an error; it does not panic. Tests flip
random bytes, truncate files and replace every manifest number with edge
values.

- The header, table, alignment, ordering and lengths are checked before any
  payload is read. A Zstandard section may not claim more than 40000 times
  its stored size plus 256 bytes. That bound caps the output buffer before
  decompression starts; codec values other than 0 and 2 are rejected.
- Before any large allocation or decompression, the loader sums the manifest,
  decoded payloads and transient decode buffers. A file over the 2 GiB
  decoded-size budget is rejected.
- Each section's CRC is checked when it is read. Its raw length must equal
  what the manifest implies. Zstandard output is written into a buffer of the
  exact expected size and must match it byte for byte; the accepted window is
  at most 64 MiB.
- PNG/JPEG sections are bounded by their declared dimensions: the stored
  section may be at most `width * height * 8 + 64 KiB`, and the image decoder
  gets the same dimension and allocation limits.
- Mesh, skin and animation filters decode elements lazily into the final
  arrays through one element buffer and a bounded chunk accumulator, so no
  whole-section temporary is allocated even for a hostile stride. Texture
  sections with a filter are rejected before decoding.
- Indices are checked against the vertex count, and joints against the
  skins. Positions, normals, UVs, weights, transforms, factors, matrices and
  keys must be finite. Key times must be ordered. Every reference must be in
  range.
- Limits: 2^20 sections, 64 MiB manifest, 4 GiB per decoded section, 2^26
  vertices and 6× that many indices per mesh, 65,536 meshes, materials,
  textures, skins and clips, 2^20 nodes and animation channels, 16384²
  textures.

## Not in version 1

These are gaps in the engine's `Model` as well as in the format. Each needs
a new manifest field, which version 1 readers reject.

- Morph targets.
- Vertex colours.
- Several LODs in one file. Build one `.d3m` per level and add them as
  `LodModel` levels.
