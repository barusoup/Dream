<p align="center">
  <img src="assets/branding/dream_icon.png" width="160" alt="Dream Engine logo">
  <h1>Dream Engine</h1>
</p>

A Rust game engine that doubles as an app framework. It includes BedFrame, a UI framework for apps and HUDs, and aims to be a working alternative to React-based app frameworks and to engines like Godot and Unity.

**Pre-alpha.** Work in progress. Many features are missing, and the code changes rapidly.

## Requirements

- Windows (current target OS; macOS + Metal support lives on the `macos-metal` branch; Linux is not supported)
- Rust (edition 2024)
- GPU with Vulkan 1.3

## Run

```
cargo run --release --example hello              # minimal app (examples/hello.rs)
cargo run --release --bin dream_study            # headless integration check
cargo test --all-targets
```

Contributor conventions: [`AGENTS.md`](AGENTS.md). 3D assets use Dream's own format, [Dream 3D Model (Alpha)](docs/d3m.md) (`.d3m`: GPU-ready BC7 textures, quantised meshes, Zstandard sections, an order of magnitude faster to load than glTF); `cargo run --release --bin d3m_convert -- model.glb model.d3m` converts glTF/GLB. BedFrame guide: [`docs/bedframe-cookbook.md`](docs/bedframe-cookbook.md). Runtime media (FFmpeg stills, video and audio) lives in the separate [`dream-media`](https://github.com/barusoup/dream-media) crate; Dream does not depend on it.

## Upscaling, frame warp, frame generation and their licenses

Dream ships these anti-aliasing, upscaling and latency features. Each is either Dream's own code or a port that keeps its original license.

| Feature | What it is | Origin and license |
| --- | --- | --- |
| TAA (`AaMode::Taa`) | Temporal anti-aliasing at native resolution | Dream's own implementation, under Dream's license |
| FSR 3.1 upscaler (`AaMode::Fsr`) | Temporal upscaling from a lower render resolution | Hand port to WGSL and Rust of the AMD FidelityFX Super Resolution 3.1 upscaler from the AMD FidelityFX SDK 1.1.4. MIT License, Copyright (C) 2024 Advanced Micro Devices, Inc. The full notice is in [`licenses/FidelityFX-SDK-MIT.txt`](licenses/FidelityFX-SDK-MIT.txt) and must ship with any copy or substantial portion of the port (`src/fsr3.rs`, `src/fsr3_*.wgsl`). Only the upscaler is ported, not FSR frame generation. |
| Frame Warp (`Renderer::set_frame_warp`) | Late-latched reprojection: the finished frame is warped to the newest camera just before present, which cuts camera latency | Dream's own implementation, under Dream's license. It is the same technique NVIDIA calls Frame Warp in Reflex 2, but it uses no NVIDIA code, SDK or driver feature, and it runs on any Vulkan 1.3 GPU. The warp is a depth-aware gather solve in the style of published iterative image warping (Bowles et al., 2012). |
| Frame generation (`Renderer::set_frame_generation`) | Extrapolated in-between frames (2x to 4x) presented from a separate thread on a second GPU queue, each warped to the newest camera, so the displayed rate rises without waiting for a future frame | Dream's own implementation, under Dream's license. It extrapolates from the latest real frame and the late-latched camera instead of interpolating between two finished frames, so it adds no frame of latency. It uses no AMD FSR frame generation, NVIDIA DLSS Frame Generation or other vendor code. |

Dream does not include or link NVIDIA DLSS, NVIDIA Reflex, Intel XeSS or any other proprietary upscaling or frame-generation SDK. NVIDIA and Reflex are trademarks of NVIDIA Corporation, and AMD, FidelityFX and FSR are trademarks of Advanced Micro Devices, Inc. They are named here only to identify the techniques and sources.

## License

Source-available under the [Blackwall License, Version 1.1](LICENSE). You can fork Dream, edit it, and publish your own version. Public forks must credit Dream Engine by Hunter Lehr (Barusoup) (https://github.com/barusoup/Dream), stay public in source form under the same license, and may not be sold, offered for money, or lock any feature behind a paywall. Third-party assets remain under their own licenses; see [`NOTICE`](NOTICE).
