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
cargo run --release --bin dream_app              # editor app
cargo run --release --bin dream_app -- --selfcheck
cargo run --release --bin dream_study            # headless integration check
cargo test --all-targets
```

## Sprite Studio (optional runtime)

Dream Studio's **Assets → Sprite Studio** page generates 16×16 pixel-art
sprites locally with [Tessera-small](https://huggingface.co/thejagstudio/tessera-small).
The editor and a bare checkout work without it; install the Python sidecar once
to enable generation:

```
pwsh -File tools\tessera\setup.ps1
```

The worker keeps the model loaded between prompts, uses the author's tuned
sampler (16 steps, CFG 3.0) with no exposed knobs, and exports native 16×16
RGBA PNGs to a folder of your choice. Tessera is CC BY-NC 4.0 — non-commercial
use only. See [`tools/tessera/README.md`](tools/tessera/README.md).

Contributor conventions: [`AGENTS.md`](AGENTS.md). BedFrame guide: [`docs/bedframe-cookbook.md`](docs/bedframe-cookbook.md). Runtime media (FFmpeg stills, video and audio) lives in the separate [`dream-media`](https://github.com/barusoup/dream-media) crate; Dream does not depend on it.

## License

AGPL-3.0 with additional attribution and commercial-license terms. See [`LICENSE`](LICENSE). Third-party assets: [`NOTICE`](NOTICE).
