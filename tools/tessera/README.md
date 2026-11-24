# Tessera runtime for Dream Studio

Dream Studio's **Assets → Sprite Studio** page generates 16×16 pixel art with
[Tessera-small](https://huggingface.co/thejagstudio/tessera-small). The model is
a 47.6M-parameter masked-diffusion transformer that paints a 16×16 canvas in 16
parallel steps, conditioned on a frozen CLIP text encoder.

This directory contains the inference worker and a trimmed copy of the model's
reference inference code. The weights are not checked in: the worker downloads
`tessera-small-fp16.pt` from Hugging Face the first time it starts.

## One-time setup

```powershell
pwsh -File tools\tessera\setup.ps1
```

The script first looks for an existing Python with PyTorch (for example the
Python 3.14 install this project is commonly run with). If it finds one, it only
installs the small missing dependencies (`transformers`, `huggingface_hub`,
`numpy`, `pillow`) into that interpreter. Otherwise it creates
`tools/tessera/.venv`, installs PyTorch (CUDA when an NVIDIA GPU is detected,
CPU otherwise), the small dependencies, and pre-downloads the checkpoint
(~95 MB). Pass `-Cpu` to force a CPU build, `-SkipModel` to defer the checkpoint
download, or `-PythonExe <path>` to choose an interpreter.

Dream Studio looks for the runtime in this order:

1. `DREAM_TESSERA_PYTHON` (an explicit interpreter path)
2. `tools/tessera/.venv/Scripts/python.exe`
3. The Python behind the Windows `py -3.12` launcher
4. `python` / `python3` on `PATH`

Every candidate is checked for `torch`, `transformers`, `huggingface_hub`,
`numpy` and `PIL` before it is selected, so a machine with several Pythons uses
the one that actually has the runtime — not simply the newest or the one `py`
prefers.

If nothing is installed, the Assets page reports the missing dependency and
points back at this setup script.

Other environment overrides, useful when developing the integration:

| Variable | Effect |
| --- | --- |
| `DREAM_TESSERA_HOME` | Root directory holding `tools/tessera/worker.py` |
| `DREAM_TESSERA_STUB=1` | Generate deterministic previews without PyTorch |
| `DREAM_TESSERA_DEVICE` | `auto` (default), `cuda`, `cpu` or `mps` |
| `DREAM_TESSERA_DTYPE` | `fp16` (default on CUDA), `bf16` or `fp32` |
| `DREAM_TESSERA_CHECKPOINT` | Use a local `.pt` checkpoint instead of downloading |

Run the worker directly to debug it:

```powershell
py -3.12 tools\tessera\worker.py --stub
```

## Sampler settings

The editor deliberately exposes **no sampler controls**. The worker uses the
model author's recommended settings:

| Setting | Value |
| --- | --- |
| Steps | 16 |
| CFG scale | 3.0 |
| CFG schedule | constant |
| Temperature | 1.0 |
| Spatial NMS | on |
| Self-conditioning | on |
| Grid | 16×16 |

On a CUDA device the denoiser runs under fp16 autocast; CPU and Metal fall back
to fp32. TF32 is enabled for the float32 matmuls.

## Protocol

The worker is a line-delimited JSON sidecar. Requests arrive on stdin and
events leave on stdout (`loading`, `ready`, `progress`, `result`, `error`);
diagnostics go to stderr. This keeps the model loaded between prompts — the
first generation pays the import/checkpoint cost, later ones do not.

## License

Tessera's weights, configuration and inference code are
**CC BY-NC 4.0** — non-commercial use only. Tessera by Jagrat Patel
(TheJagStudio). See [`LICENSE`](LICENSE) for the full notice. Dream Studio
ships the integration and downloads the weights at runtime; generated sprites
inherit the same non-commercial restriction. The frozen CLIP ViT-B/32 text
encoder is MIT licensed.
