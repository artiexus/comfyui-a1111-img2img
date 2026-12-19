# A1111 img2img for ComfyUI

A ComfyUI workflow that reproduces Automatic1111's **img2img tab + Tiled Diffusion + ControlNet**,
so the same prompt, seed and settings give the same kind of result in ComfyUI.

Laid out like A1111: checkpoint, prompts, input image, sampler, schedule, steps, CFG and denoising
strength on sliders, with ControlNet units and Tiled Diffusion switched on and off by toggles.
Results are saved with A1111-style PNG Info, readable in A1111's *PNG Info* tab.

## Why ComfyUI looks different from A1111, and what this fixes

- **Steps:** A1111 img2img runs only *steps × denoise* steps from the full schedule. KSampler runs
  all of them on a stretched schedule. This workflow splits the sigmas the A1111 way.
- **Noise:** A1111 makes its noise on the GPU, ComfyUI on the CPU. smZ Settings (RNG = gpu) and the
  `_gpu` SDE samplers match it.
- **Prompt weights:** the smZ encoders use A1111's parser and normalisation. Embedding names work
  without the `embedding:` prefix.
- **DPM++ 3M SDE / DPM2:** A1111 drops the second-to-last sigma for these (the *discard* toggle).
- **Segmentation colours:** ComfyUI's OneFormer node paints classes with its own palette, so the
  seg ControlNet misreads them. The included EoMT node outputs the real ADE20K colours that the
  seg ControlNets were trained on.

## What's here

| File | What it is |
|---|---|
| `A1111 img2img Tiled Diffusion.json` | The workflow. Drag it into ComfyUI. |
| `A1111 img2img (App).json` | The same workflow with plain number inputs instead of sliders. |
| `comfyui-eomt-ade20k/` | A small custom node: EoMT ADE20K segmentation for ControlNet *seg* models. |
| `builder.js`, `run_build.py` | The generator that builds the workflows inside a running ComfyUI. |

## Setup

1. Copy `comfyui-eomt-ade20k` into `ComfyUI/custom_nodes/`. It needs `transformers` with EoMT
   support. Put an EoMT ADE20K model folder from [tue-mps on Hugging Face](https://huggingface.co/tue-mps)
   (MIT) in `ComfyUI/models/segmentation/`.
2. Load the workflow and use ComfyUI-Manager's **Install Missing Custom Nodes**. It uses nodes from
   rgthree, Image Saver, smZ Nodes, ComfyUI Essentials, mxToolkit, Tiled Diffusion,
   ControlNet Aux, KJNodes, Marigold and Depth Anything 3.
3. Pick your own checkpoint, VAE, ControlNet and upscale models in the loaders. The defaults are
   SD 1.5 models (ControlNet++ depth and seg, ControlNet 1.1 tile and canny).

### Sampler names

| A1111 | ComfyUI |
|---|---|
| DPM++ 2M | `dpmpp_2m` |
| DPM++ SDE | `dpmpp_sde_gpu` |
| DPM++ 2M SDE | `dpmpp_2m_sde_gpu` |
| DPM++ 3M SDE | `dpmpp_3m_sde_gpu` + discard on |
| Euler a | `euler_ancestral` |
| DPM2 / DPM2 a | `dpm_2` / `dpm_2_ancestral` + discard on |

Schedule: Karras → `karras`, Exponential → `exponential`. A1111's "Automatic" is `karras` for
DPM++ 2M/SDE and `exponential` for 2M SDE/3M SDE.

**Tiled Diffusion** sizes here are in pixels; A1111 showed latent units. A1111 96 / 48 = 768 / 384 here.

## Rebuilding the workflows

With ComfyUI running and the nodes above installed:

```powershell
pip install playwright
playwright install chromium
python run_build.py default app marigold
```

This writes `<name>_workflow.json` (load in ComfyUI) and `<name>_api.json` (API format).
`COMFY_URL` changes the server address (default `http://127.0.0.1:8188`).

The `test` build copies the prompt, seed and settings from an A1111 output so you can compare the two:
set `A1111_PNG` to the image's path, and `COMFY_PYTHON` to a Python with Pillow if this one lacks it.

## License

MIT. See [LICENSE](LICENSE). The EoMT model weights are MIT, from the tue-mps authors.
