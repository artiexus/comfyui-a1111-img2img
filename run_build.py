"""Build the A1111 img2img workflows inside a running ComfyUI and save them as JSON.

Usage:  python run_build.py [default] [app] [marigold] [test]

Environment variables:
  COMFY_URL     ComfyUI address (default http://127.0.0.1:8188)
  COMFY_PYTHON  Python that has Pillow, used to read A1111 PNG Info for the 'test' build
                (default: the Python running this script)
  A1111_PNG     an A1111 img2img output PNG for the 'test' build; its prompt, seed and
                settings are copied into the workflow so you can compare the two results
"""
import json, sys, time, re, urllib.request, os
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
BUILDER = (HERE / 'builder.js').read_text(encoding='utf-8')
SERVER = os.environ.get('COMFY_URL', 'http://127.0.0.1:8188').rstrip('/')

HEADER = """# A1111 img2img · Tiled Diffusion port
Works like the **img2img tab + Tiled Diffusion + ControlNet** in A1111.

1. Pick your checkpoint, write prompts, drop an image into **img2img input image**.
2. Set sampler / schedule / steps / CFG / **Denoising strength** with the sliders.
3. Turn ControlNet units and Tiled Diffusion on/off with the toggles on the right →
   Depth: use **Unit 0 (Depth Anything 3)** normally; switch to **Unit 0b (Marigold V2)** for maximum accuracy (slower, loads a 20 GB model).
4. Queue. Results go to `output/A1111port` with A1111-style **PNG Info** (readable in A1111's PNG Info tab).
"""

SAMPLING_NOTE = """**A1111 → ComfyUI sampler names**

| A1111 | pick |
|---|---|
| DPM++ 2M | dpmpp_2m |
| DPM++ SDE | **dpmpp_sde_gpu** |
| DPM++ 2M SDE | **dpmpp_2m_sde_gpu** |
| DPM++ 3M SDE | **dpmpp_3m_sde_gpu** + discard ON |
| Euler a | euler_ancestral |
| DPM2 / DPM2 a | dpm_2 / dpm_2_ancestral + discard ON |

Use the `_gpu` versions: A1111 makes SDE noise on the GPU.

**Schedule type:** Karras → karras, Exponential → exponential, Uniform/"Automatic" for Euler → normal. A1111 "Automatic" = karras for DPM++ 2M/SDE, exponential for 2M SDE/3M SDE.
"""

TD_NOTE = """**Tiled Diffusion**: sizes here are in *pixels*; A1111 showed them in *latent* units.
A1111 96 / 48 = **768 / 384** here (×8).

Upscaler + Scale Factor work like A1111's "Upscaler" / "Scale Factor": the image is upscaled with the model, then resized with Lanczos to exactly *input × scale* (rounded down to multiple of 8).

Turning this group off keeps the model upscale off, but the image is still resized by Scale Factor (set it to 1 for no resize).
"""

ENGINE_NOTE = """**Why ComfyUI looked different from A1111, and what this fixes**

- **Steps:** A1111 img2img runs only *steps × denoise* steps from the full schedule. KSampler runs all steps on a stretched schedule, which looks smoother and less surprising. The SplitSigmas math here does it the A1111 way.
- **Noise:** A1111 makes its noise on the GPU, ComfyUI on the CPU. smZ Settings (RNG = gpu) + the `_gpu` SDE samplers match it.
- **Prompt weights:** the smZ encoders use A1111's parser and normalisation. `easynegative` style embedding names work without `embedding:`.
- **DPM++ 3M SDE / DPM2:** these drop the second-to-last sigma in A1111 (the discard toggle).
- **Segmentation colours:** ComfyUI's OneFormer node (controlnet_aux) paints classes with a made-up palette, so the seg ControlNet misread them. The EoMT node outputs the real ADE20K colours the seg ControlNet was trained on.
"""


def params_from_png(path):
    from subprocess import check_output
    out = check_output([os.environ.get('COMFY_PYTHON') or sys.executable, '-I', '-c',
                        'import sys;from PIL import Image;Image.MAX_IMAGE_PIXELS=None;sys.stdout.reconfigure(encoding="utf-8");print(Image.open(sys.argv[1]).info["parameters"],end="")', path])
    t = out.decode('utf-8').replace('\r', '')
    pos, rest = t.split('\nNegative prompt: ', 1)
    neg, rest = rest.split('\nSteps: ', 1)
    return pos, neg, 'Steps: ' + rest


def base_cfg():
    return dict(
        header=HEADER, samplingNote=SAMPLING_NOTE, tdNote=TD_NOTE, engineNote=ENGINE_NOTE,
        ckpt='picxReal_10.safetensors', vae='vae-ft-mse-840000-ema-pruned.safetensors', clip_skip=-1,
        prompt='', negative='', image='a1111test_00040-1678103827.png', seed=-1,
        sampler='dpmpp_3m_sde_gpu', scheduler='exponential', steps=25, cfg=4.0, denoise=0.5, discard=True,
        td_method='Mixture of Diffusers', tile=96, overlap=48, tile_batch=4,
        upscaler='4x_NMKD-Superscale-Artisoftject_210000_G.safetensors', scale=2.0, tiled=True,
        da3_res=1008, marigold_mp=1.0, eomt_model='eomt_ade20k_panoptic_giant_1280',
        cn=dict(
            depth=dict(model='controlnetpp_sd15_depth.safetensors', weight=1.0, start=0.0, end=1.0, enabled=True),
            marigold=dict(model='controlnetpp_sd15_depth.safetensors', weight=1.0, start=0.0, end=1.0, enabled=False),
            seg=dict(model='controlnetpp_sd15_seg_ade20k.safetensors', weight=1.0, start=0.0, end=1.0, enabled=True),
            tile=dict(model='control_v11f1e_sd15_tile.safetensors', weight=0.6, start=0.0, end=1.0, enabled=False),
            canny=dict(model='control_v11p_sd15_canny.safetensors', weight=1.0, start=0.0, end=1.0, enabled=False),
        ),
    )


def test_cfg():
    c = base_cfg()
    png = os.environ.get('A1111_PNG')
    if not png:
        sys.exit("The 'test' build needs A1111_PNG set to an A1111 img2img output PNG.")
    pos, neg, rest = params_from_png(png)
    seed = re.search(r'Seed: (\d+)', rest)
    c.update(ckpt='beautifulArt_v40.safetensors', prompt=pos, negative=neg, seed=int(seed.group(1)) if seed else -1,
             sampler='dpmpp_sde_gpu', scheduler='karras', steps=22, cfg=6.0, denoise=0.35, discard=False,
             upscaler='4xUltrasharp_4xUltrasharpV10.safetensors', scale=2.0)
    for k in c['cn']: c['cn'][k]['enabled'] = False
    c['cn']['tile'].update(enabled=True, weight=0.6)
    return c


def build(page, cfg):
    return page.evaluate(BUILDER, cfg)


def post(url, data):
    req = urllib.request.Request(url, data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req).read())


def main():
    which = sys.argv[1:] or ['default']
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        page = b.new_page(viewport={'width': 1800, 'height': 1100})
        page.on('console', lambda m: m.type == 'error' and print('[console]', m.text[:300]))
        page.goto(SERVER + '/', wait_until='networkidle', timeout=120000)
        page.wait_for_function('window.app && window.app.graph && window.LiteGraph', timeout=120000)
        time.sleep(2)
        for name in which:
            cfg = test_cfg() if name == 'test' else base_cfg()
            if name == 'app':
                cfg['app'] = True
            if name == 'marigold':
                cfg['cn']['depth']['enabled'] = False; cfg['cn']['marigold']['enabled'] = True
            r = build(page, cfg)
            (HERE / f'{name}_workflow.json').write_text(json.dumps(r['workflow'], indent=1), encoding='utf-8')
            (HERE / f'{name}_api.json').write_text(json.dumps(r['prompt'], indent=1), encoding='utf-8')
            print(name, 'nodes:', len(r['workflow']['nodes']), 'links:', len(r['workflow']['links']),
                  'groups:', len(r['workflow'].get('groups', [])), 'api nodes:', len(r['prompt']), 'warnings:', r['warnings'])
            if name == 'test':
                page.screenshot(path=str(HERE / 'test_canvas.png'))
        b.close()


if __name__ == '__main__':
    main()
