// Builds the "A1111 img2img + Tiled Diffusion" workflow inside the ComfyUI frontend.
// Called via page.evaluate(builderSource, cfg). Returns {workflow, prompt, warnings}.
async (cfg) => {
  const G = app.graph;
  G.clear();
  const warnings = [];
  const TH = LiteGraph.NODE_TITLE_HEIGHT;

  function N(type, opts = {}) {
    const n = LiteGraph.createNode(type);
    if (!n) throw new Error('Unknown node type ' + type);
    G.add(n);
    if (opts.title) n.title = opts.title;
    for (const [k, v] of Object.entries(opts.w || {})) {
      const wd = (n.widgets || []).find(x => x.name === k);
      if (!wd) throw new Error(`${type}: no widget "${k}" (has ${(n.widgets || []).map(x => x.name)})`);
      wd.value = v;
    }
    if (opts.size) n.size = [...opts.size];
    else { const s = n.computeSize(); n.size = [Math.max(s[0], opts.minW || 300), s[1]]; }
    if (opts.color) { n.color = opts.color[0]; n.bgcolor = opts.color[1]; }
    if (opts.mode !== undefined) n.mode = opts.mode;
    return n;
  }
  function L(a, out, b, inp) {
    const oi = typeof out === 'number' ? out : a.outputs.findIndex(o => o.name === out);
    const ii = typeof inp === 'number' ? inp : b.inputs.findIndex(i => i.name === inp);
    if (oi < 0) throw new Error(`${a.type}: no output ${out} (has ${a.outputs.map(o => o.name)})`);
    if (ii < 0) throw new Error(`${b.type}: no input ${inp} (has ${b.inputs.map(i => i.name)})`);
    const link = a.connect(oi, b, ii);
    if (!link) throw new Error(`link failed ${a.type}.${out} -> ${b.type}.${inp}`);
    return link;
  }
  function Slider(title, value, min, max, step, decimals) {
    if (cfg.app) return N(decimals > 0 ? 'PrimitiveFloat' : 'PrimitiveInt', { title, w: { value }, minW: 340 });
    const n = N('mxSlider', { title, size: [340, 36] });
    Object.assign(n.properties, { value, min, max, step, decimals, snap: true });
    n.configured = true;
    n.onPropertyChanged('value');
    n.size = [340, Math.floor(LiteGraph.NODE_SLOT_HEIGHT * 1.5)];
    return n;
  }
  function Note(text, w, h, color) {
    const n = N('MarkdownNote', { size: [w, h] });
    n.widgets[0].value = text;
    n.title = ' ';
    if (color) { n.color = color[0]; n.bgcolor = color[1]; }
    return n;
  }

  // ---------------------------------------------------------------- nodes
  const C = cfg;
  const BYPASS = 4;

  // 1 · Model
  const ckpt = N('Checkpoint Loader with Name (Image Saver)', { title: 'Stable Diffusion checkpoint', w: { ckpt_name: C.ckpt }, minW: 400 });
  const vae = N('VAELoader', { title: 'SD VAE', w: { vae_name: C.vae }, minW: 400 });
  const clipskip = N('CLIPSetLastLayer', { title: 'Clip skip  (-1 = A1111 "1",  -2 = A1111 "2")', w: { stop_at_clip_layer: C.clip_skip }, minW: 400 });

  // 2 · Prompts
  const pos = N('PrimitiveStringMultiline', { title: 'Prompt', w: { value: C.prompt }, size: [620, 200] });
  const neg = N('PrimitiveStringMultiline', { title: 'Negative prompt', w: { value: C.negative }, size: [620, 200] });

  // 3 · img2img
  const load = N('LoadImage', { title: 'img2img input image', w: { image: C.image }, size: [380, 460] });
  const seed = N('Seed (rgthree)', { title: 'Seed  (-1 = random)', w: { seed: C.seed }, minW: 340 });
  const samplerSel = N('Sampler Selector (Image Saver)', { title: 'Sampling method', w: { sampler_name: C.sampler }, minW: 340 });
  const schedSel = N('Scheduler Selector (Comfy) (Image Saver)', { title: 'Schedule type', w: { scheduler: C.scheduler }, minW: 340 });
  const steps = Slider('Sampling steps', C.steps, 1, 150, 1, 0);
  const cfgS = Slider('CFG Scale', C.cfg, 1, 30, 0.5, 1);
  const den = Slider('Denoising strength', C.denoise, 0, 1, 0.01, 2);
  const discard = N('PrimitiveBoolean', { title: 'Discard penultimate sigma (ON for DPM++ 3M SDE / DPM2)', w: { value: C.discard }, minW: 340 });

  // 4 · Tiled Diffusion
  const td = N('TiledDiffusion', { title: 'Tiled Diffusion', w: { method: C.td_method, tile_width: C.tile * 8, tile_height: C.tile * 8, tile_overlap: C.overlap * 8, tile_batch_size: C.tile_batch }, minW: 360 });
  const upLoad = N('UpscaleModelLoader', { title: 'Upscaler', w: { model_name: C.upscaler }, minW: 360 });
  const scale = Slider('Scale Factor', C.scale, 1, 8, 0.05, 2);
  const upImg = N('ImageUpscaleWithModel', { title: 'Upscale with model', minW: 360 });

  // 5 · ControlNet units
  const cn = {};
  // pre = { nodes: [...shown in the unit group], first, firstIn, last, lastOut, res: [node, inputName] | null }
  function unit(key, title, model, pre, w) {
    const u = { pre };
    u.loader = N('ControlNetLoader', { title: 'Model', w: { control_net_name: model }, minW: 380 });
    u.apply = N('ControlNetApplyAdvanced', { title: 'Control Weight / Starting / Ending step', w: { strength: w.weight, start_percent: w.start, end_percent: w.end }, minW: 380 });
    if (pre) u.preview = N('PreviewImage', { title: 'Preprocessor preview', size: [380, 300] });
    u.title = title; u.enabled = w.enabled;
    cn[key] = u;
  }
  function setDyn(node, name, value) {   // dynamic-combo sub widgets (e.g. DA3Render "output.normalization")
    const wd = (node.widgets || []).find(x => x.name === name || x.name.endsWith('.' + name));
    if (wd) wd.value = value; else warnings.push(`${node.type}: no widget ${name} (has ${(node.widgets||[]).map(x=>x.name)})`);
  }

  // Unit 0 · Depth Anything 3 (fast, sharp)
  const da3Load = N('LoadDA3Model', { title: 'Depth Anything 3 model', w: { model_name: 'depth_anything_3_mono_large.safetensors' }, minW: 380 });
  const da3Inf = N('DA3Inference', { title: 'Depth Anything 3 (resolution = detail)', w: { resolution: C.da3_res, resize_method: 'upper_bound_resize', mode: 'mono' }, minW: 380 });
  const da3Ren = N('DA3Render', { title: 'Depth map (v2_style = ControlNet-friendly)', w: { output: 'depth' }, minW: 380 });
  setDyn(da3Ren, 'normalization', 'v2_style'); setDyn(da3Ren, 'apply_sky_clip', false);
  unit('depth', 'ControlNet Unit 0 · Depth (Depth Anything 3)', C.cn.depth.model,
       { nodes: [da3Load, da3Inf, da3Ren], first: da3Inf, firstIn: 'image', last: da3Ren, lastOut: 'IMAGE' }, C.cn.depth);

  // Unit 0b · Marigold V2 (slow, most accurate). The 20B model nodes live in the engine; only run when this unit is on.
  const mgScale = N('ImageScaleToTotalPixels', { title: 'Marigold works at ~1 megapixel', w: { upscale_method: 'lanczos', megapixels: C.marigold_mp, resolution_steps: 16 }, minW: 380 });
  const mgPost = N('MarigoldV2PostProcess', { title: 'Marigold V2 depth map', w: { prediction: 'depth' }, minW: 380 });
  const mgFree = N('VRAM_Debug', { title: 'Unload Marigold from VRAM before sampling', w: { empty_cache: true, gc_collect: true, unload_all_models: true }, minW: 380 });
  unit('marigold', 'ControlNet Unit 0b · Depth (Marigold V2 — slow, most detail)', C.cn.marigold.model,
       { nodes: [mgScale, mgPost, mgFree], first: mgScale, firstIn: 'image', last: mgFree, lastOut: 'image_pass' }, C.cn.marigold);

  // Unit 1 · Segmentation (EoMT, real ADE20K colours)
  const eomt = N('EoMTADE20KSegmentation', { title: 'EoMT ADE20K segmentation', w: { model: C.eomt_model, precision: 'fp16' }, minW: 380 });
  unit('seg', 'ControlNet Unit 1 · Segmentation (EoMT)', C.cn.seg.model,
       { nodes: [eomt], first: eomt, firstIn: 'image', last: eomt, lastOut: 'seg_map' }, C.cn.seg);

  unit('tile', 'ControlNet Unit 2 · Tile', C.cn.tile.model, null, C.cn.tile);
  const canny = N('CannyEdgePreprocessor', { title: 'Canny', w: { low_threshold: 100, high_threshold: 200 }, minW: 380 });
  unit('canny', 'ControlNet Unit 3 · Canny', C.cn.canny.model,
       { nodes: [canny], first: canny, firstIn: 'image', last: canny, lastOut: 'IMAGE', res: [canny, 'resolution'] }, C.cn.canny);

  // Marigold V2 machinery (from ComfyUI's official template)
  const mgUnet = N('UNETLoader', { title: 'Marigold: Qwen-Image-Edit 2509 (int8)', w: { unet_name: 'qwen_image_edit_2509_int8_convrot.safetensors', weight_dtype: 'default' }, minW: 360 });
  const mgLora = N('LoraLoaderModelOnly', { title: 'Marigold V2 depth LoRA', w: { lora_name: 'marigold_v2_depth_log_stage2.safetensors', strength_model: 1.0 }, minW: 360 });
  const mgMS = N('ModelSamplingAuraFlow', { w: { shift: 1.73, sampling: 'img_to_img_velocity' }, minW: 300 });
  const mgCond = N('ConditioningLoader', { w: { conditioning_name: 'marigold_v2_depth_conditioning.safetensors' }, minW: 360 });
  const mgVae = N('VAELoader', { title: 'Marigold VAE', w: { vae_name: 'marigold_v2_depth_log_stage2_vae.safetensors' }, minW: 360 });
  const mgGuide = N('BasicGuider', { minW: 220 });
  const mgNoise = N('DisableNoise', { minW: 220 });
  const mgSel = N('KSamplerSelect', { w: { sampler_name: 'euler' }, minW: 220 });
  const mgSig = N('ManualSigmas', { w: { sigmas: '0.5, 0' }, minW: 220 });
  const mgEnc = N('VAEEncode', { minW: 220 });
  const mgSamp = N('SamplerCustomAdvanced', { minW: 260 });
  const mgDec = N('VAEDecode', { minW: 220 });

  // 7 · Output
  const saver = N('Image Saver', { title: 'Save (writes A1111-style PNG Info)', w: { filename: '%time_%basemodelname_%seed', path: 'A1111port', extension: 'png' }, minW: 380 });
  const cmp = N('Image Comparer (rgthree)', { title: 'Compare: result (A) vs upscaled input (B)', size: [700, 640] });

  // ⚙ Engine
  const smz = N('smZ Settings', { title: 'A1111 compatibility (GPU noise like A1111)', w: { RNG: 'gpu', sgm_noise_multiplier: false, 'Use previous prompt editing timelines': false }, minW: 380 });
  const posEnc = N('smZ CLIPTextEncode', { title: 'Prompt → A1111 parser', w: { parser: 'A1111', mean_normalization: true, multi_conditioning: true }, minW: 340 });
  const negEnc = N('smZ CLIPTextEncode', { title: 'Negative → A1111 parser', w: { parser: 'A1111', mean_normalization: true, multi_conditioning: true }, minW: 340 });
  const sizeIn = N('GetImageSize+', { title: 'input size', minW: 220 });
  const mW = N('SimpleMath+', { title: 'target W = W*scale //8*8', w: { value: '(a*b)//8*8' }, minW: 260 });
  const mH = N('SimpleMath+', { title: 'target H = H*scale //8*8', w: { value: '(a*b)//8*8' }, minW: 260 });
  const resize = N('ImageScale', { title: 'Lanczos to target size (as A1111)', w: { upscale_method: 'lanczos', crop: 'disabled' }, minW: 300 });
  const sizeUp = N('GetImageSize+', { title: 'upscaled size', minW: 220 });
  const mRes = N('SimpleMath+', { title: 'Pixel Perfect res = min(W,H)', w: { value: 'min(a,b)' }, minW: 260 });
  const enc = N('VAEEncode', { minW: 220 });
  const mSched = N('SimpleMath+', { title: 'schedule steps = steps + discard', w: { value: 'a+b' }, minW: 260 });
  const ksel = N('KSamplerSelect', { minW: 260 });
  const bsched = N('BasicScheduler', { w: { denoise: 1.0 }, minW: 260 });
  const trunc = N('Sigmas Truncate', { title: 'keep first <steps> sigmas', minW: 260 });
  const app0 = N('Sigmas Append', { title: 'append final 0', w: { value: 0.0, count: 1 }, minW: 260 });
  const mSplit = N('SimpleMath+', { title: 'A1111 img2img start = steps - int(denoise*steps) - 1', w: { value: 'a - (min(b,0.999)*a)//1 - 1' }, minW: 380 });
  const split = N('SplitSigmas', { minW: 260 });
  const noise = N('RandomNoise', { minW: 260 });
  const guider = N('CFGGuider', { minW: 260 });
  const samp = N('SamplerCustomAdvanced', { minW: 260 });
  const dec = N('VAEDecode', { minW: 220 });

  // ---------------------------------------------------------------- links
  L(ckpt, 'MODEL', smz, 0);
  L(ckpt, 'CLIP', clipskip, 'clip');
  L(clipskip, 'CLIP', posEnc, 'clip');
  L(clipskip, 'CLIP', negEnc, 'clip');
  L(pos, 'STRING', posEnc, 'text');
  L(neg, 'STRING', negEnc, 'text');

  // image prep: model upscale -> lanczos to exact A1111 size
  L(load, 'IMAGE', sizeIn, 'image');
  L(load, 'IMAGE', upImg, 'image');
  L(upLoad, 'UPSCALE_MODEL', upImg, 'upscale_model');
  L(sizeIn, 'width', mW, 'a'); L(scale, 0, mW, 'b');
  L(sizeIn, 'height', mH, 'a'); L(scale, 0, mH, 'b');
  L(upImg, 'IMAGE', resize, 'image');
  L(mW, 'INT', resize, 'width');
  L(mH, 'INT', resize, 'height');
  L(resize, 'IMAGE', sizeUp, 'image');
  L(sizeUp, 'width', mRes, 'a'); L(sizeUp, 'height', mRes, 'b');
  L(resize, 'IMAGE', enc, 'pixels');
  L(vae, 'VAE', enc, 'vae');

  // preprocessor internals
  L(da3Load, 'DA3_MODEL', da3Inf, 'da3_model');
  L(da3Inf, 'da3_geometry', da3Ren, 'da3_geometry');
  L(mgUnet, 'MODEL', mgLora, 'model');
  L(mgLora, 'MODEL', mgMS, 'model');
  L(mgMS, 'MODEL', mgGuide, 'model');
  L(mgCond, 'CONDITIONING', mgGuide, 'conditioning');
  L(mgScale, 'IMAGE', mgEnc, 'pixels');
  L(mgVae, 'VAE', mgEnc, 'vae');
  L(mgNoise, 'NOISE', mgSamp, 'noise');
  L(mgGuide, 'GUIDER', mgSamp, 'guider');
  L(mgSel, 'SAMPLER', mgSamp, 'sampler');
  L(mgSig, 'SIGMAS', mgSamp, 'sigmas');
  L(mgEnc, 'LATENT', mgSamp, 'latent_image');
  L(mgSamp, 'output', mgDec, 'samples');
  L(mgVae, 'VAE', mgDec, 'vae');
  L(mgDec, 'IMAGE', mgPost, 'image');
  L(mgPost, 'IMAGE', mgFree, 'image_pass');

  // ControlNet chain: depth (DA3) -> depth (Marigold) -> seg -> tile -> canny
  let p = [posEnc, 'CONDITIONING'], n = [negEnc, 'CONDITIONING'];
  for (const key of ['depth', 'marigold', 'seg', 'tile', 'canny']) {
    const u = cn[key];
    L(p[0], p[1], u.apply, 'positive');
    L(n[0], n[1], u.apply, 'negative');
    L(u.loader, 'CONTROL_NET', u.apply, 'control_net');
    if (u.pre) {
      L(resize, 'IMAGE', u.pre.first, u.pre.firstIn);
      if (u.pre.res) L(mRes, 'INT', u.pre.res[0], u.pre.res[1]);
      L(u.pre.last, u.pre.lastOut, u.apply, 'image');
      L(u.pre.last, u.pre.lastOut, u.preview, 'images');
    } else {
      L(resize, 'IMAGE', u.apply, 'image');
    }
    p = [u.apply, 'positive']; n = [u.apply, 'negative'];
  }

  // model: smZ -> Tiled Diffusion -> guider
  L(smz, 0, td, 'model');
  L(td, 'MODEL', guider, 'model');
  L(p[0], p[1], guider, 'positive');
  L(n[0], n[1], guider, 'negative');
  L(cfgS, 0, guider, 'cfg');

  // sampler + A1111 sigma schedule
  L(samplerSel, 'sampler', ksel, 'sampler_name');
  L(smz, 0, bsched, 'model');
  L(schedSel, 'scheduler', bsched, 'scheduler');
  L(steps, 0, mSched, 'a'); L(discard, 'BOOLEAN', mSched, 'b');
  L(mSched, 'INT', bsched, 'steps');
  L(bsched, 'SIGMAS', trunc, 'sigmas');
  L(steps, 0, trunc, 'sigmas_until');
  L(trunc, 'SIGMAS', app0, 'sigmas');
  L(steps, 0, mSplit, 'a'); L(den, 0, mSplit, 'b');
  L(app0, 'SIGMAS', split, 'sigmas');
  L(mSplit, 'INT', split, 'step');

  L(seed, 0, noise, 'noise_seed');
  L(noise, 'NOISE', samp, 'noise');
  L(guider, 'GUIDER', samp, 'guider');
  L(ksel, 'SAMPLER', samp, 'sampler');
  L(split, 'low_sigmas', samp, 'sigmas');
  L(enc, 'LATENT', samp, 'latent_image');
  L(samp, 'output', dec, 'samples');
  L(vae, 'VAE', dec, 'vae');

  // output + metadata
  L(dec, 'IMAGE', saver, 'images');
  L(dec, 'IMAGE', cmp, 'image_a');
  L(resize, 'IMAGE', cmp, 'image_b');
  L(steps, 0, saver, 'steps');
  L(cfgS, 0, saver, 'cfg');
  L(ckpt, 'model_name', saver, 'modelname');
  L(samplerSel, 'sampler_name', saver, 'sampler_name');
  L(schedSel, 'scheduler_name', saver, 'scheduler');
  L(pos, 'STRING', saver, 'positive');
  L(neg, 'STRING', saver, 'negative');
  L(seed, 0, saver, 'seed_value');
  L(sizeUp, 'width', saver, 'width');
  L(sizeUp, 'height', saver, 'height');
  L(den, 0, saver, 'denoise');

  // ---------------------------------------------------------------- layout
  const GAP = 24, PAD = 24, GT = 56;
  function groupAt(title, x, y, cols, color, extraW = 0) {
    let cx = x + PAD, maxBottom = y + GT;
    for (const col of cols) {
      let cy = y + GT, cw = 0;
      for (const nd of col) {
        nd.pos = [cx, cy + TH];
        cy += nd.size[1] + TH + GAP;
        cw = Math.max(cw, nd.size[0]);
      }
      maxBottom = Math.max(maxBottom, cy);
      cx += cw + GAP;
    }
    const w = cx - x - GAP + PAD + extraW, h = maxBottom - y - GAP + PAD;
    const g = new LiteGraph.LGraphGroup(title);
    g.pos = [x, y]; g.size = [w, h]; g.color = color; g.font_size = 26;
    G.add(g);
    return { x, y, w, h, g };
  }
  const COL = { model: '#3f789e', prompt: '#3f789e', i2i: '#3f789e', td: '#88A', cn: '#8A8', ad: '#b58b2a', out: '#a1309b', eng: '#444' };

  const header = Note(cfg.header, 1100, 230, ['#233', '#355']);
  const toggles = N('Fast Groups Bypasser (rgthree)', { title: 'Enable / disable  (like the A1111 "Enable" checkboxes)', size: [520, 230] });
  toggles.properties.matchTitle = 'ControlNet|Tiled Diffusion';
  toggles.properties.sort = 'position';
  header.pos = [0, 0 + TH];
  toggles.pos = [1130, 0 + TH];

  let y = 300;
  const gModel = groupAt('1 · Model', 0, y, [[ckpt, vae, clipskip]], COL.model);
  const gPrompt = groupAt('2 · Prompts', gModel.w + 30, y, [[pos], [neg]], COL.prompt);
  y += Math.max(gModel.h, gPrompt.h) + 40;

  const nSampling = Note(cfg.samplingNote, 380, 300);
  const gI2I = groupAt('3 · img2img', 0, y, [[load], [seed, samplerSel, schedSel, steps, cfgS, den, discard], [nSampling]], COL.i2i);
  const nTD = Note(cfg.tdNote, 380, 300);
  const gTD = groupAt('Tiled Diffusion  (+ upscaler)', gI2I.w + 30, y, [[td, upLoad, scale, upImg], [nTD]], COL.td);
  y += Math.max(gI2I.h, gTD.h) + 40;

  let x = 0, rowH = 0;
  const cnGroups = [];
  for (const key of ['depth', 'marigold', 'seg', 'tile', 'canny']) {
    const u = cn[key];
    const col = [u.loader]; if (u.pre) col.push(...u.pre.nodes); col.push(u.apply); if (u.preview) col.push(u.preview);
    const g = groupAt(u.title, x, y, [col], COL.cn);
    cnGroups.push([g, u]);
    x += g.w + 30; rowH = Math.max(rowH, g.h);
  }
  y += rowH + 40;

  const gOut = groupAt('Output', 0, y, [[saver], [cmp]], COL.out);

  // engine, to the right of everything
  const ex = Math.max(x, gTD.x + gTD.w, gPrompt.x + gPrompt.w, gOut.x + gOut.w) + 120;
  const nEng = Note(cfg.engineNote, 380, 260, ['#432', '#653']);
  groupAt('⚙ Engine — wiring that reproduces A1111 (no need to touch)', ex, 300, [
    [nEng, smz],
    [posEnc, negEnc, sizeIn, mW, mH, resize, sizeUp, mRes, enc],
    [mSched, ksel, bsched, trunc, app0, mSplit, split],
    [noise, guider, samp, dec],
    [mgUnet, mgLora, mgMS, mgCond, mgVae, mgGuide],
    [mgNoise, mgSel, mgSig, mgEnc, mgSamp, mgDec],
  ], COL.eng);

  // enable / bypass states
  for (const [g, u] of cnGroups) {
    if (!u.enabled) for (const nd of [u.loader, ...(u.pre ? u.pre.nodes : []), u.apply, u.preview]) if (nd) nd.mode = BYPASS;
  }
  if (!cfg.tiled) td.mode = BYPASS;

  if (cfg.app) {
    const W = (node, name, extra, label) => {
      label = label || node.title;
      const wd = (node.widgets || []).find(x => x.name === name); if (wd) wd.label = label;
      const inp = (node.inputs || []).find(x => x.widget && x.widget.name === name); if (inp) inp.label = label;
      return extra ? [node.id, name, extra] : [node.id, name];
    };
    G.extra = G.extra || {};
    G.extra.linearMode = true;
    G.extra.linearData = {
      inputs: [
        W(load, 'image', null, 'Input image'), W(pos, 'value', { height: 110 }, 'Prompt'), W(neg, 'value', { height: 80 }, 'Negative prompt'),
        W(ckpt, 'ckpt_name', null, 'Checkpoint'), W(samplerSel, 'sampler_name', null, 'Sampling method (use _gpu SDE variants)'), W(schedSel, 'scheduler', null, 'Schedule type'),
        W(steps, 'value', null, 'Sampling steps'), W(cfgS, 'value', null, 'CFG Scale'), W(den, 'value', null, 'Denoising strength'), W(seed, 'seed', null, 'Seed (-1 = random)'),
        W(discard, 'value', null, 'Discard penultimate sigma (DPM++ 3M SDE)'),
        W(upLoad, 'model_name', null, 'Upscaler'), W(scale, 'value', null, 'Scale factor'), W(td, 'method', null, 'Tiled Diffusion method'),
        W(cn.depth.apply, 'strength', null, 'Depth weight (Depth Anything 3, 0 = off)'), W(cn.seg.apply, 'strength', null, 'Segmentation weight (EoMT, 0 = off)'),
        W(cn.tile.apply, 'strength', null, 'Tile weight (0 = off)'), W(cn.canny.apply, 'strength', null, 'Canny weight (0 = off)'),
      ],
      outputs: [saver.id, cn.depth.preview.id, cn.seg.preview.id],
    };
    for (const [k, t] of [['depth', 'Depth weight (0 = off)'], ['seg', 'Segmentation weight (0 = off)'], ['tile', 'Tile weight (0 = off)'], ['canny', 'Canny weight (0 = off)']]) {
      cn[k].apply.title = t;
      if (!cn[k].enabled && k !== 'marigold') { for (const nd of [cn[k].loader, ...(cn[k].pre ? cn[k].pre.nodes : []), cn[k].apply, cn[k].preview]) if (nd) nd.mode = 0; cn[k].apply.widgets.find(w => w.name === 'strength').value = 0; }
    }
  }
  G.setDirtyCanvas(true, true);
  const workflow = G.serialize();
  const prompt = await app.graphToPrompt();
  return { workflow, prompt: prompt.output, warnings };
}
