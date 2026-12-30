"""V-Gate, the third generation mode: every region in one pass.

Attention mode runs the cross attention once per region and Latent mode the whole
model. V-Gate keeps one prompt that holds all regions, leaves the attention map (Query
and Key) as the model made it, and changes the Values only: inside a region the tokens
of its own prompt are amplified (own strength) and those of the other regions
subtracted (cross strength). It needs no negative pass, so it works at CFG 1.

The calculation is in engine/vgate_core.py. This file reads the settings of Regional Prompter,
finds the tokens of each region and puts the calculation into the attention of the
model at hand: the cross attention of SD1.5, SD2, SDXL and Anima, and the joint
attention of Z-Image, Lumina2 and MOSS-Image. The U-Nets work on every web-ui, the
others exist on Forge Neo only.
"""
import re
import sys
from types import SimpleNamespace

import torch
from modules import extra_networks, prompt_parser

from scripts.regions import (KEYBASE, KEYBRK, KEYCOL, KEYCOMM, KEYPROMPT, KEYROW,
                             inpaintmaskdealer, makeimgtmp, matrixdealer)
from scripts.rows import groups
from scripts.negpip_engine import without_negative_words
import scripts.engine.vgate_core as core

ARCHITECTURES = ("unet", "anima", "zimage", "moss_image")
# How the regions meet. exact_mask is the default: the soft field reaches across
# narrow regions, so that with six in a row the hair takes the colour of next door
FIELDS = ["exact_mask", "voronoi_soft"]
OWN, CROSS, FIELD = 1.6, -1.2, FIELDS[0]

# Prompt mode finds its regions in the attention map, and needs a firmer hand: this is
# what the default strengths become there. 1 changes nothing there either
PROMPT_OWN, PROMPT_CROSS = 1.8, -1.65


def plain_header(text, base, common):
    """(text, use_base, use_common) with the base and the common prompt in front, cut off
    by BREAK. What stands before ADDCOMM is common and what stands before ADDBASE is the
    base, always. The core goes by the words instead, and takes the first region for the
    common prompt when it names neither a person nor a colour."""
    for key, wanted in ((KEYCOMM, common), (KEYBASE, base)):
        if wanted and key not in text:
            text = re.sub(rf"\b{KEYBRK}\b", key, text, count=1)
    header = {}
    while found := re.match(rf"(.*?)\b({'|'.join((KEYCOMM, KEYBASE, KEYCOL, KEYROW, KEYBRK))})\b", text, re.DOTALL):
        if found[2] not in (KEYCOMM, KEYBASE) or found[2] in header:
            break
        header[found[2]] = found[1].strip(" ,\r\n\t")
        text = text[found.end():]
    front = [header[key] for key in (KEYBASE, KEYCOMM) if header.get(key)]
    return (f" {KEYBRK} ".join(front + [text]),
            bool(header[KEYBASE]) if KEYBASE in header else base, bool(header[KEYCOMM]) if KEYCOMM in header else common)


def prompt_strengths(own, cross):
    """The own and cross strength of the settings, as Prompt mode uses them."""
    return (1.0 + (own - 1.0) * (PROMPT_OWN - 1.0) / (OWN - 1.0),
            1.0 + (cross - 1.0) * (PROMPT_CROSS - 1.0) / (CROSS - 1.0))


def diffusion_model(sd_model, forge):
    if forge:
        unet = getattr(getattr(sd_model, "forge_objects", None), "unet", None)
        return getattr(getattr(unet, "model", None), "diffusion_model", None)
    return getattr(getattr(sd_model, "model", None), "diffusion_model", None)


def architecture(sd_model, forge):
    """One of ARCHITECTURES, or None when V-Gate cannot run on this model."""
    found = core.detect_model_arch(diffusion_model(sd_model, forge))
    return found if found in ARCHITECTURES else None


def text_components(sd_model, arch, forge):
    """(tokenizer, chat template, the object whose engine cut the prompt into tokens)"""
    if forge:
        found = core.resolve_clip_components(sd_model, arch=arch)
        return found["text_tok"], found["chat_template"], sd_model

    # The embedder of A1111 and reForge does what the text engine of Forge does, under
    # slightly different names
    conditioner = getattr(sd_model, "conditioner", None)
    embedder = conditioner.embedders[0] if conditioner is not None else sd_model.cond_stage_model
    engine = SimpleNamespace(tokenize=embedder.tokenize, tokenize_line=embedder.tokenize_line, tokenizer=embedder.tokenizer,
                             chunk_length=embedder.chunk_length, id_start=embedder.id_start, id_end=embedder.id_end,
                             comma_token=embedder.comma_token, embeddings=embedder.hijack.embedding_db)
    return embedder.tokenizer, "{}", SimpleNamespace(text_processing_engine_l=engine)


class Plan:
    """What V-Gate needs to know about one prompt."""
    def __init__(self, **values):
        self.__dict__.update(values)
        self.restart()

    def restart(self):
        self.state = core.create_vgate_step_attn_state()


class VGate:
    def __init__(self):
        self.paused = False   # during a generation that is not Regional Prompter's
        self.undo = []
        self.reset()

    def reset(self):
        self.arch = None
        self.plans = []       # [[(last step, Plan), ...] for every image of the batch]
        self.hr_plans = []
        self.raw = []
        self.settings = None
        self.sigma = None
        self.sigmas = None
        self.progress = 0.5
        self.step = 0
        self.hires = False
        self.call = []        # (Plan, rows, which of them are positive) of the running call
        self.latent = (0, 0)
        self.text_length = 0

    @property
    def active(self):
        return bool(self.plans)

    ###################################################
    ##### Reading the prompt

    def parse(self, rp, text):
        prompt_mode = "Pro" in rp.mode
        divide = ("Prompt-Ex" if "Ex" in rp.mode else "Prompt") if prompt_mode else ("Vertical" if "Ver" in rp.mode else "Horizontal")
        settings = self.settings
        # neither AND nor the keyword of Prompt mode is known there
        text, use_base, use_common = re.sub(rf"\b(?:AND|{KEYPROMPT})\b", KEYBRK, text), rp.usebase, rp.usecom
        if not prompt_mode:
            text, use_base, use_common = plain_header(text, use_base, use_common)
        parsed = core.parse_regional_prompter_and_negpip(
            text,
            divide_mode=divide,
            divide_ratio=settings.ratios,
            use_base=use_base,
            use_common=use_common,
            enable_negpip=settings.negpip,
            negpip_pos_v=settings.negpip and settings.emphasis,
            negpip_scale=1.0,
            # the text encoders of these two act on (word:1.2) themselves
            preserve_native_style_emphasis=self.arch in ("unet", "anima"),
            auto_multi_subject_header=not prompt_mode,
        )
        if settings.flip and len(parsed.region_prompts) >= 2 and not prompt_mode:
            parsed.region_prompts = parsed.region_prompts[::-1]
            parsed.region_local_weights = parsed.region_local_weights[::-1]
            pieces = [s for s in [parsed.base_prompt, parsed.common_prompt] + parsed.region_prompts if s.strip()]
            parsed.clean_prompt = ", ".join(pieces) or parsed.clean_prompt
        return parsed

    def begin(self, rp, arch, prompts, negatives, settings):
        """Called while Regional Prompter processes the prompts. Returns them as the
        text encoder is to see them, without keywords and NegPiP weights."""
        self.reset()
        self.arch = arch
        self.settings = settings
        self.raw = list(prompts)
        rp.usebase = rp.usebase or any(KEYBASE in text for text in prompts)
        rp.usecom = rp.usecom or any(KEYCOMM in text for text in prompts)
        return [self.parse(rp, text).clean_prompt for text in prompts], [self.plain_negative(text) for text in negatives]

    def plain_negative(self, text):
        """The negative prompt has no regions here, and nothing turns a word around."""
        if self.settings.negpip:
            text = without_negative_words(text)
        joint = f" {KEYBRK} " if self.arch == "unet" else ", "
        parts = re.split(r"\b(?:%s)\b" % "|".join((KEYCOMM, KEYBASE, KEYCOL, KEYROW, KEYPROMPT, KEYBRK)), text)
        return joint.join(s.strip() for s in parts) if len(parts) > 1 else text

    def prepare(self, rp, p, start, count, hires=False):
        """Work out where the tokens of each region are, once the LoRAs of this batch are
        loaded. Embeddings that come with a LoRA take up tokens too."""
        self.plans, self.hr_plans = [], []
        known, again = {}, {}
        texts = [extra_networks.parse_prompt(text)[0] for text in self.raw[start:start + count]]
        # Random divides every image in a way of its own
        layouts = rp.layouts if "Ran" in rp.mode else None
        first = rp.layout_seed
        for i, text in enumerate(texts):
            if layouts:
                rp.layout_seed = layouts.of_image(start + i)
            key = text, rp.layout_seed
            if key not in known:
                known[key] = self._schedule(rp, p, text, (p.steps, None))
                if hires:
                    again[key] = self._schedule(rp, p, text, (p.steps, getattr(p, "hr_second_pass_steps", 0) or p.steps))
            self.plans.append(known[key])
            if hires:
                self.hr_plans.append(again[key])
            if i < len(p.prompts):
                p.prompts[i] = self.parse(rp, text).clean_prompt
        rp.layout_seed = first
        self._read_sigmas(p)
        return any(plan is not None for plans in self.plans for _, plan in plans)

    def _schedule(self, rp, p, text, steps):
        """[a:b:0.5] moves the tokens around, so every stretch gets a plan of its own."""
        return [(last, self._plan(rp, p, scheduled))
                for last, scheduled in prompt_parser.get_learned_conditioning_prompt_schedules([text], *steps)[0]]

    def _plan(self, rp, p, text):
        settings, arch = self.settings, self.arch
        tokenizer, template, engine = text_components(p.sd_model, arch, settings.forge)
        parsed = self.parse(rp, text)
        max_length = 1024 if arch == "unet" else 512
        tokens, local, everywhere, valid_len, valid_start = core.map_parsed_rp_negpip_to_token_specs(
            tokenizer, parsed, chat_template=template, max_length=max_length, arch=arch, forge_sd_model=engine)
        silent = list(getattr(parsed, "_non_content_indices", None) or [])

        regions, clauses = [], []
        field = settings.field
        if "Pro" in rp.mode and (len(parsed.region_prompts) >= 2 or parsed.rp_target_chunks):
            for weights in local:
                for token, weight in weights.items():
                    everywhere.setdefault(token, float(weight))
            found = core.parse_break_cutoff_plan(
                parsed.clean_prompt, parsed.region_prompts, tokenizer, chat_template=template, max_length=max_length,
                arch=arch, forge_sd_model=engine, thresholds=settings.threshold,
                base_header_prompt=parsed.base_prompt or parsed.common_prompt, rp_target_chunks=parsed.rp_target_chunks)
            clauses, valid_len, valid_start = found.clauses, found.valid_len, found.valid_start
            silent = list(found.non_content_indices or silent)
        elif len(tokens) >= 2:
            masks, weights, field = self._masks(rp, p, text, len(tokens))
            neutral = set(getattr(parsed, "_neutral_style_indices", None) or [])
            protected = set(getattr(parsed, "_protected_garment_indices", None) or [])
            regions = [core.RegionSpec(mask=masks[i], token_indices=tokens[i], w_own=settings.own, w_cross=settings.cross,
                                       weight=weights[i], local_token_weights=local[i],
                                       protected_cross_indices=protected, neutral_cross_indices=neutral)
                       for i in range(len(tokens))]

        filled = [region for region in regions if region.token_indices]
        if not (len(filled) >= 2 or clauses or everywhere or any(region.local_token_weights for region in regions)):
            return None

        scale = 1.0
        if "Pro" in rp.mode and rp.usebase:
            scale = min(max(1.0 - first_ratio(settings.base), 0.0), 1.0)
        own, cross = prompt_strengths(settings.own, settings.cross)
        return Plan(regions=regions, clauses=clauses, weights=everywhere, valid_len=valid_len, valid_start=valid_start,
                    field=field, silent=silent, ex_mode="prompt_ex_order" if "Ex" in rp.mode else "prompt",
                    own=1.0 + (own - 1.0) * scale,
                    cross=1.0 + (cross - 1.0) * scale)

    def _masks(self, rp, p, text, count):
        """The areas Regional Prompter assigns to the regions of this prompt, and how
        much of each is left to the region after the base ratio."""
        settings = self.settings
        field = settings.field
        text = re.sub(r"\bAND\b", KEYBRK, text)
        shape = SimpleNamespace(prompt=text, all_prompts=[text], height=p.height, width=p.width)

        if "Mas" in rp.mode:
            for key in (KEYCOL, KEYROW, KEYPROMPT):
                shape.prompt = shape.prompt.replace(key, KEYBRK)
            shape.all_prompts = [shape.prompt]
            inpaintmaskdealer(rp, shape, settings.base, rp.usebase, settings.mask)
            masks = [mask.detach().float().cpu() for mask in rp.regmasks]
            ratios = rp.bratios[0] if rp.bratios and isinstance(rp.bratios[0], list) else [0.0]
            weights = [min(max(1.0 - ratios[min(i, len(ratios) - 1)], 0.0), 1.0) if rp.usebase else 1.0 for i in range(len(masks))]
            if rp.usebase and rp.regbase is not None and float(rp.regbase.float().mean()) > 0.01:
                field = "exact_mask"
        else:
            if ("Ver" in rp.mode or "Hor" in rp.mode) and not rp.optbreak:
                keys = makeimgtmp(settings.ratios, rp.mode, rp.usecom, rp.usebase, False, 512, 512, options=",", inprocess=True)[:-1]
                for key in keys:
                    if key in (KEYCOMM, KEYBASE) and key in shape.prompt:
                        continue
                    shape.prompt = shape.prompt.replace(KEYBRK, key, 1)
            shape.region_count = count
            matrixdealer(rp, shape, settings.ratios, settings.base, rp.mode)
            masks, weights = random_masks(rp) if "Ran" in rp.mode else matrix_masks(rp)
            if len(masks) < count and "Ran" not in rp.mode:
                # more regions than the ratios have cells: divide evenly instead
                masks = core.make_grid_masks("rows" if "Ver" in rp.mode else "columns", ",".join(["1"] * count), height=64, width=64)
                weights = [min(max(1.0 - first_ratio(settings.base), 0.0), 1.0) if rp.usebase else 1.0] * count

        while len(masks) < count:
            masks.append(masks[-1].clone() if masks else torch.ones((1, 64, 64)))
            weights.append(weights[-1] if weights else 1.0)
        return masks, weights, field

    ###################################################
    ##### Following the sampler

    def _read_sigmas(self, p):
        predictor = getattr(getattr(getattr(getattr(p.sd_model, "forge_objects", None), "unet", None), "model", None), "predictor", None)
        sigmas = getattr(predictor, "sigmas", None)
        if not torch.is_tensor(sigmas) or not sigmas.numel():
            alphas = getattr(p.sd_model, "alphas_cumprod", None)
            sigmas = ((1 - alphas) / alphas) ** 0.5 if torch.is_tensor(alphas) else None
        self.sigmas = sigmas.detach().float().cpu().flatten() if sigmas is not None else None
        self.sigma = None

    def on_step(self, params, hires):
        """Called by the denoiser callback."""
        self.step = params.sampling_step
        self.hires = hires
        sigma = float(params.sigma.flatten()[0])
        if self.sigmas is not None:
            if type(getattr(params, "denoiser", None)).__name__ == "CFGDenoiserTimesteps":
                # DDIM and the like count in timesteps on A1111
                sigma = float(self.sigmas[min(max(int(sigma), 0), len(self.sigmas) - 1)])
            low, high = float(self.sigmas[self.sigmas > 0].min()), float(self.sigmas.max())
            if high > low:
                self.progress = min(max((high - sigma) / (high - low), 0.0), 1.0)

        plans = {id(plan): plan for one in self.plans + self.hr_plans for _, plan in one if plan is not None}.values()
        if self.sigma is not None and sigma > self.sigma + 1e-4:
            for plan in plans:
                plan.restart()
        elif self.sigma is not None and abs(sigma - self.sigma) > 1e-6:
            for plan in plans:
                core.advance_vgate_step_attn_state(plan.state)
        self.sigma = sigma

    def plan_of(self, image):
        plans = (self.hr_plans if self.hires and self.hr_plans else self.plans)
        schedule = plans[min(image, len(plans) - 1)]
        for last, plan in schedule:
            if self.step <= last:
                return plan
        return schedule[-1][1]

    def on_call(self, rows, x, context):
        """Called for every run of the model, before its first block."""
        self.latent = tuple(x.shape[-2:])
        self.text_length = context.shape[1] if context is not None else 0
        self.call = []
        if not rows:
            return
        plans = {}
        negative = []
        for (positive, image, _), own in groups(rows, by_image=True).items():
            if positive:
                plan = self.plan_of(image)
                if plan is not None:
                    plans.setdefault(id(plan), (plan, []))[1].extend(own)
            else:
                negative.extend(own)
        if len(plans) == 1 and sum(len(own) for _, own in plans.values()) + len(negative) == len(rows):
            plan = next(iter(plans.values()))[0]
            self.call = [(plan, None, [row[0] for row in rows])]
        else:
            self.call = [(plan, own, [True] * len(own)) for plan, own in plans.values()]

    ###################################################
    ##### The attention

    def _attend(self, kernel, plain, q, k, v, mask):
        """Run the kernel over the rows of each prompt, plain over what is left."""
        if len(self.call) == 1 and self.call[0][1] is None:
            plan, _, flags = self.call[0]
            return kernel(q, k, v, plan, flags, mask)
        out = plain(q, k, v, mask)
        for plan, own, flags in self.call:
            sliced = mask[own] if mask is not None and mask.shape[0] == q.shape[0] else mask
            out[own] = kernel(q[own], k[own], v[own], plan, flags, sliced).to(out.dtype)
        return out

    def _options(self, plan, flags):
        return dict(regions=plan.regions, valid_start=plan.valid_start, bg_mode=plan.field, feather=2, tau=0.08,
                    neg_indices=None, w_neg=-3.0, global_token_weights=plan.weights, cutoff_clauses=plan.clauses,
                    cutoff_w_own=plan.own, cutoff_w_cross=plan.cross, cutoff_tau=0.25, cutoff_scope="color_only",
                    non_content_indices=plan.silent, cond_batch_mask=flags, step_progress=self.progress,
                    cutoff_ex_mode=plan.ex_mode, attn_state=plan.state)

    def cross_attention(self, q, k, v, mask=None, grid=None):
        """(batch, heads, tokens, features) of a cross attention."""
        size = q.shape[2]
        height, width = grid if grid and grid[0] * grid[1] == size else core.infer_spatial_grid_from_seq_len(size, *self.latent)

        def kernel(q, k, v, plan, flags, mask):
            return core.apply_nregion_bipolar_cross_attention(q, k, v, h_tok=height, w_tok=width, valid_len=plan.valid_len,
                                                              attn_mask=mask, **self._options(plan, flags))
        return self._attend(kernel, scaled_attention, q, k, v, mask)

    def joint_attention(self, q, k, v, mask, image, text, grid):
        """The same where text and image share a sequence. image, text: (start, length)"""
        def kernel(q, k, v, plan, flags, mask):
            valid = min(plan.valid_len, text[1])
            return core.apply_nregion_bipolar_single_stream_attention(
                q, k, v, img_start=image[0], img_len=image[1], txt_start=text[0], txt_len=text[1] if text[0] == 0 else valid,
                h_tok=grid[0], w_tok=grid[1], valid_len=valid, attn_mask=mask, **self._options(plan, flags))
        return self._attend(kernel, scaled_attention, q, k, v, mask)

    ###################################################
    ##### Getting into the models

    def install(self, rp, model, rowmap):
        self.uninstall()

        def before(module, args, kwargs):
            context = kwargs.get("context", args[2] if len(args) > 2 else None)
            if self.paused or rp.hr_returner():
                self.call = []
            else:
                self.on_call(rowmap.rows(context, kwargs.get("transformer_options")), args[0], context)

        self.undo.append(model.register_forward_pre_hook(before, with_kwargs=True).remove)
        getattr(self, "_install_" + self.arch)(model)

    def _replace(self, owner, name, value):
        had = name in vars(owner)
        original = getattr(owner, name)
        setattr(owner, name, value)

        def restore():
            if had:
                setattr(owner, name, original)
            else:
                vars(owner).pop(name, None)
        self.undo.append(restore)

    def _install_unet(self, model):
        for name, module in model.named_modules():
            if name.endswith("attn2") and hasattr(module, "to_q"):
                self._replace(module, "forward", self._unet_forward(module, module.forward))

    def _unet_forward(self, module, original):
        def forward(x, context=None, *args, **kwargs):
            if context is None or not self.call:
                return original(x, context, *args, **kwargs)
            value = kwargs.get("value")
            heads = module.heads
            q, k, v = (t.view(t.shape[0], -1, heads, t.shape[-1] // heads).transpose(1, 2)
                       for t in (module.to_q(x), module.to_k(context), module.to_v(context if value is None else value)))
            out = self.cross_attention(q, k, v, kwargs.get("mask"))
            return module.to_out(out.transpose(1, 2).reshape(x.shape[0], -1, out.shape[-1] * heads))
        return forward

    def _install_anima(self, model):
        for block in model.blocks:
            module = block.cross_attn
            self._replace(module, "torch_attention_op", self._anima_attention(module.torch_attention_op))

    def _anima_attention(self, original):
        def torch_attention_op(q, k, v, *args, **kwargs):
            if not self.call:
                return original(q, k, v, *args, **kwargs)
            shape = q.shape
            q, k, v = (t.reshape(t.shape[0], -1, t.shape[-2], t.shape[-1]).transpose(1, 2) for t in (q, k, v))
            grid = (max(1, self.latent[0] // 2), max(1, self.latent[1] // 2))
            out = self.cross_attention(q, k, v, grid=grid)
            return out.transpose(1, 2).reshape(*shape[:-2], shape[-2] * shape[-1])
        return torch_attention_op

    def _install_zimage(self, model):
        patch = int(getattr(model, "patch_size", 2) or 2)
        multiple = int(getattr(model, "pad_tokens_multiple", None) or 1)

        def layout(length):
            """The text comes first, and either half is padded up to a multiple. The
            blocks that refine one half on its own have no room for both."""
            grid = tuple(-(-size // patch) for size in self.latent)
            image = grid[0] * grid[1]
            text = length - round_up(image, multiple)
            if text != round_up(self.text_length, multiple):
                return None
            return (text, image), (0, text), grid

        self._install_joint(model.layers[0].attention, layout)

    def _install_moss_image(self, model):
        def layout(length):
            """The image comes first, then the text, then the images to edit from."""
            grid = self.latent
            image = grid[0] * grid[1]
            if length < image + self.text_length:
                return None
            return (0, image), (image, self.text_length), grid

        self._install_joint(model.layers[0], layout)

    def _install_joint(self, block, layout):
        module = sys.modules[type(block).__module__]
        original = module.attention_function

        def attention_function(q, k, v, heads, mask=None, **kwargs):
            reshaped = kwargs.get("skip_reshape", False)
            found = layout(q.shape[2] if reshaped else q.shape[1]) if self.call else None
            if found is None:
                return original(q, k, v, heads, mask=mask, **kwargs)
            if not reshaped:
                q, k, v = (t.view(t.shape[0], -1, heads, t.shape[-1] // heads).transpose(1, 2) for t in (q, k, v))
            out = self.joint_attention(q, k, v, mask, *found)
            return out.transpose(1, 2).reshape(out.shape[0], -1, heads * out.shape[-1])

        self._replace(module, "attention_function", attention_function)

    def uninstall(self):
        for restore in reversed(self.undo):
            restore()
        self.undo = []

    def unload(self):
        self.uninstall()
        self.reset()


def scaled_attention(q, k, v, mask=None):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def round_up(n, multiple):
    return -(-n // multiple) * multiple


def first_ratio(text):
    try:
        return float(re.split("[,;]", text)[0])
    except (TypeError, ValueError):
        return 0.0


def matrix_masks(rp, size=64):
    """The cells of matrixdealer as masks, and the share of each its region keeps."""
    masks, weights = [], []
    for row in rp.aratios:
        for cell in row.cols:
            # rows are the outer division unless the columns come first
            vertical, horizontal = (cell, row) if "Ver" in rp.mode else (row, cell)
            top, left = int(round(size * vertical.st)), int(round(size * horizontal.st))
            bottom, right = max(top + 1, int(round(size * vertical.ed))), max(left + 1, int(round(size * horizontal.ed)))
            mask = torch.zeros((1, size, size))
            mask[:, min(top, size - 1):min(bottom, size), min(left, size - 1):min(right, size)] = 1.0
            masks.append(mask)
            weights.append(min(max(1.0 - (float(cell.base) if rp.usebase else 0.0), 0.0), 1.0))
    return masks, weights


def random_masks(rp, size=64):
    masks, weights = [], []
    for area in rp.ransors:
        mask = torch.nn.functional.interpolate(area.detach().float().cpu()[None, None], size=(size, size), mode="nearest")[0]
        share = float(mask.max())
        masks.append(mask / share if share > 1e-4 else mask)
        weights.append(min(share, 1.0) if rp.usebase and share > 1e-4 else 1.0)
    return masks, weights
