import copy
import re
import sys
from pprint import pprint
import torch
from modules import devices, shared, extra_networks
from modules.script_callbacks import CFGDenoisedParams, CFGDenoiserParams
from torchvision.transforms import InterpolationMode, Resize  # Mask.
import scripts.attention as att
from scripts.regions import floatdef
from scripts.attention import makerrandman
from scripts.blocks import areas_of, varied
from scripts.lora_compat import regional_loader
from scripts.negpip_engine import text_axis
from scripts.rows import split_rows, token_length

from modules import launch_utils
forge = launch_utils.git_tag()[0:2] == "f2" or launch_utils.git_tag().split(" ")[0] == "neo"
reforge = launch_utils.git_tag()[0:2] == "f1" or launch_utils.git_tag().split(" ")[0] == "classic"

try:
    from modules import sd_hijack
except (ImportError, ModuleNotFoundError):
    sd_hijack = None

if forge:
    from modules.script_callbacks import AfterCFGCallbackParams, on_cfg_after_cfg

denoised_params = AfterCFGCallbackParams if forge else CFGDenoisedParams

islora = True
in_hr = False
layer_name = "lora_layer_name"
orig_Linear_forward = None

saved_lora_functional = None
saved_load_networks = None
installed_load_networks = None
saved_te_forwards = []
saved_unet_wrappers = []
saved_cond_patchers = []
saved_lora_model = None
region_lora_active = False

# what online_lora was before Latent mode turned it on, None while it has not.
# Kept here rather than on the script, which is reset before the unload runs:
# restoring from there set online_lora to False after every generation, RP
# active or not, and broke the LoRA on the GGUF and low bit Flux models (#409)
saved_online_lora = None

lactive = False
nactive = False
labug =False
MINID = 1000
MAXID = 10000
LORAID = MINID # Discriminator for repeated lora usage / across gens, presumably.

def setuploras(self):
    global lactive, labug, islora, orig_Linear_forward, saved_lora_functional, layer_name, region_lora_active, saved_lora_model
    lactive = True
    labug = self.debug
    islora = self.isbefore15
    layer_name = self.layer_name

    # Latent blending is independent of region LoRA switching. In particular the
    # LLM models only support global LoRAs, which must use the host unchanged.
    if (forge or reforge) and not hook_neo_cond_batch(self):
        hook_unet_wrapper(self)
    if forge and not self.region_lora:
        return
    if region_lora_active:
        return
    region_lora_active = True
    saved_lora_model = shared.sd_model
    if hasattr(shared.opts, "lora_functional"):
        saved_lora_functional = shared.opts.lora_functional

    if saved_lora_functional is not None:
        if 150 <= self.ui_version <= 159 or self.slowlora:
            shared.opts.lora_functional = False
        else:
            shared.opts.lora_functional = True

    is15 = 150 <= self.ui_version <= 159
    if orig_Linear_forward is None:
        orig_Linear_forward = torch.nn.Linear.forward
        torch.nn.Linear.forward = h15_Linear_forward if is15 else h_Linear_forward

    if forge:
        from backend.args import dynamic_args
        global saved_online_lora
        if saved_online_lora is None:
            saved_online_lora = dynamic_args["online_lora"]
        dynamic_args["online_lora"] = True
        import networks as net
        global saved_load_networks, installed_load_networks
        saved_load_networks = net.load_networks
        # Only regional switching needs unit patches. The native loader owns file
        # formats, model mappings, caching and its backend-specific return value.
        installed_load_networks = regional_loader(net.load_networks)
        net.load_networks = installed_load_networks

        if not hook_text_encoder_start(shared.sd_model.forge_objects.clip):
            print("Regional Prompter: could not find a place to watch the text encoder, the region LoRA will not switch")


def setup_blending(self):
    """Prompt mode in Latent has no LoRAs to switch, but its regions have to be put
    together all the same. On A1111 the denoised callback does it."""
    global lactive, labug
    if not (forge or reforge):
        return
    lactive, labug = True, self.debug
    if not hook_neo_cond_batch(self):
        hook_unet_wrapper(self)


def hook_unet_wrapper(self):
    unet = shared.sd_model.forge_objects.unet
    if any(patcher is unet for _, patcher, _, _ in saved_unet_wrappers):
        return
    original = unet.model_options.get("model_function_wrapper")

    def wrapper(apply, params):
        if original is not None:
            apply_original = apply
            apply = lambda x, t, **c: original(apply_original, dict(params, input=x, timestep=t, c=c))
        return denoised_callback_s(apply, params, p3=self)

    saved_unet_wrappers.append((shared.sd_model, unet, original, wrapper))
    unet.set_model_unet_function_wrapper(wrapper)

# the first linear of the first layer. Qwen3.5 (MOSS-Image) starts with a linear
# attention layer, which has no q_proj
TE_TRIPWIRES = ("layers.0.self_attn.q_proj", "layers.0.linear_attn.in_proj_qkv")


def hook_text_encoder_start(clip):
    """RP needs one point inside the text encoder to notice that the next
    region's prompt is being encoded, so that the region LoRA can be switched
    there. Which encoder that is depends on the model: clip_l on SD and SDXL,
    and on Forge Neo it is an LLM instead - qwen3 for Z-Image, qwen3_06b for
    Anima, qwen3vl_4b for Krea2, qwen35_9b for MOSS-Image - so go by the shape
    of the module path rather than by the name of the encoder."""
    encoders = dict(clip.cond_stage_model.named_children())
    # keep the previous choice where it exists, the first attention of CLIP-L
    order = (["clip_l"] if "clip_l" in encoders else []) + [k for k in encoders if k != "clip_l"]

    for key in order:
        for name, module in encoders[key].named_modules():
            if name.endswith(TE_TRIPWIRES):
                if not hasattr(module, "_regional_prompter_forward"):
                    module._regional_prompter_forward = module.forward
                    saved_te_forwards.append((module, "forward" in module.__dict__))
                module.forward = forge_linear_forward.__get__(module)
                return True
    return False


###################################################
###### Latent method on the Forges, and everything that needs the regions one by one
# The Forges make no promise to compute every region in one call. The sampling
# function pops as many conditionings as it thinks will fit in the free VRAM and calls
# the model function wrapper once per batch, so the number of regions the wrapper is
# handed changes from step to step, with the batch size, and with whatever else is on
# the card. Forge Neo also computes them one by one as soon as batch_cond_uncond is
# off, and drops the negative pass altogether at CFG 1. Guessing at the batch cannot be
# made reliable, and got the U-Nets wrong on Neo in Latent mode for exactly that reason.
#
# So replace the function that does the batching instead. There the whole list of
# conditionings arrives at once and in order, one call per step, and the regions
# can simply be summed under their masks. That is also less memory than before,
# since one region is on the card at a time rather than all of them.

def batching_module():
    """The module whose sampling function hands the conditionings to
    calc_cond_uncond_batch: Forge and Forge Neo, or Forge Classic. None where it is
    done in another way, as on A1111 and recent reForge."""
    try:
        from backend.sampling import sampling_function as sf
        return sf
    except ImportError:
        pass
    samplers = sys.modules.get("ldm_patched.modules.samplers")
    function = getattr(samplers, "sampling_function", None)
    if "calc_cond_uncond_batch" in getattr(getattr(function, "__code__", None), "co_names", ()):
        return samplers
    return None


def region_filters(self, x, count):
    """The region masks at the resolution of this latent. Anima and Krea2 carry a
    five dimensional Wan latent, so the mask gains a frame axis to line up."""
    if "Pro" in self.mode:
        # made from the attention maps by denoiser_callback_s, for every image on its own
        if not att.maskready:
            return [torch.full((1, 1, 1), 1.0 if i == 0 else 0.0, device=x.device) for i in range(count)]
        per = len(self.filters) // max(1, x.shape[0])
        return [torch.stack([self.filters[b * per + i] for b in range(x.shape[0])]).to(x.dtype) for i in range(per)]

    five = x.dim() == 5
    c = x.shape[1]
    h, w = (x.shape[3], x.shape[4]) if five else (x.shape[2], x.shape[3])

    ready = self.filters and getattr(self, "filtershw", None) == (h, w)
    if not ready:
        if "Ran" in self.mode:
            images = range(x.shape[0]) if varied(self) else (0,)
            sors = [[area.reshape(1, *area.shape[-2:]) for area in fitted(areas_of(self, image), h, w)] for image in images]
            # (images, 1, h, w) where they differ
            self.filters = [torch.stack(regions) for regions in zip(*sors)] if len(images) > 1 else sors[0]
        else:
            masks = (self.regmasks, self.regbase) if "Mask" in self.mode else self.aratios
            self.filters = makefilters(c, h, w, masks, self.mode, self.usebase, self.bratios, "Mas" in self.mode)
        self.filtershw = (h, w)

    filters = [f if torch.is_tensor(f) else torch.full((c, h, w), float(f), device=x.device) for f in self.filters]
    if five:
        filters = [f.unsqueeze(-3) if f.dim() > 2 else f for f in filters]
    return filters


def image_groups(conds, batch, alike=True):
    """[(images, conditionings), ...] with one conditioning per region, in their order.

    Forge Neo splits a batch whose prompts differ in length: a conditioning then names
    the images it is for in batch_indices, and there are more of them than regions.
    alike: the images can share a call. images is None when that is the whole batch."""
    split = any("batch_indices" in one for one in conds)
    if not split and alike:
        return [(None, conds)]
    if not split and not hasattr(batching_module(), "conditioning_batch"):
        return [(None, conds)]  # no way to compute one image of the batch alone here

    order = [(one.get("rp_term", i), one) for i, one in enumerate(conds)]
    found = {}
    for image in range(batch):
        own = sorted((term for term in order if image in term[1].get("batch_indices", range(batch))), key=lambda term: term[0])
        key = tuple(id(one) for _, one in own) + (() if alike else (image,))
        found.setdefault(key, ([one for _, one in own], []))[1].append(image)
    return [(images, [of_images(one, images, batch) for one in own]) for own, images in found.values()]


def of_images(entry, images, batch):
    """A conditioning cut down to some of the images it is for."""
    held = list(entry.get("batch_indices", range(batch)))
    if held == images and "batch_indices" in entry:
        return entry
    rows = [held.index(image) for image in images]
    conds = {key: value._copy_with(value.cond[rows])
             if torch.is_tensor(value.cond) and value.cond.dim() and value.cond.shape[0] == len(held) else value
             for key, value in entry["model_conds"].items()}
    return dict(entry, batch_indices=images, model_conds=conds)


def with_text(entry, cond):
    """The same conditioning with another text."""
    held = entry["model_conds"]["c_crossattn"]
    return dict(entry, model_conds=dict(entry["model_conds"], c_crossattn=held._copy_with(cond)))


def joined_regions(self, entries, spans):
    """One conditioning holding every region's prompt, which region each of its tokens
    came from, and where the NegPiP words are. None when they do not fit together."""
    held = [one.get("model_conds", {}).get("c_crossattn") for one in entries]
    if any(one is None for one in held):
        return None
    raw = [one.cond for one in held]
    axis = text_axis(self.dit_kind, raw[0])
    if len({one.shape[:axis] + one.shape[axis + 1:] for one in raw}) > 1:
        return None

    owner = torch.cat([torch.full((one.shape[axis],), i, dtype=torch.long) for i, one in enumerate(raw)])
    moved, at = [], 0
    for one, own in zip(raw, spans):
        moved += [(at + start, at + end, weights) for start, end, weights in own]
        at += one.shape[axis]
    return with_text(entries[0], torch.cat(raw, dim=axis)), owner, moved


# Images divided differently need an attention mask each, of tokens times tokens. Up to
# this many entries they go through the model together, beyond it one by one
LARGEST_MASKS = 2 ** 28


def regional_batch(self, original, model, cond, uncond, x_in, timestep, model_options):
    """Stands in for calc_cond_uncond_batch: the prediction of the positive prompt
    with every region where it belongs, and that of the negative one.

    Attention mode joins every region's prompt into one context and runs the model
    once, with the attention masked so that an image token only sees the text of its
    own region. The regions still share the image half of the attention, which is what
    keeps it one picture rather than a collage. Latent mode runs the model once per
    region. NegPiP on the DiT models adds its words to either on the way."""
    batch = x_in.shape[0]
    words = self.words if self.words.live and self.words.kind != "UNet" else None
    attention = getattr(self, "dit_attn", False)
    latent = "La" in self.calc and lactive
    regional = (attention or latent) and len(cond) > 1 and not self.hr_returner()

    if not regional and words is None:
        return original(model, cond, uncond, x_in, timestep, model_options)

    def run(positive, negative, spans=(), owner=None, rows=None):
        self.layout_rows = rows
        if words is not None:
            words.spans = list(spans)
            words.text_base = x_in.shape[-2] * x_in.shape[-1]
        att.set_neo_context(owner, [span[:2] for span in spans])
        try:
            return original(model, positive, negative, x_in, timestep, model_options)
        finally:
            self.layout_rows = None
            att.set_neo_context(None)
            if words is not None:
                words.spans = []

    def add_words(entry, positive, images, region):
        if words is None:
            return entry, []
        text, spans = words.extend(entry["model_conds"]["c_crossattn"].cond, words.get(positive, images[0] if images else 0, region))
        return (with_text(entry, text), spans) if spans else (entry, [])

    alike = words is None or words.alike
    layouts = attention and varied(self)
    if layouts and batch * (x_in.shape[-2] * x_in.shape[-1] / 4) ** 2 > LARGEST_MASKS:
        alike = False
    out_cond, covered, first = (torch.zeros_like(x_in) for _ in range(3))

    for images, entries in image_groups(cond, batch, alike):
        own = member(images, x_in)
        extended = [add_words(entry, True, images, i) for i, entry in enumerate(entries)]

        if regional and attention:
            joined = joined_regions(self, [entry for entry, _ in extended], [spans for _, spans in extended])
            if joined is not None:
                entry, owner, spans = joined
                out_cond += run([entry], None, spans, owner, tuple(images or range(batch)) if layouts else None)[0]
                covered += own
                continue

        filters = region_filters(self, x_in, len(entries)) if regional and latent else []
        if len(filters) < len(entries):
            if regional and labug:
                print(f"Regional Prompter: {len(entries)} regions but {len(filters)} masks, leaving it alone")
            filters = [torch.full((1, 1, 1), 1.0 / len(entries))] * len(entries)

        for i, (entry, spans) in enumerate(extended):
            if region_lora_active:
                regioner.set_region(i)
            self.rowmap.region = i
            region_out = run([entry], None, spans)[0]
            share = filters[i].to(device=x_in.device, dtype=x_in.dtype) * own
            out_cond += region_out * share
            covered += share
            if i == 0:
                first += region_out

    self.rowmap.region = None
    if uncond is None:
        out_uncond = torch.zeros_like(x_in)
    else:
        if region_lora_active:
            regioner.set_region(len(cond))
        if words is None or not any(words.get(False, image) for image in range(batch)):
            _, out_uncond = original(model, [], uncond, x_in, timestep, model_options)
        else:
            out_uncond = torch.zeros_like(x_in)
            for images, entries in image_groups(uncond, batch, alike):
                for entry in entries:
                    entry, spans = add_words(entry, False, images, 0)
                    out_uncond += run([], [entry], spans)[1]

    # an area no region claims shows the negative prompt alone, as on A1111, or the
    # first region when there is no negative pass
    out_cond += (1 - covered) * (first if uncond is None else out_uncond)

    # The guidance is multiplied by the sum of the strengths, one for each region
    strength = sum(one.get("strength", 1.0) for one in cond if 0 in one.get("batch_indices", (0,)))
    if regional and strength and abs(strength - 1.0) > 1e-6:
        out_cond = out_uncond + (out_cond - out_uncond) / strength
    return out_cond, out_uncond


def member(images, x):
    """1 for the images of a batch that are in the list, 0 for the others."""
    out = torch.zeros((x.shape[0],) + (1,) * (x.dim() - 1), device=x.device, dtype=x.dtype)
    out[slice(None) if images is None else images] = 1
    return out


def normalise_cond_strengths(model, x, timestep, uncond, cond, cond_scale, model_options, seed):
    """The Forges multiply the guidance by the sum of the conditioning strengths. That
    is meant for the edit models, where one conditioning carries a real weight,
    but composable diffusion gives every prompt a strength of 1, so the sum comes
    out as the number of regions: two regions doubled the CFG, three tripled it.

    The old path did not need this. It leaves every region's slot holding
    region * mask + uncond * (1 - mask), and the terms the extra counting adds are
    exactly the ones that cancel - which is also why it is written that way on
    A1111. Blending the regions into one prediction instead loses that, so the
    strengths are scaled to sum to one. They are divided out again where the
    predictions are averaged, so this leaves the result alone and only puts the
    guidance back where the user set it."""
    if nactive and cond is not None and len(cond) > 1:
        # with batch_indices only the conditionings of the same image add up
        total = sum(one.get("strength", 1.0) for one in cond if 0 in one.get("batch_indices", (0,)))
        if total:
            for one in cond:
                one["strength"] = one.get("strength", 1.0) / total
    return model, x, timestep, uncond, cond, cond_scale, model_options, seed


# Where the replaced function keeps the one it replaced. The name has to be one that no
# other extension uses. Extensions that grew out of this one, V-Gate Regional among
# them, look for "rp_original" when they clean up, and they clean up on every
# generation, switched on or not: they took this hook out right after it was put in, and
# Latent mode came out with all regions mixed into each other.
HOOK_MARK = "_regional_prompter_original"
nowner = None   # the script whose generation is running
nbusy = False


def hook_neo_cond_batch(self):
    global nactive, nowner
    sf = batching_module()
    if sf is None:
        return False
    nactive, nowner = True, self

    unet = shared.sd_model.forge_objects.unet
    if hasattr(unet, "add_conditioning_modifier"):
        unet.add_conditioning_modifier(normalise_cond_strengths, ensure_uniqueness=True)
        if not any(patcher is unet for _, patcher in saved_cond_patchers):
            saved_cond_patchers.append((shared.sd_model, unet))

    if hasattr(sf.calc_cond_uncond_batch, HOOK_MARK):
        return True

    original = sf.calc_cond_uncond_batch

    def calc_cond_uncond_batch(model, cond, uncond, x_in, timestep, model_options):
        global nbusy
        # busy: another extension put its own around this one, and this is the call
        # that comes back through it
        if not nactive or nbusy or not cond:
            return original(model, cond, uncond, x_in, timestep, model_options)
        nbusy = True
        whole = lambda: regional_batch(nowner, original, model, cond, uncond, x_in, timestep, model_options)
        try:
            if nowner.start.wanted(nowner):
                return nowner.start.predict(nowner, original, whole, model, cond, uncond, x_in, timestep, model_options)
            return whole()
        finally:
            nbusy = False

    setattr(calc_cond_uncond_batch, HOOK_MARK, original)
    sf.calc_cond_uncond_batch = calc_cond_uncond_batch
    hook_cond_order(sf)
    return True


def hook_cond_order(sf):
    """Prompts of different length arrive grouped by length on Forge Neo, which loses
    the order of the regions as soon as the images of a batch differ. Note which
    region each group is, going through them the same way it does."""
    original = getattr(sf, "compile_weighted_conditions", None)
    shape = getattr(sys.modules.get("backend.sampling.condition"), "conditioning_shape", None)
    if original is None or shape is None or hasattr(original, HOOK_MARK):
        return

    def compile_weighted_conditions(cond, weights):
        compiled = original(cond, weights)
        if isinstance(cond, list):
            keys = dict.fromkeys((term, shape(cond[index]), weight)
                                 for image in weights for term, (index, weight) in enumerate(image))
            if len(keys) == len(compiled):
                for key, one in zip(keys, compiled):
                    one["rp_term"] = key[0]
        return compiled

    setattr(compile_weighted_conditions, HOOK_MARK, original)
    sf.compile_weighted_conditions = compile_weighted_conditions


def unhook_neo_cond_batch():
    global nactive, nowner
    nactive, nowner = False, None

    patchers = [patcher for _, patcher in saved_cond_patchers]
    models = [model for model, _ in saved_cond_patchers] + [shared.sd_model]
    for model in models:
        for attr in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora"):
            patcher = getattr(getattr(model, attr, None), "unet", None)
            if patcher is not None:
                patchers.append(patcher)
    for patcher in patchers:
        modifiers = patcher.model_options.get("conditioning_modifiers", [])
        if normalise_cond_strengths in modifiers:
            modifiers.remove(normalise_cond_strengths)
    saved_cond_patchers.clear()

    sf = batching_module()
    for name in ("calc_cond_uncond_batch", "compile_weighted_conditions"):
        # one that somebody has wrapped by now stays, and passes everything through
        original = getattr(getattr(sf, name, None), HOOK_MARK, None)
        if original is not None:
            setattr(sf, name, original)


def cloneparams(orig,target):
    target.x = orig.x.clone()
    target.image_cond  = orig.image_cond.clone()
    target.sigma  = orig.sigma.clone()

###################################################
###### Latent Method denoise call back
# Using the AND syntax with shared.batch_cond_uncond = False
# the U-NET is calculated (the number of prompts divided by AND) + 1 times.
# This means that the calculation is performed for the area + 1 times.
# This mechanism is used to apply LoRA by region by changing the LoRA application rate for each U-NET calculation.
# The problem here is that in the web-ui system, if more than two batch sizes are set, 
# a problem will occur if the number of areas and the batch size are not the same.
# If the batch is 1 for 3 areas, the calculation is performed 4 times: Area1, Area2, Area3, and Negative. 
# However, if the batch is 2, 
# [Batch1-Area1, Batch1-Area2]
# [Batch1-Area3, Batch2-Area1]
# [Batch2-Area2, Batch2-Area3]
# [Batch1-Negative, Batch2-Negative]
# and the areas of simultaneous computation will be different. 
# Therefore, it is necessary to change the order in advance.
# [Batch1-Area1, Batch1-Area2] -> [Batch1-Area1, Batch2-Area1] 
# [Batch1-Area3, Batch2-Area1] -> [Batch1-Area2, Batch2-Area2] 
# [Batch2-Area2, Batch2-Area3] -> [Batch1-Area3, Batch2-Area3] 

def hires_size(self, height, width):
    """The web-uis round the size of the hires pass in ways of their own, Forge Neo to
    a multiple of 64 for one. Take it from the latent that is actually computed."""
    if not self.in_hr:
        self.latent_scale = self.h / height
    elif self.hr:
        scale = getattr(self, "latent_scale", None) or 8
        self.hr_h, self.hr_w = int(height * scale), int(width * scale)

def denoiser_callback_s(self, params: CFGDenoiserParams):
    self.step = params.sampling_step
    self.total_step = params.total_sampling_steps

    self.pn = self.pn_s

    # ADetailer generates while everything is still in place. Its pictures have prompts
    # of their own, and NegPiP and V-Gate know nothing about those
    current = getattr(getattr(params, "denoiser", None), "p", None)
    self.words.paused = self.vgate.paused = self.start.paused = (
        current is not None and self.owner is not None and current is not self.owner)

    text_cond, text_uncond = getattr(params, "text_cond", None), getattr(params, "text_uncond", None)
    self.cshape, self.ucshape = token_length(text_cond), token_length(text_uncond)
    self.rowmap.record(text_cond, text_uncond, len(split_rows(text_cond)) // max(1, self.batch_size))
    self.words.step = params.sampling_step
    if self.vgate.active and not self.vgate.paused:
        self.vgate.on_step(params, self.in_hr)
    hires_size(self, params.x.shape[-2], params.x.shape[-1])

    if self.only_r and not self.diff:
        return

    if self.hr_returner():
        return

    if "Pro" in self.mode:  # in Prompt mode, make masks from sum of attension maps
        if self.x == None : cloneparams(params,self) # return to step 0 if mask is ready

        lim = 1 if self.is_sdxl else 3

        if len(att.pmaskshw) > lim:
            self.filters = []
            for b in range(self.batch_size):
                allmask = []
                basemask = None
                for t, th, bratio in zip(self.pe, self.th, self.bratios):
                    key = f"{t}-{b}"
                    _, _, mask = att.makepmask(att.pmasks[key], params.x.shape[2], params.x.shape[3], th, self.step,self.total_step, self.is_sdxl,bratio = bratio)
                    mask = mask.repeat(params.x.shape[1],1,1)
                    basemask = 1 - mask if basemask is None else basemask - mask
                    if self.ex:
                        for l in range(len(allmask)):
                            mt = allmask[l] - mask
                            allmask[l] = torch.where(mt > 0, 1,0)
                    allmask.append(mask)
                if not self.ex:
                    sum = torch.stack(allmask, dim=0).sum(dim=0)
                    sum = torch.where(sum == 0, 1 , sum)
                    allmask = [mask  / sum for mask in allmask]
                basemask = torch.where(basemask > 0, 1, 0)
                allmask.insert(0,basemask)
                self.filters.extend(allmask)
            att.maskready = True

            for t, th, bratio in zip(self.pe, self.th, self.bratios):
                allmask = []
                for hw in att.pmaskshw:
                    masks = None
                    for b in range(self.batch_size):
                        key = f"{t}-{b}"
                        _, mask, _ = att.makepmask(att.pmasks[key], hw[0], hw[1], th, self.step,self.total_step, self.is_sdxl,bratio = bratio)
                        mask = mask.unsqueeze(0).unsqueeze(-1)
                        masks = mask if b ==0 else torch.cat((masks,mask),dim=0)
                    allmask.append(mask)     
                att.pmasksf[key] = allmask
                att.maskready = True

            if not self.rebacked: 
                cloneparams(self,params)
                params.sampling_step = 0
                self.rebacked = True

    if "La" in self.calc:
        self.condi = 0
        global in_hr, regioner
        regioner.step = params.sampling_step
        in_hr = self.in_hr
        regioner.u_count = 0
        if "u_list" not in self.log.keys() and hasattr(regioner,"u_llist"):
            self.log["u_list"] = regioner.u_llist.copy()
        if "u_list_hr" not in self.log.keys() and hasattr(regioner,"u_llist") and in_hr:
            self.log["u_list_hr"] = regioner.u_llist.copy()
        xt = params.x.clone()
        ict = params.image_cond.clone()
        st =  params.sigma.clone()
        batch = self.batch_size
        areas = xt.shape[0] // batch -1
        if forge: return
        # the prompts of a region are next to each other from here on
        if areas > 0: self.rowmap.by_region = True
        # SBM Stale version workaround.
        if hasattr(params,"text_cond"):
            if "DictWithShape" in params.text_cond.__class__.__name__:
                ct = {}
                for key in params.text_cond.keys():
                    ct[key] = params.text_cond[key].clone()
            else:
                ct =  params.text_cond.clone()

        for a in range(areas):
            for b in range(batch):
                params.x[b+a*batch] = xt[a + b * areas]
                params.image_cond[b+a*batch] = ict[a + b * areas]
                params.sigma[b+a*batch] = st[a + b * areas]
                # SBM Stale version workaround.
                if hasattr(params,"text_cond"):
                    if "DictWithShape" in params.text_cond.__class__.__name__:
                        for key in params.text_cond.keys():
                            params.text_cond[key][b+a*batch] = ct[key][a + b * areas]
                    else:
                        params.text_cond[b+a*batch] = ct[a + b * areas]

def denoised_callback_s(p1, p2 = None, p3 = None):
    # if forge p1: model.apply(), p2: params, p3: script
    # if A1111 p1: script, p2: DenoisedParams, p3: None
    if p3 is not None:
        self = p3      
        input_x = p2["input"]
        timestep = p2["timestep"]
        cond_or_uncond = p2["cond_or_uncond"]
        c = p2["c"]
        conds = c["c_crossattn"]
        y = c["y"] if "y" in c else None

        if not lactive and not self.diff:
            return p1(input_x, timestep, **c)
        
        length = len(cond_or_uncond)
        batch = input_x.shape[0] // length

        cond_or_uncond = cond_or_uncond * batch

        region_list, orig_list = forge_make_chenge_list(batch, length)

        outs = []
        for i in range(length):
            if region_lora_active:
                regioner.set_region(length - i - 1)
            c["c_crossattn"] = conds[i*batch:i*batch+batch]
            if y is not None:
                c["y"] = y[i*batch:i*batch+batch]
            outs.append(p1(input_x[i*batch:i*batch+batch], torch.cat([timestep[i:i+1]]*batch), **c))

        output = torch.cat(outs)

        x = output[region_list]
        xt = x.clone()
        areas = length - 1
    else:
        self = p1
        params = p2

        batch = self.batch_size
        x = params.x
        xt = params.x.clone()
        areas = xt.shape[0] // batch - 1

    #print(f"Denoised call back: calc {self.calc}, mode {self.mode}, rps {self.rps}, diff {self.diff}, filters {len(self.filters)} ")

    if "La" in self.calc:
        # x.shape = [batch_size, C, H // 8, W // 8]

        if not "Pro" in self.mode:
            indrebuild = self.filters == [] or self.filters[0].size() != x[0].size()

            if indrebuild:
                if "Ran" in self.mode:
                    # one after another for every image, as they are looked up below
                    images = range(batch) if varied(self) else (0,)
                    self.filters = [f.reshape(1, *x.shape[2:]).expand(x[0].shape) for image in images
                                    for f in fitted(areas_of(self, image), x.shape[2], x.shape[3])]
                else:
                    if "Mask" in self.mode:
                        masks = (self.regmasks,self.regbase)
                    else:
                        masks = self.aratios  #makefilters(c,h,w,masks,mode,usebase,bratios,indmask = None)
                    self.filters = makefilters(x.shape[1], x.shape[2], x.shape[3],masks, self.mode, self.usebase, self.bratios, "Mas" in self.mode)
                self.filters = self.filters if len(self.filters) == areas * batch else [f for f in self.filters]*batch
        else:
            if not att.maskready:
                self.filters = [1,*[0 for a in range(areas - 1)]] * batch

        if self.debug: 
            print("filterlength : ",len(self.filters))
            print("x : ",x.shape)
            print("areas : ",areas)

        for b in range(batch):
            for a in range(areas) :
                fil = self.filters[a + b*areas] if not self.hr_returner() else 1
                if self.debug : print(f"x = {x.size()}i = {a + b*areas}, j = {b + a*batch}, cond = {a + b*areas},filsum = {fil if type(fil) is int else torch.sum(fil)}, uncon = {x.size()[0]+(b-batch)}")
                x[a + b * areas, :, :, :] =  xt[b + a*batch, :, :, :] * fil + x[x.size()[0]+(b-batch), :, :, :] * (1 - fil)

    if self.total_step == self.step + 2:
        if self.rps is not None and self.diff:
            if self.rps.latent is None:
                self.rps.latent = x.clone()
                return  x[orig_list] if p3 is not None else None
            elif self.rps.latent.shape[2:] != x.shape[2:] and self.rps.latent_hr is None:
                self.rps.latent_hr = x.clone()
                return  x[orig_list] if p3 is not None else None
            else:
                for b in range(batch):
                    for a in range(areas) :
                        fil = self.filters[a+1]
                        orig = self.rps.latent if self.rps.latent.shape[2:] == x.shape[2:] else self.rps.latent_hr
                        if self.debug : print(f"x = {x.size()}i = {a + b*areas}, j = {b + a*batch}, cond = {a + b*areas},filsum = {fil if type(fil) is int else torch.sum(fil)}, uncon = {x.size()[0]+(b-batch)}")
                        #print("1",type(self.rps.latent),type(fil))
                        x[:,:,:,:] =  orig[:,:,:,:] * (1 - fil) + x[:,:,:,:] * fil

    #if params.total_sampling_steps - 7 == params.sampling_step + 2:
    if att.maskready:
        if self.rps is not None and self.diff:
            if self.rps.latent is not None:
                if self.rps.latent.shape[2:] != x.shape[2:]:
                    if self.rps.latent_hr is None: return  x[orig_list] if p3 is not None else None
                for b in range(batch):
                    for a in range(areas) :
                        fil = self.filters[a+1]
                        orig = self.rps.latent if self.rps.latent.shape[2:] == x.shape[2:] else self.rps.latent_hr
                        if self.debug : print(f"x = {x.size()}i = {a + b*areas}, j = {b + a*batch}, cond = {a + b*areas},filsum = {fil if type(fil) is int else torch.sum(fil)}, uncon = {x.size()[0]+(b-batch)}")
                        #print("2",type(self.rps.latent),type(fil))
                        x[:,:,:,:] =  orig[:,:,:,:] * (1 - fil) + x[:,:,:,:] * fil

    if self.step == 0 and self.in_hr:
        if self.rps is not None and self.diff:
            if self.rps.latent is not None:
                if self.rps.latent.shape[2:] != x.shape[2:] and self.rps.latent_hr is None: return x[orig_list] if p3 is not None else None
                for b in range(batch):
                    for a in range(areas) :
                        fil = self.filters[a+1]
                        orig = self.rps.latent if self.rps.latent.shape[2:] == x.shape[2:] else self.rps.latent_hr
                        if self.debug : print(f"x = {x.size()}i = {a + b*areas}, j = {b + a*batch}, cond = {a + b*areas},filsum = {fil if type(fil) is int else torch.sum(fil)}, uncon = {x.size()[0]+(b-batch)}")
                        #print("3",type(self.rps.latent),type(fil))
                        x[:,:,:,:] =  orig[:,:,:,:] * (1 - fil) + x[:,:,:,:] * fil

    if p3 is not None: #forge
        out = x[orig_list]
        return out

def forge_make_chenge_list(batch, length):
    orig = [x for x in range(batch*length)]

    chunks_1 = [orig[i:i + batch] for i in range(0, len(orig), batch)]
    chunks_2 = [[(i) + (length - 1) * x for x in range(batch)] for i in range(length)]
    
    out1, out2, = [], []

    for c1 in chunks_1[::-1]:
        out1.extend(c1)
    
    out2.extend(chunks_1[-1])
    
    for c2 in chunks_2[:-1][::-1]:
        out2.extend(c2)

    return out1, out2


######################################################
##### Latent Method

def fitted(areas, h, w):
    return areas if tuple(areas[0].shape[-2:]) == (h, w) else hrchange(areas, h, w)

def hrchange(filters,h, w):
    out = []
    for filter in filters:
        out.append(makerrandman(filter,h,w,True))
    return out

# Remove tags from called lora names.
flokey = lambda x: (x.split("added_by_regional_prompter")[0]
                    .split("added_by_lora_block_weight")[0].split("_in_LBW")[0].split("_in_RP")[0])

def lora_namer(self, p, lnter, lnur):
    if forge and not self.region_lora:
        return
    ldict_u = {}
    ldict_te = {}
    lorder = [] # Loras call order for matching with u/te lists.
    import lora as loraclass
    name_to_hash = {}
    for lora in loraclass.loaded_loras:
        ldict_u[lora.network_on_disk.filename if forge else lora.name] =lora.multiplier if self.isbefore15 else lora.unet_multiplier
        ldict_te[lora.network_on_disk.filename if forge else lora.name] =lora.multiplier  if self.isbefore15 else lora.te_multiplier
        name_to_hash[lora.network_on_disk.alias] = lora.network_on_disk.filename
        name_to_hash[lora.network_on_disk.name] = lora.network_on_disk.filename
    
    subprompts = re.split(r"\bAND\b", self.current_prompts[0])
    ldictlist_u =[ldict_u.copy() for i in range(len(subprompts)+1)]
    ldictlist_te =[ldict_te.copy() for i in range(len(subprompts)+1)]

    for i, prompt in enumerate(subprompts):
        _, extranets = extra_networks.parse_prompts([prompt])
        calledloras = extranets["lora"]

        names = ""
        tdict = {}
        tdict_te = {}

        for called in calledloras:
            if forge and called.items[0] not in name_to_hash:
                # The native loader has already reported missing/invalid files.
                continue
            names = names + name_to_hash[called.items[0]] if forge else names + called.items[0]
            key = name_to_hash[called.items[0]] if forge else called.items[0]
            if forge:
                positional = called.positional
                te = (0 if "@" in str(positional[1]) else float(positional[1])) if len(positional) > 1 else 1.0
                te = float(called.named.get("te", te))
                unet = float(positional[2]) if len(positional) > 2 else te
                tdict[key] = float(called.named.get("unet", unet))
                tdict_te[key] = te
            else:
                tdict[key] = syntaxdealer(called.items,"unet=",1)
                tdict_te[key] = tdict[key]

        for key in ldictlist_u[i].keys():
            shin_key = flokey(key) 
            if shin_key in names:
                ldictlist_u[i+1][key] = float(tdict[shin_key])
                ldictlist_te[i+1][key] = float(tdict_te[shin_key])
                if key not in lorder:
                    lorder.append(key)
            else:
                ldictlist_u[i+1][key] = 0
                ldictlist_te[i+1][key] = 0
                
    if self.debug: print("Regioner lorder: ",lorder)
    global regioner
    if forge:
        # the strengths of the last region of the batch before are still in the patches
        regioner.restore(saved_lora_model)
    regioner.__init__(self.lstop,self.lstop_hr)
    u_llist = [d.copy() for d in ldictlist_u[1:]]
    u_llist.append(ldictlist_u[0].copy())
    regioner.te_llist = ldictlist_te
    regioner.u_llist = u_llist
    regioner.ndeleter(lnter, lnur, lorder)
    if self.debug:
        print("LoRA regioner : TE list",regioner.te_llist)
        print("LoRA regioner : U list",regioner.u_llist)

def syntaxdealer(items,type,index): #type "unet=", "x=", "lwbe=" 
    for item in items:
        if type in item:
            if "@" in item:return 1 #for loractl
            return item.replace(type,"")
    return items[index] if "@" not in items[index] else 1

def makefilters(c,h,w,masks,mode,usebase,bratios,indmask):
    if indmask:
        (regmasks, regbase) = masks
        
    filters = []
    x =  torch.zeros(c, h, w).to(devices.device)
    if usebase:
        x0 = torch.zeros(c, h, w).to(devices.device)
    i=0
    if indmask:
        ftrans = Resize((h, w), interpolation = InterpolationMode("nearest"))
        for rmask, bratio in zip(regmasks,bratios[0]):
            # Resize mask to current dims.
            # Since it's a mask, we prefer a binary value, nearest is the only option.
            rmask2 = ftrans(rmask.reshape([1, *rmask.shape])) # Requires dimensions N,C,{d}.
            rmask2 = rmask2.reshape([1, h, w])
            fx = x.clone()
            if usebase:
                fx[:,:,:] = fx + rmask2 * (1 - bratio)
                x0[:,:,:] = x0 + rmask2 * bratio
            else:
                fx[:,:,:] = fx + rmask2 * 1
            filters.append(fx)
            
        if usebase: # Add base to x0.
            rmask = regbase
            rmask2 = ftrans(rmask.reshape([1, *rmask.shape])) # Requires dimensions N,C,{d}.
            rmask2 = rmask2.reshape([1, h, w])
            x0 = x0 + rmask2
    else:
        for drow in masks:
            for dcell in drow.cols:
                fx = x.clone()
                if "Horizontal" in mode:
                    if usebase:
                        fx[:,int(h*drow.st):int(h*drow.ed),int(w*dcell.st):int(w*dcell.ed)] = 1 - dcell.base
                        x0[:,int(h*drow.st):int(h*drow.ed),int(w*dcell.st):int(w*dcell.ed)] = dcell.base
                    else:
                        fx[:,int(h*drow.st):int(h*drow.ed),int(w*dcell.st):int(w*dcell.ed)] = 1    
                elif "Vertical" in mode: 
                    if usebase:
                        fx[:,int(h*dcell.st):int(h*dcell.ed),int(w*drow.st):int(w*drow.ed)] = 1 - dcell.base
                        x0[:,int(h*dcell.st):int(h*dcell.ed),int(w*drow.st):int(w*drow.ed)] = dcell.base
                    else:
                        fx[:,int(h*dcell.st):int(h*dcell.ed),int(w*drow.st):int(w*drow.ed)] = 1  
                filters.append(fx)
                i +=1
    if usebase : filters.insert(0,x0)
    if labug : print(i,len(filters))

    return filters

######################################################
##### Latent Method LoRA changer

TE_START_NAME = "transformer_text_model_encoder_layers_0_self_attn_q_proj"
UNET_START_NAME = "diffusion_model_time_embed_0"

TE_START_NAME_XL = "0_transformer_text_model_encoder_layers_0_self_attn_q_proj"

class LoRARegioner:

    def __init__(self,stop=0,stop_hr=0):
        self.te_count = 0
        self.u_count = 0
        self.te_llist = [{}]
        self.u_llist = [{}]
        self.mlist = {}
        self.ctl = False
        self.step = 0
        self.stop = stop
        self.stop_hr = stop_hr
        self.stopped = False
        self.stopped_hr = False
        self.orig_weight = {}
        self.orig_te_weight = {}
        self.paused = False # while something other than the prompt is being encoded

        try:
            import lora_ctl_network as ctl
            self.ctlweight = copy.deepcopy(ctl.lora_weights)
            for set in self.ctlweight.values():
                for weight in set.values():
                    if type(weight) == list:
                        self.ctl = True        
        except:
            pass

    def expand_del(self, val, lorder):
        """Broadcast single / comma separated val to lora list. 
        
        """
        lval = val.split(",")
        if len(lval) > len(lorder):
            lval = lval[:len(lorder)]
        lval = [floatdef(v, 0) for v in lval]
        if len(lval) < len(lorder): # Propagate difference.
            lval.extend([lval[-1]] * (len(lorder) - len(lval)))
        return lval

    def ndeleter(self, lnter, lnur, lorder = None):
        """Multiply global weights by 0:1 factor.
        
        Can be any value, negative too, but doesn't help much.
        """
        if lorder is None:
            lkeys = self.te_llist[0].keys()
        else:
            lkeys = lorder
        lnter = self.expand_del(lnter, lkeys)
        for (key, val) in zip(lkeys, lnter):
            self.te_llist[0][key] *= val
        if lorder is None:
            lkeys = self.u_llist[-1].keys()
        else:
            lkeys = lorder
        lnur = self.expand_del(lnur, lkeys)
        for (key, val) in zip(lkeys, lnur):
            self.u_llist[-1][key] *= val

    def search_key(self,lora,i,xlist):
        lorakey = lora.loaded_loras[i].name
        if lorakey not in xlist.keys():
            shin_key = flokey(lorakey)
            picked = False
            for mlkey in xlist.keys():
                if mlkey.startswith(shin_key):
                    lorakey = mlkey
                    picked = True
            if not picked:
                print(f"key is not found in:{xlist.keys()}")
        return lorakey

    def te_start(self):
        if self.paused: return
        self.mlist = self.te_llist[self.te_count % len(self.te_llist)]
        if self.mlist == {}: return
        self.te_count += 1
        import lora
        for i in range(len(lora.loaded_loras)):
            lorakey = self.search_key(lora,i,self.mlist)
            lora.loaded_loras[i].multiplier = self.mlist[lorakey]
            lora.loaded_loras[i].te_multiplier = self.mlist[lorakey]

    def u_start(self):
        if labug : print("u_count",self.u_count ,"u_count '%' divide",  self.u_count % len(self.u_llist))
        self.mlist = self.u_llist[self.u_count % len(self.u_llist)]
        if self.mlist == {}: return
        self.u_count  += 1

        stopstep = self.stop_hr if in_hr else self.stop

        import lora
        for i in range(len(lora.loaded_loras)):
            lorakey = self.search_key(lora,i,self.mlist)
            lora.loaded_loras[i].multiplier = 0 if self.step + 2 > stopstep and stopstep else self.mlist[lorakey]
            lora.loaded_loras[i].unet_multiplier = 0 if self.step + 2 > stopstep and stopstep else self.mlist[lorakey]
            if labug :print(lorakey,lora.loaded_loras[i].multiplier,lora.loaded_loras[i].multiplier ) 
            if self.ctl:
                import lora_ctl_network as ctl
                key = "hrunet" if in_hr else "unet"
                if self.mlist[lorakey] == 0 or (self.step + 2 > stopstep and stopstep):
                    ctl.lora_weights[lorakey][key] = [[0],[0]]
                    if labug :print(ctl.lora_weights[lorakey])
                else:
                    if key in self.ctlweight[lorakey].keys():
                        ctl.lora_weights[lorakey][key] = self.ctlweight[lorakey][key]
                    else:
                        ctl.lora_weights[lorakey][key] = self.ctlweight[lorakey]["unet"]
                    if labug :print(ctl.lora_weights[lorakey])

    def reset(self):
        self.te_count = 0
        self.u_count = 0
        self.stopped = False
        self.stopped_hr = False
        self.orig_weight = {}
        self.orig_te_weight = {}

    def restore(self, model=None):
        """Put the strengths te_start_f and set_region wrote into Forge's LoRA
        patches back. Left as the last region had them, the next generation
        took those for the originals, so two LoRAs in Latent mode came out
        weaker and different every time the same settings were run (#400)."""
        model = model if model is not None else shared.sd_model
        unet = getattr(getattr(model, "forge_objects", None), "unet", None)
        if unet is not None and self.orig_weight:
            for name, module in unet.model.named_modules():
                patches = getattr(module, "forge_online_loras", None)
                if patches is None or name not in self.orig_weight:
                    continue
                for patch, weight in zip(patches.get("weight", None) or [], self.orig_weight[name]):
                    patch[0] = weight

        self.orig_weight = {}

        if self.orig_te_weight:
            patcher = model.forge_objects.clip.patcher
            for (lora_key, patch_key), weight in self.orig_te_weight.items():
                patch = patcher.lora_patches.get(lora_key, {}).get(patch_key)
                if patch:
                    patch[0][0] = weight
            refresh(patcher.lora_loader, lora_patches=patcher.lora_patches, offload_device=patcher.offload_device)
            self.orig_te_weight = {}

    def te_start_f(self):
        if self.paused: return
        self.mlist = self.te_llist[self.te_count % len(self.te_llist)]
        if self.mlist == {}: return
        self.te_count += 1
        
        if labug:
            print(f"Set LoRA for Region {self.te_count % len(self.te_llist)}, u_count",self.u_count ,"u_count '%' divide",  self.u_count % len(self.u_llist))
            print(self.mlist)

        lora_lorader = shared.sd_model.forge_objects.clip.patcher.lora_loader
        lora_patches = shared.sd_model.forge_objects.clip.patcher.lora_patches
        offload_device = shared.sd_model.forge_objects.clip.patcher.offload_device

        for lora_key, patch in lora_patches.items():
            for list_key in self.mlist:
                if list_key in lora_key[0]:
                    if labug: 
                        print(f"LoRA {lora_key} detected in {self.mlist}")
                    for patch_key in patch:
                        if (lora_key, patch_key) not in self.orig_te_weight:
                            self.orig_te_weight[(lora_key, patch_key)] = patch[patch_key][0][0]
                        patch[patch_key][0][0] = self.orig_te_weight[(lora_key, patch_key)] * self.mlist[list_key]

        refresh(lora_lorader, lora_patches=lora_patches, offload_device=offload_device)

    def set_region(self, region):
        if self.u_llist == [{}]: return
        self.mlist = self.u_llist[region]
        if labug:
            print(f"Set LoRA for Region {region}, u_count",self.u_count ,"u_count '%' divide",  self.u_count % len(self.u_llist))
            print(self.mlist)
        if self.mlist == {}: return
 
        strengths = list(self.mlist.values())

        def set_strengths(strengths):
            for name, module in shared.sd_model.forge_objects.unet.model.named_modules():
                patches = getattr(module, 'forge_online_loras', None)
                weight_patches, bias_patches = None, None
                if patches is not None:
                    weight_patches = patches.get('weight', None)
                    if weight_patches:
                        if len(weight_patches) != len(strengths) :
                            continue
                        for i in range(len(strengths)):
                            if name not in self.orig_weight:
                                self.orig_weight[name] = [x[0] for x in weight_patches]
                            weight_patches[i][0] = strengths[i] * self.orig_weight[name][i]

        stopstep = self.stop_hr if in_hr else self.stop
        if stopstep and self.step >= stopstep:
            if not (self.stopped_hr if in_hr else self.stopped):
                # one zero per LoRA; a bare 0 has no len() (#400)
                set_strengths([0] * len(strengths))
                if in_hr:
                    self.stopped_hr = True
                else:
                    self.stopped = True
            return

        set_strengths(strengths)

regioner = LoRARegioner()

############################################################
##### for new lora apply method in web-ui

def h_Linear_forward(self, input):
    changethelora(getattr(self, layer_name, None))
    if islora:
        import lora
        return lora.lora_forward(self, input, torch.nn.Linear_forward_before_lora)
    elif forge or reforge:
        return orig_Linear_forward(self, input)
    else:
        import networks
        if shared.opts.lora_functional:
            return networks.network_forward(self, input, networks.originals.Linear_forward)
        networks.network_apply_weights(self)
        return networks.originals.Linear_forward(self, input)

def h15_Linear_forward(self, input):
    changethelora(getattr(self, layer_name, None))
    if islora:
        import lora
        return lora.lora_forward(self, input, torch.nn.Linear_forward_before_lora)
    else:
        import networks
        if shared.opts.lora_functional:
            return networks.network_forward(self, input, networks.network_Linear_forward)
        networks.network_apply_weights(self)
        return torch.nn.Linear_forward_before_network(self, input)

def forge_linear_forward(self, x):
    """Only here to notice that the text encoder has started on the next region.
    Call the module's own forward rather than reimplementing the linear: on Forge
    Neo the text encoder can be fp8, mixed precision or gguf, and each of those
    multiplies differently."""
    regioner.te_start_f()
    return self._regional_prompter_forward(x)

def changethelora(name):
    if lactive:
        global regioner
        if name == TE_START_NAME or name == TE_START_NAME_XL:
            regioner.te_start()
        elif name == UNET_START_NAME:
            regioner.u_start()

LORAANDSOON = {
    "LoraHadaModule" : "w1a",
    "LycoHadaModule" : "w1a",
    "NetworkModuleHada": "w1a",
    "FullModule" : "weight",
    "NetworkModuleFull": "weight",
    "IA3Module" : "w",
    "NetworkModuleIa3" : "w",
    "LoraKronModule" : "w1",
    "LycoKronModule" : "w1",
    "NetworkModuleLokr": "w1",
}

def changethedevice(module):
    ltype = type(module).__name__
    if ltype == "LoraUpDownModule" or ltype == "LycoUpDownModule" :
        if hasattr(module,"up_model") :
            module.up_model.weight = torch.nn.Parameter(module.up_model.weight.to(devices.device, dtype = torch.float))
            module.down_model.weight = torch.nn.Parameter(module.down_model.weight.to(devices.device, dtype=torch.float))
        else:
            module.up.weight = torch.nn.Parameter(module.up.weight.to(devices.device, dtype = torch.float))
            if hasattr(module.down, "weight"):
                module.down.weight = torch.nn.Parameter(module.down.weight.to(devices.device, dtype=torch.float))
        
    elif ltype == "LoraHadaModule" or ltype == "LycoHadaModule" or ltype == "NetworkModuleHada":
        module.w1a = torch.nn.Parameter(module.w1a.to(devices.device, dtype=torch.float))
        module.w1b = torch.nn.Parameter(module.w1b.to(devices.device, dtype=torch.float))
        module.w2a = torch.nn.Parameter(module.w2a.to(devices.device, dtype=torch.float))
        module.w2b = torch.nn.Parameter(module.w2b.to(devices.device, dtype=torch.float))
        
        if module.t1 is not None:
            module.t1 = torch.nn.Parameter(module.t1.to(devices.device, dtype=torch.float))

        if module.t2 is not None:
            module.t2 = torch.nn.Parameter(module.t2.to(devices.device, dtype=torch.float))
        
    elif ltype == "FullModule" or ltype == "NetworkModuleFull":
        module.weight = torch.nn.Parameter(module.weight.to(devices.device, dtype=torch.float))
    
    if hasattr(module, 'bias') and module.bias != None:
        module.bias = torch.nn.Parameter(module.bias.to(devices.device, dtype=torch.float))

def unloadlorafowards(self):
    global orig_Linear_forward, lactive, labug, saved_online_lora, saved_lora_functional
    global saved_load_networks, installed_load_networks, region_lora_active, saved_lora_model
    lactive = labug = False

    unhook_neo_cond_batch()
        
    if saved_lora_functional is not None:
        shared.opts.lora_functional = saved_lora_functional
        saved_lora_functional = None

    for module, had_instance in saved_te_forwards:
        if had_instance:
            module.forward = module._regional_prompter_forward
        else:
            module.__dict__.pop("forward", None)
        del module._regional_prompter_forward
    saved_te_forwards.clear()

    for model, unet, original, wrapper in saved_unet_wrappers:
        # The native loader clones patchers, carrying the wrapper with them.
        patchers = [unet]
        for owner in (model, shared.sd_model):
            for attr in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora"):
                patcher = getattr(getattr(owner, attr, None), "unet", None)
                if patcher is not None:
                    patchers.append(patcher)
        for patcher in patchers:
            if patcher.model_options.get("model_function_wrapper") is wrapper:
                if original is None:
                    patcher.model_options.pop("model_function_wrapper", None)
                else:
                    patcher.set_model_unet_function_wrapper(original)
    saved_unet_wrappers.clear()

    if saved_load_networks is not None:
        import networks
        if networks.load_networks is installed_load_networks:
            networks.load_networks = saved_load_networks
        saved_load_networks = installed_load_networks = None

    if orig_Linear_forward is not None:
        torch.nn.Linear.forward = orig_Linear_forward
        orig_Linear_forward = None

    was_active = region_lora_active
    region_lora_active = False
    if not was_active:
        return

    import lora
    if forge:
        try:
            regioner.restore(saved_lora_model)
        except Exception as e:
            print("Regional Prompter: could not put the LoRA strengths back:", e)
        if saved_online_lora is not None:
            from backend.args import dynamic_args
            dynamic_args["online_lora"] = saved_online_lora
            saved_online_lora = None
    else:
        emb_db = sd_hijack.model_hijack.embedding_db
        for net in lora.loaded_loras:
            if hasattr(net,"bundle_embeddings"):
                for emb_name, embedding in net.bundle_embeddings.items():
                    if embedding.loaded:
                        emb_db.register_embedding_by_name(None, shared.sd_model, emb_name)

    lora.loaded_loras.clear()
    saved_lora_model = None

def refresh(self, lora_patches, offload_device=torch.device('cpu')):
    from backend.patcher import lora
    from backend import utils, memory_management, operations
    hashes = str(list(lora_patches.keys()))

    # Merge Patches

    all_patches = {}

    for (_, _, _, online_mode), patches in lora_patches.items():
        for key, current_patches in patches.items():
            all_patches[(key, online_mode)] = all_patches.get((key, online_mode), []) + current_patches

    # Initialize

    memory_management.signal_empty_cache = True

    parameter_devices = lora.get_parameter_devices(self.model)

    # Restore

    for m in set(self.online_backup):
        del m.forge_online_loras

    self.online_backup = []

    for k, w in self.backup.items():
        if not isinstance(w, torch.nn.Parameter):
            # In very few cases
            w = torch.nn.Parameter(w, requires_grad=False)

        utils.set_attr_raw(self.model, k, w)

    self.backup = {}

    lora.set_parameter_devices(self.model, parameter_devices=parameter_devices)

    # Patch

    for (key, online_mode), current_patches in all_patches.items():
        try:
            parent_layer, child_key, weight = utils.get_attr_with_parent(self.model, key)
            assert isinstance(weight, torch.nn.Parameter)
        except:
            raise ValueError(f"Wrong LoRA Key: {key}")

        if online_mode:
            if not hasattr(parent_layer, 'forge_online_loras'):
                parent_layer.forge_online_loras = {}

            parent_layer.forge_online_loras[child_key] = current_patches
            self.online_backup.append(parent_layer)
            continue

        if key not in self.backup:
            self.backup[key] = weight.to(device=offload_device)

        bnb_layer = None

        if hasattr(weight, 'bnb_quantized') and operations.bnb_avaliable:
            bnb_layer = parent_layer
            from backend.operations_bnb import functional_dequantize_4bit
            weight = functional_dequantize_4bit(weight)

        gguf_cls = getattr(weight, 'gguf_cls', None)
        gguf_parameter = None

        if gguf_cls is not None:
            gguf_parameter = weight
            from backend.operations_gguf import dequantize_tensor
            weight = dequantize_tensor(weight)

        try:
            weight = lora.merge_lora_to_weight(current_patches, weight, key, computation_dtype=torch.float32)
        except:
            print('Patching LoRA weights out of memory. Retrying by offloading models.')
            lora.set_parameter_devices(self.model, parameter_devices={k: offload_device for k in parameter_devices.keys()})
            memory_management.soft_empty_cache()
            weight = lora.merge_lora_to_weight(current_patches, weight, key, computation_dtype=torch.float32)

        if bnb_layer is not None:
            bnb_layer.reload_weight(weight)
            continue

        if gguf_cls is not None:
            gguf_cls.quantize_pytorch(weight, gguf_parameter)
            continue

        utils.set_attr_raw(self.model, key, torch.nn.Parameter(weight, requires_grad=False))

    # End

    lora.set_parameter_devices(self.model, parameter_devices=parameter_devices)
    self.loaded_hash = hashes
    return