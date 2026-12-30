import math
import sys
from pprint import pprint
import torch
import torchvision
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode, Resize  # Mask.
from inspect import isfunction
from torch import nn, einsum
from einops import rearrange, repeat

from scripts.rows import groups
from scripts.blocks import areas_of, varied
from modules import launch_utils
forge = launch_utils.git_tag()[0:2] == "f2" or launch_utils.git_tag().split(" ")[0] == "neo"
reforge = launch_utils.git_tag()[0:2] == "f1" or launch_utils.git_tag().split(" ")[0] == "classic"

TOKENSCON = 77
TOKENS = 75

def db(self,text):
    if self.debug and self.count == 0:
        print(text)

# helper functions from LDM
def exists(val):
    return val is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

def main_forward(module,x,context,mask,userpp = False,tokens=[],width = 64,height = 64,step = 0, is_sdxl = False, negpip = None, inhr = None):
    
    # Forward.

    if negpip:
        conds, contokens = negpip
        conds = conds.to(context)
        if conds.shape[0] != context.shape[0]:
            conds = conds[:1].expand(context.shape[0], *conds.shape[1:])
        context = torch.cat((context,conds),1)
        context = context.to(x.dtype)

    h = module.heads

    q = module.to_q(x)

    _, _, dim_head = q.shape
    dim_head //= h
    scale = dim_head ** -0.5

    context = default(context, x)
    k = module.to_k(context)
    v = module.to_v(context)

    q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

    sim = einsum('b i d, b j d -> b i j', q, k) * scale

    if negpip:
        conds, contokens = negpip
        if isinstance(contokens, list):
            for contoken in contokens:
                start = (v.shape[1]//77 - len(contokens)) * 77
                v[:,start+1:start+contoken,:] = -v[:,start+1:start+contoken,:]
        elif isinstance(contokens, int):
            v[:,-contokens:,:] = -v[:,-contokens:,:]

    if exists(mask):
        mask = rearrange(mask, 'b ... -> b (...)')
        max_neg_value = -torch.finfo(sim.dtype).max
        mask = repeat(mask, 'b j -> (b h) () j', h=h)
        sim.masked_fill_(~mask, max_neg_value)

    attn = sim.softmax(dim=-1)

    ## for prompt mode make basemask from attention maps

    global pmaskshw,pmasks

    if inhr and not hiresfinished: hiresscaler(height,width,attn,h)

    if userpp and step > 0:
        for b in range(attn.shape[0] // h):
            if pmaskshw == []:
                pmaskshw = [(height,width)]
            elif (height,width) not in pmaskshw:
                pmaskshw.append((height,width))

            for t in tokens:
                power = 4 if is_sdxl else 1.2
                add = attn[h*b:h*(b+1),:,t[0]:t[0]+len(t)]**power
                add = torch.sum(add,dim = 2)
                t = f"{t}-{b}"         
                if t not in pmasks:
                    pmasks[t] = add
                else:
                    if pmasks[t].shape[1] != add.shape[1]:
                        add = add.view(h,height,width)
                        add = F.resize(add,pmaskshw[0])
                        if add.numel() != pmasks[t].numel():
                            add = add.view(pmasks[t].shape[0], 2, add.shape[1], add.shape[2]).sum(dim=1) / 2
                        add = add.reshape_as(pmasks[t])
                    pmasks[t] = pmasks[t] + add

    out = einsum('b i j, b j d -> b i d', attn, v)
    out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
    out = module.to_out(out)

    return out

###################################################
###### Attention mode on the Forge Neo DiT models
# The U-Nets carry the prompt in a cross attention of its own, attn2, which is
# what Attention mode replaces: run it once per region with that region's share
# of the prompt and keep each result where its mask is.
#
# That does not carry over to a DiT, where a global self attention spreads each
# region's conditioning over the whole canvas. Krea2 and Z-Image put the prompt
# into the same attention as the image, so the regions can be kept apart inside
# that one softmax: an image token sees every image token, which is what holds
# the picture together, but only the text of its own region. That is the method
# described for Flux at https://note.com/gcem156/n/n5489ac014a55. Anima has a
# cross attention of its own and needs its self attention leaned on as well, see
# the note further down.
#
# The regions arrive as separate conditionings rather than as chunks of one
# prompt, so there is nothing to slice: the replaced calc_cond_uncond_batch in
# latent.py joins them into one context and says which token belongs to where.

DIT_ATTENTION_MODELS = ("Krea2", "ZImage", "Anima", "MOSSImage")

PAD = -1  # a token no region owns, which everything may see
DIT_MAX_PAD = 256  # the most padding either model rounds a sequence up by

# Region number per text token of the joined context, set by latent.py for the
# pass about to run. None means "leave the model alone".
neo_owner = None
# Where the NegPiP words are among those tokens, [(start, end), ...]
neo_words = []


def set_neo_context(owner, words=()):
    global neo_owner, neo_words
    neo_owner = owner
    neo_words = list(words)


def dit_grid(self, tokens):
    """The height and width of the token grid holding an image of this size, and
    how many tokens of padding follow it. Both models pad the sequence up to a
    round number, so the count alone does not give the shape."""
    # the hires size is a scale away from the base one, so it arrives as a float
    height = int(self.hr_h if self.in_hr and self.hr else self.h)
    width = int(self.hr_w if self.in_hr and self.hr else self.w)

    best = None
    for scale in (8, 16, 32, 64):
        dsh, dsw = -(-height // scale), -(-width // scale)
        n = dsh * dsw
        if n <= tokens and (best is None or n > best[0] * best[1]):
            best = (dsh, dsw)
    if best is None:
        return None

    pad = tokens - best[0] * best[1]
    # More than a round-up of padding means this is not the image half of a joint
    # sequence at all: Z-Image reuses the same block to refine the noise on its
    # own, and that pass has to be left alone.
    if pad >= DIT_MAX_PAD:
        return None
    return best[0], best[1], pad


def dit_masks(self, tokens, image=0):
    """The region masks laid onto that grid, one (1, tokens, 1) tensor per region
    in the order the prompt lists them."""
    cache = getattr(self, "dit_maskcache", None)
    key = (tokens, image)
    if cache is not None and cache[0] == key:
        return cache[1]

    grid = dit_grid(self, tokens)
    if grid is None:
        return None
    dsh, dsw = grid[0], grid[1]

    import scripts.latent as lat

    if "Ran" in self.mode:
        sors = areas_of(self, image)
        filters = sors if sors[0].shape[-2:] == (dsh, dsw) else lat.hrchange(sors, dsh, dsw)
    else:
        masks = (self.regmasks, self.regbase) if "Mask" in self.mode else self.aratios
        filters = lat.makefilters(1, dsh, dsw, masks, self.mode, self.usebase, self.bratios, "Mas" in self.mode)

    filters = [f.reshape(1, -1, 1) for f in filters]
    self.dit_maskcache = (key, filters)
    return filters


def dit_owners(self, tokens, image=0):
    """Which region each image token falls in, padding included."""
    masks = dit_masks(self, tokens, image)
    if masks is None:
        return None
    grid = dit_grid(self, tokens)
    owner = torch.stack([m.reshape(-1) for m in masks]).argmax(0)
    if grid[2]:
        owner = torch.cat([owner, torch.full((grid[2],), PAD, dtype=owner.dtype, device=owner.device)])
    return owner


def text_owners(self, length):
    """The same for the text half. Anything past the joined context is padding
    the model added itself."""
    if neo_owner is None:
        return None
    owner = neo_owner
    if length < owner.shape[0]:
        return None
    if length > owner.shape[0]:
        owner = torch.cat([owner, torch.full((length - owner.shape[0],), PAD, dtype=owner.dtype)])
    return owner


def owner_key():
    """Which regions the joined context has, by how many tokens each brought. Two
    contexts of the same length can still be divided differently."""
    return None if neo_owner is None else tuple(torch.bincount(neo_owner).tolist())


def mask_of(owner, is_img):
    same = owner[:, None] == owner[None, :]
    free = (owner == PAD)
    keep = same | free[:, None] | free[None, :]
    if is_img is not None:
        keep = keep | (is_img[:, None] & is_img[None, :])
    return keep.unsqueeze(0).unsqueeze(0)


def dit_text_mask(self, txtlen, device):
    """For the passes the models make over the prompt alone, before the image
    joins it: keep each region to itself so they are not blended back together."""
    cache = getattr(self, "dit_textcache", None)
    key = (txtlen, owner_key())
    if cache is not None and cache[0] == key:
        return cache[1]

    owner = text_owners(self, txtlen)
    if owner is None or int(owner.max()) < 1:
        return None

    mask = mask_of(owner.to(device), None)
    self.dit_textcache = (key, mask)
    return mask


def layout_images(self):
    """The images of the running call where Random divides each in its own way. A mask
    is made for every one of them then, and a single one for all of them otherwise."""
    return getattr(self, "layout_rows", None) or (0,)


def dit_joint_mask(self, tokens, txtlen, device, text_first=True):
    """Text first, then image, as Krea2 and Z-Image lay the joint sequence out.
    MOSS-Image puts the image first and the text after it."""
    cache = getattr(self, "dit_jointcache", None)
    key = (tokens, txtlen, text_first, owner_key(), layout_images(self))
    if cache is not None and cache[0] == key:
        return cache[1]

    text = text_owners(self, txtlen)
    masks = []
    for number in layout_images(self):
        image = dit_owners(self, tokens - txtlen, number)
        if text is None or image is None or len(set(int(x) for x in image.unique()) - {PAD}) < 2:
            return None

        is_img = torch.zeros(tokens, dtype=torch.bool, device=device)
        if text_first:
            owner = torch.cat([text.to(device), image.to(device)])
            is_img[txtlen:] = True
        else:
            owner = torch.cat([image.to(device), text.to(device)])
            is_img[:tokens - txtlen] = True
        masks.append(mask_of(owner, is_img))

    mask = torch.cat(masks) if len(masks) > 1 else masks[0]
    self.dit_jointcache = (key, mask)
    return mask


# Anima has a cross attention of its own rather than one joint attention, so
# there is no single softmax to separate the regions inside. Blocking that cross
# attention does place them, but only where the prompt names a subject; a region
# asking for an ambient quality, a flat colour say, gets ignored. Closing its
# self attention as well fixes that and goes too far the other way - each region
# then composes for its own half of the canvas and the picture becomes a collage.
#
# So follow what the ComfyUI node at
# https://github.com/Sen-sou/Comfyui-Anima-Regional-Conditioning does: block the
# cross attention, but only lean on the self attention with a finite penalty
# rather than closing it, and only while the layout is being decided. The rest of
# the run sees the whole prompt with nothing masked, and knits the regions
# together.
#
# What the penalty costs is the count of people. A region that hears less of its
# neighbours does not know somebody is standing there already, and draws another
# one on the border: two regions of one girl each come out as three. At 0 the count
# is right and moods run into each other. There is no value good for both, so it is
# a setting, and this is its default.
ANIMA_SELF_PENALTY = -0.6  # added to the logits of attention across regions
# How long they are held apart is a setting as well: longer keeps the features of the
# regions from mixing, and binds the picture more to their borders.
ANIMA_END = 0.35  # of the schedule, after which nothing is masked at all


def anima_masking(self):
    """Whether the layout is still being decided."""
    total = getattr(self, "total_step", 0) or 0
    return total <= 0 or self.step < total * getattr(self, "anima_end", ANIMA_END)


def anima_biases(self, tokens, dtype, device):
    """The cross and self attention biases for this token grid. A region's own
    prompt is all its tokens can see; a base region covers the whole canvas, so
    its prompt stays visible everywhere, which is what a base region is for."""
    owner = neo_owner
    if owner is None:
        return None
    layout = anima_masking(self)
    if not layout and not neo_words:
        return None

    penalty = getattr(self, "anima_penalty", ANIMA_SELF_PENALTY)
    key = (tokens, dtype, tuple(torch.bincount(owner).tolist()), layout, tuple(neo_words), penalty,
           layout_images(self))
    cache = getattr(self, "dit_animacache", None)
    if cache is not None and cache[0] == key:
        return cache[1]

    made = []
    for image in layout_images(self):
        masks = dit_masks(self, tokens, image)
        if masks is None or len(masks) != int(owner.max()) + 1:
            return None
        made.append(anima_bias(masks, owner.to(device), tokens, dtype, device, layout, penalty))
    biases = made[0] if len(made) == 1 else tuple(None if one[0] is None else torch.cat(one) for one in zip(*made))
    self.dit_animacache = (key, biases)
    return biases


def anima_bias(masks, owner, tokens, dtype, device, layout, penalty):
    """The same for the regions of a single image."""
    covers = [m.reshape(-1).to(device) > 0 for m in masks]

    cross = torch.zeros((tokens, owner.shape[0]), dtype=torch.bool, device=device)
    for i, rows in enumerate(covers):
        cross |= rows[:, None] & (owner == i)[None, :]
    # a row of nothing but -inf comes back as NaN, so anything no region covers
    # is left with the first prompt
    stray = ~cross.any(dim=-1)
    if stray.any():
        cross[stray] = (owner == 0)[None, :]

    if not layout:
        # The prompts are open to everyone from here on, but a word taken away from
        # one region must not go missing in the others
        kept = torch.zeros(owner.shape[0], dtype=torch.bool, device=device)
        for start, end in neo_words:
            kept[start:end] = True
        return torch.where(cross | ~kept[None, :], 0.0, float("-inf")).to(dtype)[None, None], None

    lean = None  # without a penalty the self attention is the model's own
    if penalty:
        within = torch.zeros((tokens, tokens), dtype=torch.bool, device=device)
        for rows in covers:
            within |= rows[:, None] & rows[None, :]
        within.fill_diagonal_(True)
        lean = torch.where(within, 0.0, penalty).to(dtype)[None, None]

    return torch.where(cross, 0.0, float("-inf")).to(dtype)[None, None], lean


def hook_anima_attention(self, module):
    """Anima reaches its attention through self.torch_attention_op, so an
    instance attribute is enough to divert it - and it has to be diverted in any
    case, since the fused kernels take a mask and ignore it."""
    original = type(module).torch_attention_op
    is_self = module.is_SelfAttn

    def torch_attention_op(q, k, v, transformer_options=None):
        biases = anima_biases(self, q.shape[1], q.dtype, q.device)
        bias = None if biases is None else biases[1] if is_self else biases[0]
        if bias is None:
            return original(q, k, v, transformer_options=transformer_options)

        from backend.attention import attention_pytorch
        heads = q.shape[-2]
        flat = lambda t: rearrange(t, "b ... h d -> b h ... d").view(t.shape[0], heads, -1, t.shape[-1])
        return attention_pytorch(flat(q), flat(k), flat(v), heads, mask=bias, skip_reshape=True)

    torch_attention_op.regional_prompter_hooked = True
    return torch_attention_op


def hook_dit_forwards(self, root_module, remove=False):
    """Both models already take an attention mask, they are just never given one.
    What they also do, and what has to be undone, is run the prompt through a
    little transformer of their own first, which would blend the regions back
    together before the image ever sees them."""
    self.hooked = not remove

    hook_masked_attention(remove)
    hook_moss_attention(self, remove)
    self.dit_pad = 1

    for name, module in root_module.named_modules():
        kind = module.__class__.__name__

        if kind == "SelfCrossAttention":
            # Anima, masked at the attention itself rather than through a block
            if remove:
                if getattr(module.torch_attention_op, "regional_prompter_hooked", False):
                    module.__dict__.pop("torch_attention_op", None)
            elif "torch_attention_op" not in module.__dict__:
                module.torch_attention_op = hook_anima_attention(self, module)
            continue
        if kind == "NextDiT":
            # its caption and image halves are each padded up to a multiple
            self.dit_pad = getattr(module, "pad_tokens_multiple", None) or 1
            continue
        if kind == "SingleStreamBlock":
            hooked = hook_krea_block(self, module)
        elif kind == "TextFusionTransformer":
            hooked = hook_krea_textfusion(module)
        elif kind == "JointTransformerBlock":
            hooked = hook_zimage_block(self, module)
        else:
            continue

        if remove:
            original = getattr(module.forward, "regional_prompter_original", None)
            if original is not None:
                if module.forward.regional_prompter_had_instance:
                    module.forward = original
                else:
                    module.__dict__.pop("forward", None)
        elif not getattr(module.forward, "regional_prompter_hooked", False):
            hooked.regional_prompter_had_instance = "forward" in module.__dict__
            module.forward = hooked


def rp_hook(original, forward):
    forward.regional_prompter_hooked = True
    forward.regional_prompter_original = original
    return forward


def hook_krea_block(self, module):
    original = module.forward

    def forward(x, vec, freqs, mask=None, transformer_options={}):
        if mask is None and neo_owner is not None:
            mask = dit_joint_mask(self, x.shape[1], neo_owner.shape[0], x.device)
        return original(x, vec, freqs, mask, transformer_options=transformer_options)

    return rp_hook(original, forward)


def hook_krea_textfusion(module):
    """Krea2's prompt arrives as (batch, token, layer, feature) and this collapses
    the layers with an attention that also runs along the tokens. Feeding it one
    region at a time is simpler than masking it."""
    original = module.forward

    def forward(x, mask=None, transformer_options={}):
        spans = neo_spans(x.shape[1])
        if spans is None:
            return original(x, mask=mask, transformer_options=transformer_options)
        return torch.cat([original(x[:, a:b].clone(), mask=None, transformer_options=transformer_options)
                          for a, b in spans], dim=1)

    return rp_hook(original, forward)


def hook_zimage_block(self, module):
    """Z-Image uses the same block for three jobs, told apart by how long the
    sequence is: refining the caption, refining the noise, and the joint pass."""
    original = module.forward

    def forward(x, x_mask, freqs_cis, adaln_input=None, transformer_options={}):
        if x_mask is None and neo_owner is not None:
            txtlen = round_up(neo_owner.shape[0], getattr(self, "dit_pad", 1))
            if x.shape[1] == txtlen:
                x_mask = dit_text_mask(self, txtlen, x.device)
            elif x.shape[1] > txtlen:
                x_mask = dit_joint_mask(self, x.shape[1], txtlen, x.device)
        return original(x, x_mask, freqs_cis, adaln_input, transformer_options=transformer_options)

    return rp_hook(original, forward)


def round_up(n, multiple):
    return n + (-n) % multiple if multiple else n


def neo_spans(tokens):
    """The (start, end) of each region inside the joined context."""
    if neo_owner is None or tokens != neo_owner.shape[0]:
        return None
    edges = (neo_owner[1:] != neo_owner[:-1]).nonzero().flatten() + 1
    edges = [0] + [int(e) for e in edges] + [tokens]
    return list(zip(edges[:-1], edges[1:]))


saved_attention_functions = []


def hook_masked_attention(remove=False):
    """SageAttention and the other fused kernels take an attn_mask argument and
    then ignore it, so a masked call has to go through PyTorch's own attention.
    Only the calls that carry a mask are diverted."""
    try:
        import backend.attention as batt
    except ImportError:
        # A1111 and reForge have no backend package. The unload calls this on
        # every generation, so failing here broke Regional Prompter there
        return

    targets = [sys.modules[name] for name in ("backend.nn.krea", "backend.nn.lumina")
               if name in sys.modules and hasattr(sys.modules[name], "attention_function")]

    if remove:
        for module, original, installed in saved_attention_functions:
            if module.attention_function is installed:
                module.attention_function = original
        saved_attention_functions.clear()
        return

    if saved_attention_functions or not targets:
        return

    def masked(original):
        def attention_function(q, k, v, heads, mask=None, **kwargs):
            if mask is None:
                return original(q, k, v, heads, mask=mask, **kwargs)
            kwargs.pop("transformer_options", None)
            kwargs.pop("attn_precision", None)
            return batt.attention_pytorch(q, k, v, heads, mask=mask, **kwargs)
        return attention_function

    for module in targets:
        original = module.attention_function
        installed = masked(original)
        saved_attention_functions.append((module, original, installed))
        module.attention_function = installed


orig_moss_attention = None


def hook_moss_attention(self, remove=False):
    """MOSS-Image takes no attention mask anywhere, its blocks call the module's
    attention_function directly. So replace that, and lay the mask on there: its
    two text_embedder blocks see the text alone, the rest the image followed by
    the text. Only the masked calls leave the original attention, like above."""
    global orig_moss_attention
    module = sys.modules.get("backend.nn.moss_image")
    if module is None or not hasattr(module, "attention_function"):
        return

    if remove:
        if orig_moss_attention is not None:
            module.attention_function = orig_moss_attention
            orig_moss_attention = None
        return

    if orig_moss_attention is not None:
        return

    import backend.attention as batt
    original = orig_moss_attention = module.attention_function

    def attention_function(q, k, v, heads, mask=None, **kwargs):
        if mask is None and neo_owner is not None:
            txtlen = neo_owner.shape[0]
            if q.shape[1] == txtlen:
                mask = dit_text_mask(self, txtlen, q.device)
            elif q.shape[1] > txtlen:
                mask = dit_joint_mask(self, q.shape[1], txtlen, q.device, text_first=False)
        if mask is None:
            return original(q, k, v, heads, **kwargs)
        kwargs.pop("transformer_options", None)
        kwargs.pop("attn_precision", None)
        return batt.attention_pytorch(q, k, v, heads, mask=mask, **kwargs)

    module.attention_function = attention_function



def hook_forwards(self, p, remove=False):
    self.need_hook = not remove
    import scripts.latent as lat
    roots = getattr(self, "_rp_attention_roots", [])

    if remove:
        # which path put them there cannot be told from the calc mode any more,
        # the user may have just changed it, so take both back
        for previous in roots:
            hook_dit_forwards(self, previous, True)
            hook_forwards_x(self, previous, True)
        self._rp_attention_roots = []
        lat.unhook_neo_cond_batch()
        return

    root = p.sd_model.forge_objects.unet.model if forge else p.sd_model.model.diffusion_model
    if not any(previous is root for previous in roots):
        roots.append(root)
    self._rp_attention_roots = roots

    if getattr(self, "dit_attn", False):
        hook_dit_forwards(self, root, False)
        lat.hook_neo_cond_batch(self)
        return

    hook_forwards_x(self, root, False)

def hook_forwards_x(self, root_module: torch.nn.Module, remove=False):
    self.hooked = True if not remove else False
    for name, module in root_module.named_modules():
        if "attn2" in name and module.__class__.__name__ == "CrossAttention":
            if remove:
                original = getattr(module.forward, "regional_prompter_original", None)
                if original is not None:
                    if module.forward.regional_prompter_had_instance:
                        module.forward = original
                    else:
                        module.__dict__.pop("forward", None)
            elif not getattr(module.forward, "regional_prompter_hooked", False):
                hooked = rp_hook(module.forward, hook_forward(self, module))
                hooked.regional_prompter_had_instance = "forward" in module.__dict__
                module.forward = hooked

################################################################################
##### Attention mode 

def hook_forward(self, module):
    def forward(x, context=None, mask=None, additional_tokens=None, n_times_crossframe_attn_in_self=0, value = None, transformer_options=None):
        pndealer(self,context)
        rows = self.rowmap.rows(context, transformer_options) or guess_rows(self, x.shape[0])
        now = {"image": 0, "region": 0, "images": [row[1] for row in rows]} # whose rows are being computed
        
        if self.hr_returner():
            return whole_forward(self, module, x, context, mask, rows)
        
        if self.debug and self.count == 0:
            print("\ninput : ", x.size())
            print("tokens : ", context.size())
            print("module : ", getattr(module, self.layer_name,None))
            print("Pos/Neg:", self.pn)
        if "conds" in self.log:
            if self.log["conds"] != context.size():
                self.log["conds2"] = context.size()
        else:
            self.log["conds"] = context.size()

        if self.xsize == 0: self.xsize = x.shape[1]
        if "input" in getattr(module, self.layer_name,""):
            if x.shape[1] > self.xsize:
                self.in_hr = True

        height = self.hr_h if self.in_hr and self.hr else self.h 
        width = self.hr_w if self.in_hr and self.hr else self.w

        xs = x.size()[1]
        scale = round(math.sqrt(height * width / xs))

        dsh = round(height / scale)
        dsw = round(width / scale)
        ha, wa = xs % dsh, xs % dsw
        if ha == 0:
            dsw = int(xs / dsh)
        elif wa == 0:
            dsh = int(xs / dsw)

        contexts = context.clone()

        # SBM Matrix mode.
        def matsepcalc(x,contexts,mask,pn):
            db(self,f"in MatSepCalc")
            h_states = []
            xs = x.size()[1]
            (dsh,dsw) = split_dims(xs, height, width, self)
            
            if "Horizontal" in self.mode: # Map columns / rows first to outer / inner.
                dsout = dsw
                dsin = dsh
            elif "Vertical" in self.mode:
                dsout = dsh
                dsin = dsw

            tll = self.pt if pn else self.nt
            
            i = 0
            outb = None
            if self.usebase:
                context = contexts[:,tll[i][0] * TOKENSCON:tll[i][1] * TOKENSCON,:]
                # SBM Controlnet sends extra conds at the end of context, apply it to all regions.
                cnet_ext = contexts.shape[1] - (contexts.shape[1] // TOKENSCON) * TOKENSCON
                if cnet_ext > 0:
                    context = torch.cat([context,contexts[:,-cnet_ext:,:]],dim = 1)
                    
                negpip = negpipdealer(self,i,pn,now["image"])

                i = i + 1

                out = main_forward(module, x, context, mask, userpp =True,step = self.step, is_sdxl = self.is_sdxl, negpip = negpip)

                if len(self.nt) == 1 and not pn:
                    db(self,"return out for NP")
                    return out
                # if self.usebase:
                outb = out.clone()
                outb = outb.reshape(outb.size()[0], dsh, dsw, outb.size()[2]) if "Ran" not in self.mode else outb

            sumout = 0
            db(self,f"tokens : {tll},pn : {pn}")
            db(self,[r for r in self.aratios])

            for drow in self.aratios:
                v_states = []
                sumin = 0
                for dcell in drow.cols:
                    # Grabs a set of tokens depending on number of unrelated breaks.
                    context = contexts[:,tll[i][0] * TOKENSCON:tll[i][1] * TOKENSCON,:]
                    # SBM Controlnet sends extra conds at the end of context, apply it to all regions.
                    cnet_ext = contexts.shape[1] - (contexts.shape[1] // TOKENSCON) * TOKENSCON
                    if cnet_ext > 0:
                        context = torch.cat([context,contexts[:,-cnet_ext:,:]],dim = 1)
                        
                    negpip = negpipdealer(self,i,pn,now["image"])

                    db(self,f"tokens : {tll[i][0]*TOKENSCON}-{tll[i][1]*TOKENSCON}")
                    i = i + 1 + dcell.breaks
                    # if i >= contexts.size()[1]: 
                    #     indlast = True

                    out = main_forward(module, x, context, mask, userpp = pn, step = self.step, is_sdxl = self.is_sdxl,negpip = negpip)
                    db(self,f" dcell.breaks : {dcell.breaks}, dcell.ed : {dcell.ed}, dcell.st : {dcell.st}")
                    if len(self.nt) == 1 and not pn:
                        db(self,"return out for NP")
                        return out
                    # Actual matrix split by region.
                    if "Ran" in self.mode:
                        v_states.append(out)
                        continue
                    
                    out = out.reshape(out.size()[0], dsh, dsw, out.size()[2]) # convert to main shape.
                    # if indlast:
                    addout = 0
                    addin = 0
                    sumin = sumin + int(dsin*dcell.ed) - int(dsin*dcell.st)
                    if dcell.ed >= 0.999:
                        addin = sumin - dsin
                        sumout = sumout + int(dsout*drow.ed) - int(dsout*drow.st)
                        if drow.ed >= 0.999:
                            addout = sumout - dsout
                    if "Horizontal" in self.mode:
                        out = out[:,int(dsh*drow.st) + addout:int(dsh*drow.ed),
                                    int(dsw*dcell.st) + addin:int(dsw*dcell.ed),:]
                        if self.debug and self.count == 0: print(f"{int(dsh*drow.st) + addout}:{int(dsh*drow.ed)},{int(dsw*dcell.st) + addin}:{int(dsw*dcell.ed)}")
                        if self.usebase : 
                            # outb_t = outb[:,:,int(dsw*drow.st):int(dsw*drow.ed),:].clone()
                            outb_t = outb[:,int(dsh*drow.st) + addout:int(dsh*drow.ed),
                                            int(dsw*dcell.st) + addin:int(dsw*dcell.ed),:].clone()
                            out = out * (1 - dcell.base) + outb_t * dcell.base
                    elif "Vertical" in self.mode: # Cols are the outer list, rows are cells.
                        out = out[:,int(dsh*dcell.st) + addin:int(dsh*dcell.ed),
                                  int(dsw*drow.st) + addout:int(dsw*drow.ed),:]
                        db(self,f"{int(dsh*dcell.st) + addin}:{int(dsh*dcell.ed)}-{int(dsw*drow.st) + addout}:{int(dsw*drow.ed)}")
                        if self.usebase : 
                            # outb_t = outb[:,:,int(dsw*drow.st):int(dsw*drow.ed),:].clone()
                            outb_t = outb[:,int(dsh*dcell.st) + addin:int(dsh*dcell.ed),
                                          int(dsw*drow.st) + addout:int(dsw*drow.ed),:].clone()
                            out = out * (1 - dcell.base) + outb_t * dcell.base
                    db(self,f"sumin:{sumin},sumout:{sumout},dsh:{dsh},dsw:{dsw}")
            
                    v_states.append(out)
                    if self.debug and self.count == 0: 
                        for h in v_states:
                            print(h.size())
                            
                if "Horizontal" in self.mode:
                    ox = torch.cat(v_states,dim = 2) # First concat the cells to rows.
                elif "Vertical" in self.mode:
                    ox = torch.cat(v_states,dim = 1) # Cols first mode, concat to cols.
                elif "Ran" in self.mode:
                    # the shares of base and region are fractions, so they must not be
                    # rounded to whole numbers here
                    ox = torch.zeros_like(v_states[0])
                    for state, share in zip(([outb] if self.usebase else []) + v_states, random_shares(self, now["images"], dsh, dsw)):
                        ox = ox + state * share.to(x)
                    return ox

                h_states.append(ox)
            if "Horizontal" in self.mode:
                ox = torch.cat(h_states,dim = 1) # Second, concat rows to layer.
            elif "Vertical" in self.mode:
                ox = torch.cat(h_states,dim = 2) # Or cols.
            ox = ox.reshape(x.size()[0],x.size()[1],x.size()[2]) # Restore to 3d source.  
            return ox

        def masksepcalc(x,contexts,mask,pn):
            db(self,f"in MaskSepCalc")
            xs = x.size()[1]
            (dsh,dsw) = split_dims(xs, height, width, self)

            tll = self.pt if pn else self.nt
            
            # Base forward.
            i = 0
            outb = None
            if self.usebase:
                context = contexts[:,tll[i][0] * TOKENSCON:tll[i][1] * TOKENSCON,:]
                # SBM Controlnet sends extra conds at the end of context, apply it to all regions.
                cnet_ext = contexts.shape[1] - (contexts.shape[1] // TOKENSCON) * TOKENSCON
                if cnet_ext > 0:
                    context = torch.cat([context,contexts[:,-cnet_ext:,:]],dim = 1)

                negpip = negpipdealer(self,i,pn,now["image"])

                i = i + 1
                out = main_forward(module, x, context, mask, is_sdxl = self.is_sdxl, negpip = negpip)

                if len(self.nt) == 1 and not pn:
                    db(self,"return out for NP")
                    return out
                # if self.usebase:
                outb = out.clone()
                outb = outb.reshape(outb.size()[0], dsh, dsw, outb.size()[2]) 

            db(self,f"tokens : {tll},pn : {pn}")
            
            ox = torch.zeros_like(x)
            ox = ox.reshape(ox.shape[0], dsh, dsw, ox.shape[2])
            ftrans = Resize((dsh, dsw), interpolation = InterpolationMode("nearest"))
            for rmask in self.regmasks:
                # Need to delay mask tensoring so it's on the correct gpu.
                # Dunno if caching masks would be an improvement.
                if self.usebase:
                    bweight = self.bratios[0][i - 1]
                # Resize mask to current dims.
                # Since it's a mask, we prefer a binary value, nearest is the only option.
                rmask2 = ftrans(rmask.reshape([1, *rmask.shape])) # Requires dimensions N,C,{d}.
                rmask2 = rmask2.reshape(1, dsh, dsw, 1)
                
                # Grabs a set of tokens depending on number of unrelated breaks.
                context = contexts[:,tll[i][0] * TOKENSCON:tll[i][1] * TOKENSCON,:]
                # SBM Controlnet sends extra conds at the end of context, apply it to all regions.
                cnet_ext = contexts.shape[1] - (contexts.shape[1] // TOKENSCON) * TOKENSCON
                if cnet_ext > 0:
                    context = torch.cat([context,contexts[:,-cnet_ext:,:]],dim = 1)
                    
                db(self,f"tokens : {tll[i][0]*TOKENSCON}-{tll[i][1]*TOKENSCON}")
                negpip = negpipdealer(self,i,pn,now["image"])
                i = i + 1
                # if i >= contexts.size()[1]: 
                #     indlast = True
                out = main_forward(module, x, context, mask, is_sdxl = self.is_sdxl, negpip = negpip)
                if len(self.nt) == 1 and not pn:
                    db(self,"return out for NP")
                    return out
                    
                out = out.reshape(out.size()[0], dsh, dsw, out.size()[2]) # convert to main shape.
                if self.usebase:
                    out = out * (1 - bweight) + outb * bweight
                ox = ox + out * rmask2

            if self.usebase:
                rmask = self.regbase
                rmask2 = ftrans(rmask.reshape([1, *rmask.shape])) # Requires dimensions N,C,{d}.
                rmask2 = rmask2.reshape(1, dsh, dsw, 1)
                ox = ox + outb * rmask2
            ox = ox.reshape(x.size()[0],x.size()[1],x.size()[2]) # Restore to 3d source.  
            return ox

        def promptsepcalc(x, contexts, mask, pn):
            h_states = []

            tll = self.pt if pn else self.nt
            db(self,f"in PromptSepCalc")
            db(self,f"tokens : {tll},pn : {pn}")

            for i, tl in enumerate(tll):
                # in Latent mode every region is a conditioning of its own
                context = contexts if "La" in self.calc else contexts[:, tl[0] * TOKENSCON : tl[1] * TOKENSCON, :]
                # SBM Controlnet sends extra conds at the end of context, apply it to all regions.
                cnet_ext = contexts.shape[1] - (contexts.shape[1] // TOKENSCON) * TOKENSCON
                if cnet_ext > 0 and "La" not in self.calc:
                    context = torch.cat([context,contexts[:,-cnet_ext:,:]],dim = 1)
                
                db(self,f"tokens3 : {tl[0]*TOKENSCON}-{tl[1]*TOKENSCON}")
                db(self,f"extra-tokens : {cnet_ext}")

                # the target words are counted in the first prompt, so only its map will do
                userpp = pn and i == 0 and now["region"] == 0

                negpip = negpipdealer(self,now["region"] if "La" in self.calc else i,pn,now["image"])

                out = main_forward(module, x, context, mask, userpp = userpp, width = dsw, height = dsh,
                                                 tokens = self.pe, step = self.step, is_sdxl = self.is_sdxl, negpip = negpip, inhr = self.in_hr)

                if (len(self.nt) == 1 and not pn) or ("Pro" in self.mode and "La" in self.calc):
                    db(self,"return out for NP or Latent")
                    return out

                db(self,[scale, dsh, dsw, dsh * dsw, x.size()[1]])

                if i == 0:
                    outb = out.clone()
                    continue
                else:
                    h_states.append(out)

            if self.debug and self.count == 0:
                for h in h_states :
                    print(f"divided : {h.size()}")
                print(pmaskshw)

            if pmaskshw == []:
                return outb

            ox = outb.clone() if self.ex else outb * 0

            db(self,[pmaskshw,maskready,(dsh,dsw) in pmaskshw and maskready,len(pmasksf),len(h_states)])

            if (dsh,dsw) in pmaskshw and maskready:
                depth = pmaskshw.index((dsh,dsw))
                maskb = None
                for masks , state in zip(pmasksf.values(),h_states):
                    mask = masks[depth]
                    masked = torch.multiply(state, mask)
                    if self.ex:
                        ox = torch.where(masked !=0 , masked, ox)
                    else:
                        ox = ox + masked
                    maskb = maskb + mask if maskb is not None else mask
                maskb = 1 - maskb
                if not self.ex : ox = ox + torch.multiply(outb, maskb)
                return ox
            else:
                return outb

        calc = masksepcalc if "Mas" in self.mode else promptsepcalc if "Pro" in self.mode else matsepcalc
        latent = "La" in self.calc
        extension = getattr(self,"negpip",None)
        negpip = self.words.live or getattr(extension,"conds",None) or getattr(extension,"unconds",None)

        if self.pt == self.nt and not negpip and "Pro" not in self.mode:
            db(self,"same token size and divisions")
            ox = calc(x, contexts, mask, True)
        else:
            # Each prompt has chunk spans of its own, so the positive and the negative
            # rows are computed apart, and so are images whose NegPiP words differ.
            # Prompt mode numbers its attention maps by row and keeps a batch together.
            parts = {}
            for (positive, image, region), own in groups(rows, self.words.live and not self.words.alike).items():
                key = (positive, 0 if "Pro" in self.mode else image, region if latent else 0)
                parts.setdefault(key, []).extend(own)
            ox = None
            for (positive, image, region), own in parts.items():
                now["image"], now["region"] = image, region
                own = sorted(own)
                now["images"] = [rows[i][1] for i in own]
                whole = len(own) == x.shape[0]
                part = calc(x if whole else x[own], contexts if whole else contexts[own],
                            mask if whole or mask is None else mask[own], positive)
                if whole:
                    ox = part
                    break
                if ox is None:
                    ox = torch.empty((x.shape[0],) + part.shape[1:], dtype=x.dtype, device=part.device)
                ox[own] = part.to(ox.dtype)

        self.count += 1

        limit = 70 if self.is_sdxl else 16

        if self.count == limit:
            self.pn = not self.pn
            self.count = 0
            self.condi += 1
        db(self,f"output : {ox.size()}")
        return ox

    return forward

def split_dims(xs, height, width, self = None):
    """Split an attention layer dimension to height + width.
    
    Originally, the estimate was dsh = sqrt(hw_ratio*xs),
    rounding to the nearest value. But this proved inaccurate.
    What seems to be the actual operation is as follows:
    - Divide h,w by 8, rounding DOWN. 
      (However, webui forces dims to be divisible by 8 unless set explicitly.)
    - For every new layer (of 4), divide both by 2 and round UP (then back up)
    - Multiply h*w to yield xs.
    There is no inverse function to this set of operations,
    so instead we mimic them sans the multiplication part with orig h+w.
    The only alternative is brute forcing integer guesses,
    which might be inaccurate too.
    No known checkpoints follow a different system of layering,
    but it's theoretically possible. Please report if encountered.
    """
    # OLD METHOD.
    # scale = round(math.sqrt(height*width/xs))
    # dsh = round_dim(height, scale)
    # dsw = round_dim(width, scale) 
    scale = math.ceil(math.log2(math.sqrt(height * width / xs)))
    dsh = repeat_div(height,scale)
    dsw = repeat_div(width,scale)
    if xs > dsh * dsw and hasattr(self,"nei_multi"):
        dsh, dsw = self.nei_multi[1], self.nei_multi[0] 
        max_iter = 20 
        iter_count = 0
        while dsh * dsw != xs and iter_count < max_iter:
            dsh, dsw = dsh // 2, dsw // 2
            iter_count += 1
            if iter_count == max_iter:
                raise RuntimeError(f"Error in Regional Pronpter, cannot resolve divisions{dsh}, {dsw}, {xs}")

    if self is not None:
        if self.debug and self.count == 0: print(scale,dsh,dsw,dsh*dsw,xs, height, width)

    return dsh,dsw

def repeat_div(x,y):
    """Imitates dimension halving common in convolution operations.
    
    This is a pretty big assumption of the model,
    but then if some model doesn't work like that it will be easy to spot.
    """
    while y > 0:
        x = math.ceil(x / 2)
        y = y - 1
    return x

#################################################################################
##### for Prompt mode
pmasks = {}              #maked from attention maps
pmaskshw =[]            #height,width set of u-net blocks
pmasksf = {}             #maked from pmasks for regions
maskready = False
hiresfinished = False

def reset_pmasks(self): # init parameters in every batch
    global pmasks, pmaskshw, pmasksf, maskready, hiresfinished, pmaskshw_o
    self.step = 0
    pmasks = {}
    pmaskshw =[]
    pmaskshw_o =[]
    pmasksf = {}
    maskready = False
    hiresfinished = False
    self.x = None
    self.rebacked = False

def savepmasks(self,processed):
    for mask ,th in zip(pmasks.values(),self.th):
        img, _ , _= makepmask(mask, self.h, self.w,th, self.step, self.total_step, self.is_sdxl)
        processed.images.append(img)
    return processed

def hiresscaler(new_h,new_w,attn, head):
    global pmaskshw,pmasks,pmasksf,pmaskshw_o, hiresfinished
    nset = (new_h,new_w)
    (old_h, old_w) = pmaskshw[0]
    if new_h > pmaskshw[0][0]:
        pmaskshw_o = pmaskshw.copy()
        del pmaskshw
        pmaskshw = [nset]
        hiresmask(pmasks,old_h, old_w, new_h, new_w,head,at = attn[:,:,0])
        hiresmask(pmasksf,old_h, old_w, new_h, new_w,head,i = 0)
    if nset not in pmaskshw:
        index = len(pmaskshw)
        pmaskshw.append(nset)
        old_h, old_w = pmaskshw_o[index]
        hiresmask(pmasksf,old_h, old_w, new_h, new_w,head,i = index)
        if index == 3: hiresfinished = True

def hiresmask(masks,oh,ow,nh,nw,head,at = None,i = None):
    for key in masks.keys():
        mask = masks[key] if i is None else masks[key][i]
        mask = mask.view(head if i is None else 1,oh,ow)
        mask = F.resize(mask,(nh,nw))
        mask = mask.reshape_as(at) if at is not None else mask.reshape(1,mask.shape[1] * mask.shape[2],1)
        if i is None:
            masks[key] = mask
        else:
            masks[key][i] = mask

def makepmask(mask, h, w, th, step, total_step, is_sdxl, bratio = 1): # make masks from attention cache return [for preview, for attention, for Latent]
    th = th - step * 0.005 
    bratio = 1 - bratio
    mask = torch.mean(mask,dim=0)
    mask = mask / mask.max().item() * (0.85 if is_sdxl else 1)
    mask = torch.where(mask > th, torch.ones_like(mask), torch.zeros_like(mask))
    mask = mask.float()
    mask = mask.view(1,pmaskshw[0][0],pmaskshw[0][1]) 
    img = torchvision.transforms.functional.to_pil_image(mask)
    img = img.resize((w,h))
    mask = F.resize(mask,(h,w),interpolation=F.InterpolationMode.NEAREST)
    lmask = mask
    mask = mask.reshape(h*w)
    mask = torch.where(mask > 0.1 ,1,0)
    return img,mask * bratio , lmask * bratio

def makerrandman(mask, h, w, latent = False): # make masks from attention cache return [for preview, for attention, for Latent]
    mask = mask.float()
    mask = mask.view(1,mask.shape[0],mask.shape[1]) 
    img = torchvision.transforms.functional.to_pil_image(mask)
    img = img.resize((w,h))
    mask = F.resize(mask,(h,w),interpolation=F.InterpolationMode.NEAREST)
    if latent: return mask
    mask = mask.reshape(h*w)
    mask = torch.round(mask).long()
    return mask

def random_shares(self, images, h, w):
    """The Random areas on a grid of tokens, a (rows or 1, tokens, 1) tensor for each
    region. images: the one every row belongs to. Resizing goes through an image of PIL,
    too slow to do it again for every layer."""
    known = self.__dict__.setdefault("ranshares", {})
    def shares(image):
        if (image, h, w) not in known:
            known[image, h, w] = [makerrandman(area, h, w, True).reshape(1, -1, 1) for area in areas_of(self, image)]
        return known[image, h, w]
    if not varied(self):
        return shares(0)
    return [torch.cat(regions) for regions in zip(*(shares(image) for image in images))]

def negpipdealer(self, i, pn, image = 0):
    """[tokens, how many] of the NegPiP words of region i, or None: those collected by
    Regional Prompter, else those of the NegPiP extension."""
    if self.words.live:
        words = self.words.get(pn, image, i)
        return [words.tokens.unsqueeze(0), len(words)] if words else None

    negpip = getattr(self, "negpip", None)
    if not negpip:
        return None
    conds = getattr(negpip, "conds" if pn else "unconds", None)
    tokens = getattr(negpip, "contokens" if pn else "untokens", None)
    if conds and len(conds) >= i + 1 and conds[i] is not None:
        return [conds[i],tokens[i]]
    return None

def whole_forward(self, module, x, context, mask, rows):
    """The attention without regions, for the pass they are switched off in. The words
    taken out of the prompt still have to be taken out of the picture."""
    if not self.words.live:
        return main_forward(module, x, context, mask)
    ox = None
    for (positive, image, _), own in groups(rows, not self.words.alike).items():
        words = self.words.merged(positive, image)
        part = main_forward(module, x[own], context[own], mask if mask is None else mask[own],
                            negpip = [words.tokens.unsqueeze(0), len(words)] if words else None)
        if ox is None:
            ox = torch.empty((x.shape[0],) + part.shape[1:], dtype=x.dtype, device=part.device)
        ox[own] = part.to(ox.dtype)
    return ox

def guess_rows(self, count):
    """Which rows are positive, going by their number alone. Only for a web-ui that
    does not tell what it is about to compute, where DDIM and PLMS put the negative
    prompt first."""
    if count <= self.batch_size:
        return [(self.pn, i, 0) for i in range(count)]
    half = count // 2
    return [((i < half) != self.isvanilla, i % half, 0) for i in range(count)]

def pndealer(self,context):
    if context is None:return
    if context.shape[0] == self.batch_size * 2:
        return
    shape = context.shape[1]
    if shape == self.cshape and shape != self.ucshape:
        self.pn = True
    if shape == self.ucshape and shape != self.cshape:
        self.pn = False   