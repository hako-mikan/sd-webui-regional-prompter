"""NegPiP for Regional Prompter: (word:-1.0) as an instruction to draw less of word.

The web-ui itself does nothing useful with a negative emphasis. NegPiP takes the word
out of the prompt, encodes it on its own, appends its tokens to the text the image
attends to, and turns their Value vectors around. The image still looks for the word,
and gets the opposite of it.

This is the method of https://github.com/hako-mikan/sd-webui-negpip, which works on
the prompt as a whole. Built in here it knows the regions, so a word is only taken
away from the region it was written in, in Attention as well as in Latent mode. With
no region in the prompt it applies to the whole picture.

The words are collected while Regional Prompter rewrites the prompts, so when both
extensions are installed the standalone one finds nothing left to do.
"""
import re
import torch
from modules import devices, prompt_parser

# a word may hold escaped parentheses, as the danbooru tags with a series name do
NEGATIVE_WORD = re.compile(r"(?<!\\)\(((?:[^(:)\\]|\\.)*):\s*(-(?:\d+\.?\d*|\.\d+))\s*\)")

# Forge Neo's text encoders that are an LLM, by the class of the model
KINDS = {"ZImage": "ZImage", "Lumina2": "ZImage", "Anima": "Anima", "Krea2": "Krea", "MOSSImage": "MOSS", "Flux": "Flux"}

# the tokens the chat template puts around the prompt: these are not part of a word
HEAD = {"ZImage": 3, "MOSS": 3}
TAIL = {"ZImage": 5, "MOSS": 7, "Krea": 5}
# The words go in front of the end of the template on these two, whose text sits in
# the same sequence as the image, and after everything on the others.
BEFORE_TAIL = ("ZImage", "MOSS")

# How much stronger a turned Value has to be for a weight of -1 to show
GAIN = {"ZImage": 10.0, "Anima": 5.0}
# With regions in the prompt. At the gain above a word of -1.5 changes colours and
# composition on Anima, where V-Gate, which uses the weight as it is written, only takes
# the word away. The three modes are to be interchangeable, so the others follow it.
REGION_GAIN = {**GAIN, "Anima": 1.0}


def has_negative_words(text):
    return bool(text) and NEGATIVE_WORD.search(text) is not None


def negative_words(text):
    """[(word, weight), ...] of one prompt, every word once.

    The common prompt is written into every region, and the LLM models get the negative
    prompt of all regions as a single one. A word of the common prompt would then count
    once more for each time it is repeated: twice in a region that has it as well, and
    as often as there are regions in such a negative prompt. The weight written last
    counts, which is that of the region."""
    found = {}
    for m in NEGATIVE_WORD.finditer(text):
        word = m.group(1).strip()
        if word:
            found[" ".join(word.lower().split())] = (word, float(m.group(2)))
    return list(found.values())


def without_negative_words(text):
    return NEGATIVE_WORD.sub("", text)


def model_kind(sd_model, forge):
    """"UNet", one of KINDS, or None for a model NegPiP does not know."""
    if not forge:
        return "UNet"
    name = type(sd_model).__name__
    if name in KINDS:
        return KINDS[name]
    unet = getattr(getattr(sd_model, "forge_objects", None), "unet", None)
    model = getattr(getattr(unet, "model", None), "diffusion_model", None)
    return "UNet" if hasattr(model, "input_blocks") else None


def text_axis(kind, cond):
    """Which axis of a conditioning the tokens run along. Krea2 has the layers of its
    text encoder behind them, Anima may have a singleton axis in front."""
    return cond.dim() - 2 if kind == "Anima" else 1


class Words:
    """The encoded words of one region, for one stretch of the prompt schedule."""
    def __init__(self, tokens, weights):
        self.tokens = tokens      # (tokens, features...)
        self.weights = weights    # what to multiply the Value of each token with

    def __len__(self):
        return self.tokens.shape[0]


class NegPiP:
    def __init__(self):
        self.paused = False     # during a generation that is not Regional Prompter's
        self.handles = []
        self.forwards = []
        self.reset()

    def reset(self):
        self.kind = None
        self.gain = GAIN
        self.sources = None     # {positive: [[text of a region, ...] for every image]}
        self.hr_sources = None
        self.encoded = {}       # {(hires, positive): [[[(last step, Words), ...] region] image]}
        self.alike = True
        self.step = 0
        self.hires = False
        self.spans = []         # (start, end, weights) in the text of the call about to run
        self.text_base = 0      # where the text starts in the model's own sequence
        self.flip = 0

    @property
    def found(self):
        return self.sources is not None

    @property
    def live(self):
        return self.found and not self.paused

    ###################################################
    ##### Taking the words out of the prompts

    def collect(self, kind, positives, negatives, separator=None, split_negative=True, terms=None):
        """Remember the words of every prompt and return the prompts without them.
        terms: how many consecutive prompts belong to one image, when composable
        diffusion is used on top of the regions. Their words count for all of them."""
        self.reset()
        if not any(has_negative_words(text) for text in positives + negatives):
            return positives, negatives

        self.kind = kind
        self.gain = REGION_GAIN if separator else GAIN
        self.sources = {True: self._images(positives, separator, terms),
                        False: self._images(negatives, separator if split_negative else None)}
        return [without_negative_words(t) for t in positives], [without_negative_words(t) for t in negatives]

    def collect_hires(self, positives, negatives):
        """The prompts of the hires pass, where they are not those of the first."""
        if not any(has_negative_words(text) for text in positives + negatives):
            return positives, negatives
        self.hr_sources = {True: self._images(positives, None), False: self._images(negatives, None)}
        return [without_negative_words(t) for t in positives], [without_negative_words(t) for t in negatives]

    @staticmethod
    def _images(prompts, separator, terms=None):
        split = [re.split(rf"\b{separator}\b", text) if separator else [text] for text in prompts]
        if not terms or max(terms) < 2:
            return split
        images, at = [], 0
        for count in terms:
            own = split[at:at + count]
            at += count
            images.append([" ".join(dict.fromkeys(region)) for region in zip(*own)])
        return images

    ###################################################
    ##### Encoding them

    def prepare(self, p, start, count, token_count=None, hires=False):
        """Encode the words of the images of the batch about to run. Has to come after
        the LoRAs were loaded, since they change the text encoder as well."""
        self.encoded = {}
        self.hires = False
        if not self.found:
            return
        cache = {}
        steps = p.steps
        self._encode_batch(p, False, self.sources, start, count, (steps, None), token_count, cache)
        if hires:
            hr_steps = getattr(p, "hr_second_pass_steps", 0) or steps
            self._encode_batch(p, True, self.hr_sources or self.sources, start, count, (steps, hr_steps), token_count, cache)

        batches = [images for images in self.encoded.values() if images]
        self.alike = all(image == images[0] for images in batches for image in images[1:])

    def _encode_batch(self, p, hires, sources, start, count, steps, token_count, cache):
        for positive, images in sources.items():
            batch = images[start:start + count] or images[-1:]
            self.encoded[(hires, positive)] = [[self._schedule(p, text, steps, token_count, cache) for text in regions]
                                               for regions in batch]

    def _schedule(self, p, text, steps, token_count, cache):
        if not has_negative_words(text):
            return []
        out = []
        for last, scheduled in prompt_parser.get_learned_conditioning_prompt_schedules([text], *steps)[0]:
            found = tuple(negative_words(scheduled))
            if found not in cache:
                cache[found] = self._encode(p, found, token_count) if found else None
            out.append((last, cache[found]))
        return out

    def _encode(self, p, found, token_count):
        tokens, weights = [], []
        for word, weight in found:
            one = self._encode_word(p, word, weight, token_count)
            tokens.append(one)
            # the U-Nets and Flux carry the strength in the encoded word already
            weights += [-1.0 if self.kind in ("UNet", "Flux") else weight * self.gain.get(self.kind, 1.0)] * one.shape[0]
        return Words(torch.cat(tokens), weights)

    def _encode_word(self, p, word, weight, token_count):
        plain = word.replace("\\(", "(").replace("\\)", ")")
        text = f"({word}:{-weight})" if self.kind in ("UNet", "Flux") else plain
        # Marked as negative, since encoding a positive prompt uses up the reference
        # image of the models that can edit one
        prompt = prompt_parser.SdConditioning([text], is_negative_prompt=True, width=p.width, height=p.height)
        with devices.autocast():
            cond = prompt_parser.get_learned_conditioning(p.sd_model, prompt, p.steps)[0][0].cond
        if isinstance(cond, dict):
            cond = cond["crossattn"]

        if self.kind == "UNet":
            return cond[1:token_count(word) + 2]
        if self.kind == "Flux":
            return cond[:token_count(word) + 1]
        if self.kind == "Anima":
            cond = cond.reshape(-1, cond.shape[-1])
            used = cond.abs().sum(dim=-1).nonzero()
            cond = cond[:int(used.max()) + 1] if used.numel() else cond[:1]
            return cond[:-1] if cond.shape[0] > 1 else cond
        head, tail = HEAD.get(self.kind, 0), TAIL.get(self.kind, 0)
        return cond[head:cond.shape[0] - tail] if cond.shape[0] > head + tail else cond

    ###################################################
    ##### Looking them up

    def get(self, positive, image=0, region=0):
        """The Words of a region at the current step, or None."""
        images = self.encoded.get((self.hires, positive)) or self.encoded.get((False, positive))
        if not images:
            return None
        regions = images[min(image, len(images) - 1)]
        if not 0 <= region < len(regions):
            return None
        for last, words in regions[region]:
            if self.step <= last:
                return words
        return regions[region][-1][1] if regions[region] else None

    def merged(self, positive, image=0):
        """The words of all regions together, for a pass that has no regions."""
        images = self.encoded.get((self.hires, positive)) or self.encoded.get((False, positive))
        if not images:
            return None
        regions = len(images[min(image, len(images) - 1)])
        found = [words for words in (self.get(positive, image, i) for i in range(regions)) if words]
        if len(found) < 2:
            return found[0] if found else None
        return Words(torch.cat([one.tokens for one in found]), sum((one.weights for one in found), []))

    ###################################################
    ##### The U-Nets: append the tokens in the cross attention

    def hook_unet(self, root, rowmap):
        """For the passes whose cross attention Regional Prompter leaves alone. Where
        it does not, main_forward does the same with the words of the region."""
        def flip(module, args, output):
            if self.flip:
                output[:, -self.flip:] = -output[:, -self.flip:]
            return output

        for name, module in root.named_modules():
            if "attn2" not in name or module.__class__.__name__ != "CrossAttention":
                continue
            self.handles.append(module.to_v.register_forward_hook(flip))
            self.forwards.append((module, module.forward, "forward" in module.__dict__))
            module.forward = self._unet_forward(module.forward, rowmap)

    def _unet_forward(self, original, rowmap):
        from scripts.rows import groups

        def forward(x, context=None, *args, **kwargs):
            if context is None or not self.encoded or self.paused:
                return original(x, context, *args, **kwargs)
            rows = rowmap.rows(context, kwargs.get("transformer_options"))
            if rows is None:
                return original(x, context, *args, **kwargs)

            by_words = {}
            for (positive, image, region), own in groups(rows, by_image=not self.alike).items():
                words = self.get(positive, image, region)
                by_words.setdefault(id(words) if words else 0, (words, []))[1].extend(own)
            if set(by_words) == {0}:
                return original(x, context, *args, **kwargs)

            out = None
            for words, own in by_words.values():
                part = original(x[own], self.with_words(context[own], words), *args, **kwargs) if words is None \
                    else self._flipped(original, x[own], self.with_words(context[own], words), len(words), *args, **kwargs)
                if out is None:
                    out = torch.empty((x.shape[0],) + part.shape[1:], dtype=part.dtype, device=part.device)
                out[own] = part.to(out.dtype)
            return out
        return forward

    def _flipped(self, original, x, context, count, *args, **kwargs):
        self.flip = count
        try:
            return original(x, context, *args, **kwargs)
        finally:
            self.flip = 0

    @staticmethod
    def with_words(context, words):
        if words is None:
            return context
        tokens = words.tokens.to(context)
        return torch.cat([context, tokens.unsqueeze(0).expand(context.shape[0], *tokens.shape)], dim=1)

    ###################################################
    ##### The DiT models: append them to the conditioning, turn the Value

    def extend(self, cond, words):
        """A conditioning with the words added: (cond, [(start, end, weights)])."""
        if words is None:
            return cond, []
        axis = text_axis(self.kind, cond)
        tokens = words.tokens.to(cond)
        for _ in range(axis):
            tokens = tokens.unsqueeze(0)
        tokens = tokens.expand(*cond.shape[:axis], *tokens.shape[axis:])
        length = cond.shape[axis]
        at = max(0, length - TAIL[self.kind]) if self.kind in BEFORE_TAIL else length
        joined = torch.cat([cond.narrow(axis, 0, at), tokens, cond.narrow(axis, at, length - at)], dim=axis)
        return joined, [(at, at + len(words), words.weights)]

    def hook_dit(self, root):
        for name, module, part in self._value_layers(root):
            self.handles.append(module.register_forward_hook(self._value_hook(part, self.kind == "MOSS")))

    def _value_layers(self, root):
        """(name, linear, where its output holds the Value) of the layers in which the
        image attends to the text."""
        for name, module in root.named_modules():
            kind = module.__class__.__name__
            if self.kind == "ZImage" and kind == "JointAttention" and "layers" in name:
                yield name, module.qkv, slice(-module.n_local_kv_heads * module.head_dim, None)
            elif self.kind == "Anima" and kind == "SelfCrossAttention" and name.endswith("cross_attn"):
                yield name, module.v_proj, slice(None)
            elif self.kind == "Krea" and kind == "Attention" and name.endswith(".attn"):
                if "refiner_blocks." in name or ("blocks." in name and "txtfusion" not in name):
                    yield name, module.wv, slice(None)
            elif self.kind == "MOSS" and kind == "Block" and hasattr(module, "proj"):
                if "v" in module.proj:
                    yield name, module.proj["v"], slice(None)
                else:
                    yield name, module.proj["qkv"], slice(-(module.proj["qkv"].out_features // 3), None)
            elif self.kind == "Flux" and kind == "DoubleStreamBlock":
                size = module.txt_attn.qkv.out_features // 3
                yield name, module.txt_attn.qkv, slice(2 * size, None)
            elif self.kind == "Flux" and kind == "SingleStreamBlock":
                yield name, module.linear1, slice(2 * module.hidden_size, 3 * module.hidden_size)

    def _value_hook(self, part, after_image):
        def turn(module, args, output):
            base = self.text_base if after_image else 0
            for start, end, weights in self.spans:
                if base + end > output.shape[-2]:
                    continue
                factor = torch.tensor(weights, device=output.device, dtype=output.dtype).view(-1, 1)
                output[..., base + start:base + end, part] *= factor
            return output
        return turn

    ###################################################

    def unhook(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        for module, original, had_instance in reversed(self.forwards):
            if had_instance:
                module.forward = original
            else:
                module.__dict__.pop("forward", None)
        self.forwards = []

    def unload(self):
        self.unhook()
        self.reset()
