"""Region Start: for the first steps every region is a picture of its own.

The models read "6girls" for the picture as a whole, and somebody whose region is a
sixth of it easily gets lost. So while the composition forms, each region is cut out of
the noise and predicted alone, as one girl on a small picture. The predictions are put
back in their places, and from then on the calculation mode goes on as always, which
grows the parts together.

Every region has a canvas for that, a latent of its own which follows the same schedule.
It is larger than the region where the model has never seen a picture that small and
would draw patterns on it, as SDXL does at 256 pixels. The region and a narrow margin
around it are taken from the picture at every step. Without the margin the regions know
nothing of each other, and stay the panels of a comic to the end.

Forge Neo only: it needs calc_cond_uncond_batch, and the regions as conditionings.
"""
import re

import torch
from modules import extra_networks, prompt_parser

import scripts.latent as lat
from scripts.blocks import varied
from scripts.negpip_engine import without_negative_words
from scripts.regions import KEYBASE, KEYBRK, KEYCOL, KEYCOMM, KEYROW
from scripts.vgate import plain_header

# {model: (the smallest canvas, what its sides have to be a multiple of, the widest margin)}, in pixels
CANVAS = {
    "StableDiffusion": ((512, 512), 64, 64),
    "StableDiffusionXL": ((768, 832), 64, 64),
    "Anima": ((256, 256), 16, 16),
    "ZImage": ((256, 256), 16, 64),
    "Krea2": ((256, 256), 16, 16),
    "MOSSImage": ((256, 256), 16, 64),
}

############################################################
##### The prompt of one region

SINGULAR = {"girls": "girl", "boys": "boy", "women": "woman", "men": "man", "people": "person", "persons": "person",
            "characters": "character", "others": "other", "ladies": "lady", "children": "child", "kids": "kid"}
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
MANY = ("multiple", "several", "many")
PLURAL = "|".join(SINGULAR)
PERSON = "|".join([*SINGULAR.values(), *SINGULAR])
CROWD = re.compile(rf"(?<![\w-])(?:an?\s+(?:group|team|party|crowd|pair|trio)\s+of\s+)?"
                   rf"(\d+\+?|{'|'.join(NUMBERS)}|{'|'.join(MANY)})([ _-]*)((?!and\b|or\b|with\b)[a-z-]+\s+)??({PLURAL}|{'|'.join(SINGULAR.values())})\b", re.I)
SOMEBODY = re.compile(rf"(?<![\w-])(?:(\d+\+?|an?|the|{'|'.join(NUMBERS)}|{'|'.join(MANY)})[ _-]*)(?:[\w-]+[ _]+){{0,3}}?({PERSON})\b", re.I)


def number(word):
    """How many that is, None where it does not say."""
    word = word.lower()
    if word in NUMBERS or word in ("a", "an", "the"):
        return NUMBERS.get(word, 1)
    return int(word) if word.isdigit() else None


def tidy(text):
    return re.sub(r"\s*,(?:\s*,)*", ",", text).strip(" ,\r\n\t")


def lone_prompt(shared, own, regions):
    """The prompt of a region that is a picture of its own. The shared prompt counts the
    people of all regions: "6girls" for six of them is one girl in each."""
    counted = {}
    for found in CROWD.finditer(shared):
        noun = SINGULAR.get(found[4].lower(), found[4].lower())
        counted[noun] = max(counted.get(noun, 0), number(found[1]) or 0)
    total = sum(counted.values())
    # an unknown number, "multiple girls", is taken for one each
    each = bool(counted) and (0 in counted.values() or total == regions)

    people = SOMEBODY.findall(own)
    if people:
        alone = len(people) == 1 and number(people[0][0]) == 1 and people[0][1].lower() not in SINGULAR
    else:
        alone = each

    def one(found):
        if people or not each or len(counted) > 1:
            return ""  # the region says who it is, or nobody can tell
        count = "1" if found[1][0].isdigit() else "one"
        return f"{count}{found[2] or (' ' if count == 'one' else '')}{found[3] or ''}{SINGULAR.get(found[4].lower(), found[4])}"

    shared = re.sub(r"\(\s*:\s*[\d.]+\s*\)", "", CROWD.sub(one, shared))
    return tidy(", ".join(s for s in ("solo" if alone else "", tidy(shared), tidy(own)) if s))


def divide(text, usebase, usecom, keep_and=False, keep_break=False):
    """(the prompt all regions share, [prompt of a region, ...], whether there is a base)"""
    text = without_negative_words(extra_networks.parse_prompt(text)[0])
    if keep_break:
        text = re.sub(rf"\b{KEYBRK}\b", ",", text)
    text = re.sub(r"\bAND\b", "," if keep_and else KEYBRK, text)
    text, base, common = plain_header(text, usebase, usecom)
    parts = re.split(rf"\b(?:{'|'.join((KEYCOMM, KEYBASE, KEYCOL, KEYROW, KEYBRK))})\b", text)
    head = base + common
    return tidy(", ".join(tidy(part) for part in parts[:head])), [tidy(part) for part in parts[head:]], base


############################################################
##### The prediction

class RegionStart:
    def __init__(self):
        self.share = 0.0
        self.busy = False      # the hooks of the regions keep out meanwhile
        self.paused = False    # during a generation that is not Regional Prompter's
        self.clear()

    def clear(self):
        self.prompts = []      # [[the schedule of a region or None, ...] for every image of the batch]
        self.areas = {}        # {the first image of a group: what _lay_out made of it}
        self.canvas = {}
        self.last = {}

    def begin(self, p, share, **reading):
        """share: of the steps. reading: how the prompt is to be divided"""
        kind = type(p.sd_model).__name__
        self.share = 0.0
        if not share or not hasattr(p, "enable_hr"):
            return False       # img2img has its composition already
        if kind not in CANVAS or not hasattr(lat.batching_module(), "conditioning_batch"):
            print("Regional Prompter: Region Start does not support this model")
            return False
        self.share = min(max(float(share), 0.0), 1.0)
        self.smallest, self.multiple, self.margin = CANVAS[kind]
        self.reading = reading
        return self.share > 0

    ###################################################
    ##### Before the first step

    def prepare(self, rp, p, start, count):
        """Encode the regions, once the LoRAs of this batch are loaded."""
        self.clear()
        if not self.share or "Pro" in rp.mode:
            return
        known, reading = {}, self.reading
        clean = reading.get("clean") or (lambda text: text)
        for text in rp.all_prompts[start:start + count]:
            shared, parts, self.base = divide(clean(text), rp.usebase, rp.usecom, reading.get("keep_and"), reading.get("keep_break"))
            if reading.get("flip") and (rp.usecom or rp.vgate.active):
                parts = parts[::-1]
            regions = []
            for part in parts:
                # nothing is asked of an empty region: it is left to the whole picture
                alone = lone_prompt(shared, part, len(parts)) if part.strip("_ ") else None
                if alone and alone not in known:
                    known[alone] = self._encode(p, alone)
                regions.append(known.get(alone))
            self.prompts.append(regions)
        if len({len(regions) for regions in self.prompts}) != 1 or len(self.prompts[0]) < 2 or not known:
            self.prompts = []
            return
        self.seeds = [int(seed) for seed in p.all_seeds[start:start + count]]
        self.scale = p.cfg_scale
        if rp.debug:
            print("Region Start:", *known, sep="\n  ")

    def _encode(self, p, text):
        """[(last step, conditioning), ...]"""
        schedule = prompt_parser.get_learned_conditioning_prompt_schedules([text], p.steps)[0]
        needed = []
        for last, scheduled in schedule:
            needed.append((last, scheduled))
            if last >= self.share * p.steps:
                break
        width, height = self.smallest
        from backend.sampling.condition import compile_conditions

        def encode(text):
            entry = compile_conditions(p.sd_model.get_learned_conditioning(
                prompt_parser.SdConditioning([text], width=width, height=height)))[0]
            entry.pop("batch_indices", None) # it is for every image, not for the first of the batch
            return entry
        return [(last, encode(scheduled)) for last, scheduled in needed]

    ###################################################
    ##### In place of the first predictions

    def wanted(self, rp):
        if not self.prompts or self.paused or self.busy or rp.in_hr or rp.hr_returner():
            return False
        return rp.step < max(1, round(self.share * rp.total_step))

    def _owners(self, rp, x, image):
        """Which region each pixel of this image belongs to, -1 for none of them."""
        count, size = len(self.prompts[0]), tuple(x.shape[-2:])
        if rp.vgate.active:
            plan = rp.vgate.plan_of(image)
            masks = [region.mask for region in plan.regions] if plan is not None else []
        else:
            kept = rp.filters, getattr(rp, "filtershw", None)
            rp.filters, rp.filtershw = [], None
            try:
                masks = lat.region_filters(rp, x, count + self.base)[1 if self.base else 0:]
            finally:
                rp.filters, rp.filtershw = kept
        if len(masks) != count:
            return None
        row = image if varied(rp) and not rp.vgate.active else 0
        flat = [torch.nn.functional.interpolate(mask.float().reshape(-1, 1, *mask.shape[-2:])[row:row + 1], size=size, mode="nearest")[0, 0]
                .to(x.device) for mask in masks]
        most, owner = torch.stack(flat).max(0)
        return torch.where(most > 0.01, owner, torch.full_like(owner, -1))

    def _lay_out(self, rp, x, image):
        """[(region, the box around it and its margin, its mask in the box, the mask with
        the margin, the size of the canvas, the place of the box on it), ...]"""
        owner = self._owners(rp, x, image)
        if owner is None:
            return []
        step = self.multiple // 8
        found = []
        for i in range(len(self.prompts[0])):
            mask = owner == i
            if self.prompts[image][i] is None or not bool(mask.any()):
                continue
            # too wide a margin, and the neighbours of a narrow region take the place over
            narrow = min(int(mask.any(1).sum()), int(mask.any(0).sum()))
            margin = min(self.margin // 8, narrow // 6)
            wide = torch.nn.functional.max_pool2d(mask[None, None].float(), 2 * margin + 1, 1, margin)[0, 0] > 0
            rows, cols = torch.where(wide.any(1))[0], torch.where(wide.any(0))[0]
            box = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
            sizes = box[1] - box[0], box[3] - box[2]
            canvas = [-(-max(size, least // 8) // step) * step for size, least in zip(sizes, self.smallest[::-1])]
            # above the middle: what does not fit are to be the legs of somebody, not the head
            place = (canvas[0] - sizes[0]) // 4, (canvas[1] - sizes[1]) // 2
            inside = slice(box[0], box[1]), slice(box[2], box[3])
            found.append((i, box, mask[inside], wide[inside], canvas, place))
        return found

    def _paint(self, i, x, images, sigma, box, wide, size, place):
        """The canvas of a region at this noise level, with the region as it is in the
        picture. x: the images of the group"""
        key = images[0], i
        inner = (..., slice(place[0], place[0] + wide.shape[0]), slice(place[1], place[1] + wide.shape[1]))
        piece = x[..., box[0]:box[1], box[2]:box[3]]
        if key in self.canvas:
            canvas, (denoised, before) = self.canvas[key], self.last[key]
            canvas = canvas + (sigma - before) * (canvas - denoised) / before
            canvas[inner] = torch.where(wide, piece, canvas[inner])
        else:
            shape = (*x.shape[1:-2], *size)
            canvas = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed((self.seeds[image] * 100 + i) % 2 ** 63))
                                  for image in images]).to(x) * sigma
            canvas[inner] = piece
        self.canvas[key] = canvas
        return canvas, inner

    def _groups(self, rp, uncond, batch):
        """The images that can share a call: all of them, or each on its own."""
        alike = all(one is other for regions in self.prompts[:batch] for one, other in zip(regions, self.prompts[0]))
        if rp.vgate.active: # the plan of an image says how it is divided
            alike = alike and all(rp.vgate.plan_of(image) is rp.vgate.plan_of(0) for image in range(batch))
        if alike and not varied(rp) and not any("batch_indices" in one for one in uncond or []):
            return [list(range(batch))]
        return [[image] for image in range(batch)]

    @staticmethod
    def _negative(uncond, images, batch):
        """The negative prompt for these images. A ControlNet knows the whole picture only."""
        if uncond is None:
            return None
        out = []
        for one in uncond:
            if set(images) <= set(one.get("batch_indices", range(batch))):
                one = lat.of_images(one, images, batch) if len(images) < batch else one
                out.append({key: value for key, value in one.items() if key not in ("batch_indices", "control")})
        return out

    def predict(self, rp, original, whole, model, cond, uncond, x, timestep, options):
        """Stands in for calc_cond_uncond_batch. whole: the prediction as it would have been"""
        batch, sigma = x.shape[0], float(timestep.flatten()[0])
        groups = self._groups(rp, uncond, batch) if batch <= len(self.prompts) else []
        for images in groups:
            if images[0] not in self.areas:
                self.areas[images[0]] = self._lay_out(rp, x, images[0])
        if not any(self.areas[images[0]] for images in groups):
            return whole()

        times = timestep.expand(batch) if timestep.numel() == 1 else timestep
        positive, negative = torch.zeros_like(x), torch.zeros_like(x)
        covered = torch.zeros((batch,) + (1,) * (x.dim() - 3) + tuple(x.shape[-2:]), dtype=torch.bool, device=x.device)
        held = rp.vgate.paused, rp.words.paused
        self.busy = rp.vgate.paused = rp.words.paused = True
        try:
            for images in groups:
                against = self._negative(uncond, images, batch)
                for i, box, mask, wide, size, place in self.areas[images[0]]:
                    canvas, inner = self._paint(i, x[images], images, sigma, box, wide, size, place)
                    entry = next((entry for last, entry in self.prompts[images[0]][i] if rp.step < last), self.prompts[images[0]][i][-1][1])
                    call = canvas, times[images], options
                    if lat.region_lora_active:
                        lat.regioner.set_region(i + self.base)
                        ours, others = original(model, [entry], None, *call)[0], torch.zeros_like(canvas)
                        if against is not None:
                            lat.regioner.set_region(len(self.prompts[0]) + self.base)
                            others = original(model, [], against, *call)[1]
                    else:
                        ours, others = original(model, [entry], against, *call)
                    self.last[images[0], i] = (ours if uncond is None else others + self.scale * (ours - others)), sigma

                    part = (..., slice(box[0], box[1]), slice(box[2], box[3]))
                    for row, image in enumerate(images):
                        positive[image][part] = torch.where(mask, ours[row][inner], positive[image][part])
                        negative[image][part] = torch.where(mask, others[row][inner], negative[image][part])
                        covered[image][part] |= mask
        finally:
            self.busy = False
            rp.vgate.paused, rp.words.paused = held

        # the web-ui multiplies the guidance by the strengths of what it had handed over
        strength = sum(one.get("strength", 1.0) for one in cond if 0 in one.get("batch_indices", (0,)))
        if strength and abs(strength - 1.0) > 1e-6:
            positive = negative + (positive - negative) / strength
        if not bool(covered.all()):
            rest = whole()
            positive, negative = torch.where(covered, positive, rest[0]), torch.where(covered, negative, rest[1])
        return positive, negative
