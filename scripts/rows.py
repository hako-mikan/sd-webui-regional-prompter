"""Which prompt each row of a model call belongs to.

Every web-ui batches the positive and the negative pass in its own way. A1111 puts
the positive rows first, Forge the negative ones, and either may split them over
several calls: when the two have a different length, when the VRAM runs short, at
CFG 1, or with "skip early CFG". Counting calls and guessing from the shapes got this
wrong in several of those cases, and a region was then computed with the spans of the
negative prompt.

So keep the conditionings the denoiser callback hands over, and recognise the rows by
their content. transformer_options["cond_or_uncond"], where a web-ui passes it, says
which of the two a row is and is used to settle what the content leaves open.
"""
import torch


def cond_tensor(cond):
    """The text part of a conditioning, which SDXL carries inside a dict."""
    if isinstance(cond, dict):
        return cond["crossattn"] if "crossattn" in cond else next(iter(cond.values()))
    return cond


def split_rows(cond):
    """One tensor per prompt. Recent Forge Neo hands over a list instead of a stacked
    tensor when the prompts differ in length."""
    if cond is None:
        return []
    if isinstance(cond, (list, tuple)):
        return [cond_tensor(one) for one in cond]
    return list(cond_tensor(cond))


def token_length(cond):
    """The number of tokens of a conditioning, None when its prompts disagree."""
    if cond is None:
        return None
    lengths = {row.shape[-2] if row.dim() > 1 else row.shape[0] for row in split_rows(cond)}
    return lengths.pop() if len(lengths) == 1 else None


def same_text(row, context):
    """Whether a row of the context was made from this conditioning. It may have been
    cast to another precision, and padded with empty chunks at the end."""
    n = min(row.shape[0], context.shape[0])
    if row.dim() != context.dim() or row.shape[1:] != context.shape[1:]:
        return False
    return torch.equal(row[:n].to(context), context[:n])


class RowMap:
    def __init__(self):
        self.clear()

    def clear(self):
        self.positive = []
        self.negative = []
        self.regions = 1
        self.by_region = False
        self.region = None
        self.calls = -1
        self._context = None
        self._rows = None

    def record(self, text_cond, text_uncond, regions=1, by_region=False):
        """Called by the denoiser callback, once for every step.
        regions: how many conditionings one image has, joined by AND.
        by_region: they are ordered region by region rather than image by image."""
        self.positive = split_rows(text_cond)
        self.negative = split_rows(text_uncond)
        self.regions = max(1, regions)
        self.by_region = by_region
        self.region = None
        self.calls = -1
        self._context = None
        self._rows = None

    def place(self, index):
        """The (image, region) of a positive conditioning."""
        images = max(1, len(self.positive) // self.regions)
        if self.by_region:
            return index % images, index // images
        return index // self.regions, index % self.regions

    def rows(self, context, options=None):
        """[(positive, image, region), ...] for the rows of this context, or None when
        they cannot be told. The blocks of a model all pass the same context on, so
        only the first of them has to look."""
        if context is None:
            return None
        if context is self._context:
            return self._rows
        self._context = context
        self.calls += 1
        self._rows = self._recognise(context, (options or {}).get("cond_or_uncond"))
        return self._rows

    def _recognise(self, context, flags):
        count = context.shape[0]
        if flags and count % len(flags) == 0:
            per = count // len(flags)
            known = [flag == 0 for flag in flags for _ in range(per)]
        else:
            per = max(1, len(self.negative))
            known = [None] * count

        rows, taken = [], set()
        for i, positive in enumerate(known):
            row = self._match(context[i], positive, i % per, taken)
            if row is None:
                if positive is None:
                    return None
                row = (positive, i % per, self.region or 0)
            rows.append(row)
            taken.add(row)
        return rows

    def _match(self, context, positive, image, taken=()):
        """Two prompts can encode to the same thing, for instance when they differ in
        nothing but their NegPiP words. The image and the region it ought to be, going
        by its position, are therefore tried first."""
        region = self.region if self.region is not None else self.calls
        candidates = []
        if positive is not False:
            for k, row in enumerate(self.positive):
                at = self.place(k)
                candidates.append(((at[1] != region) * 2 + (at[0] != image), (True, *at), row))
        if positive is not True:
            for k, row in enumerate(self.negative):
                candidates.append((k != image, (False, k, 0), row))
        candidates.sort(key=lambda one: one[0])

        # a prompt that merely starts like this one is not it, so an exact length wins.
        # The others may have been padded to the length of the context
        candidates.sort(key=lambda one: one[2].shape != context.shape)
        same = [found for _, found, row in candidates if same_text(row, context)]
        # of images with the same prompt every one is there once
        return next((found for found in same if found not in taken), same[0] if same else None)


def groups(rows, by_image=False):
    """{(positive, image, region): [row, ...]}, in the order they appear."""
    out = {}
    for i, (positive, image, region) in enumerate(rows):
        out.setdefault((positive, image if by_image else 0, region), []).append(i)
    return out
