"""The Random division: a random layout of the regions, large and small ones fitted into each
other without a gap.

Columns and rows put everybody side by side at the same size, and masks for six people are
a lot of work. Here the picture is cut into a coarse grid, every region gets a size and a
place at random, and grows from there cell by cell until the grid is full. The regions
stay in one piece each, and rather compact, as somebody has to fit into them.

The layout follows from its seed, the shape of the picture, the ratios and the number of
regions alone, so the same values bring it back.
"""
import math
import random
import re

import numpy as np
import torch
from modules import devices
from PIL import Image, ImageDraw

from scripts.regions import ALLALLKEYS, ALLKEYS, KEYBASE, KEYBRK, KEYCOMM, RegionCell, RegionRow, floatdef

VARIATION = 0.5
CELLS = 8         # of the grid, for each region
TRIES = 60        # layouts to choose the best from
TALL = 2.2        # people are taller than wide
STAGGER = 1.5     # how much two of the wishes in _fill count
HEADROOM = 3.0


def count_regions(prompt, common=False, base=False, keep_break=False):
    """How many regions a prompt has. common, base: the first part is that, even if only
    BREAK stands behind it. keep_break: BREAK is not a separator."""
    prompt = re.sub(r"\bAND\b", KEYBRK, prompt)
    for key, wanted in ((KEYCOMM, common), (KEYBASE, base)):
        if wanted and key not in prompt and not keep_break:
            prompt = prompt.replace(KEYBRK, key, 1)
        if key in prompt:
            prompt = prompt.split(key, 1)[1]
    keys = [key for key in ALLKEYS if key not in (KEYCOMM, KEYBASE)] + ([] if keep_break else [KEYBRK])
    return 1 + sum(prompt.count(key) for key in keys)


def read_weights(ratios, count):
    """The size of each region on average, from the divide ratio. What is missing is 1."""
    weights = []
    for part in re.split("[,;]", ratios or ""):
        try:
            weights.append(float(part))
        except ValueError:
            weights.append(1.0)
    weights = [w if w > 0 and math.isfinite(w) else 1.0 for w in weights[:count]]
    return weights + [1.0] * (count - len(weights))


def grid_size(count, aspect):
    """(rows, columns) of cells that are about square. aspect: width / height"""
    aspect = min(max(aspect, 0.2), 5.0)
    rows = max(2, round(math.sqrt(max(count * CELLS, 24) / aspect)))
    return rows, max(2, round(rows * aspect))


def layout(count, weights, aspect, seed, variation=VARIATION):
    """The number of the region in each cell of the grid."""
    rows, cols = grid_size(count, aspect)
    if count < 2:
        return np.zeros((rows, cols), int)
    # only random() is promised to stay the same between versions of Python
    draw = random.Random(int(seed)).random
    variation = min(max(float(variation), 0.0), 1.0)
    sizes = [w * math.exp(2.8 * variation * (draw() - 0.5)) for w in weights]
    # nobody is squeezed into a cell or two, whatever the ratios say
    sizes = [max(size / sum(sizes), 0.4 / count) for size in sizes]
    sizes = [size / sum(sizes) * rows * cols for size in sizes]

    best = None
    for _ in range(TRIES):
        grid, off = _fill(rows, cols, sizes, variation, draw)
        if best is None or off < best[1]:
            best = grid, off
    return best[0]


def _fill(rows, cols, sizes, variation, draw):
    """One attempt: (the grid, how far its worst region is from the size and shape it should have)"""
    radius = [math.sqrt(size / math.pi) for size in sizes]
    grid = np.full((rows, cols), -1)
    centres = {}
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):  # the large ones choose first
        free = [(int(draw() * rows), int(draw() * cols)) for _ in range(16)]
        room = lambda c: min((math.dist(c, other) / (radius[i] + radius[j]) for j, other in centres.items()), default=draw())
        centres[i] = max(free, key=room)
        if grid[centres[i]] >= 0:  # taken: there is always room for one cell each
            centres[i] = min(zip(*np.where(grid < 0)), key=lambda c: math.dist(c, centres[i]))
        grid[centres[i]] = i

    held = [1] * len(sizes)
    for _ in range(rows * cols - len(sizes)):
        edges = {}
        for r, c in zip(*np.where(grid < 0)):
            around = [grid[y, x] for y, x in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if 0 <= y < rows and 0 <= x < cols]
            for i in {i for i in around if i >= 0}:
                away = math.hypot((r - centres[i][0]) / TALL, c - centres[i][1]) / radius[i]
                edges.setdefault(i, []).append((away - 0.35 * around.count(i) + 0.8 * variation * draw(), (r, c)))
        i = min(edges, key=lambda i: held[i] / sizes[i])  # the one most behind its size
        grid[min(edges[i])[1]] = i
        held[i] += 1
    # a snake has the right size as well, but there is no room for anybody in it
    beside = [int(((grid[1:] == i) & (grid[:-1] == i)).sum() + ((grid[:, 1:] == i) & (grid[:, :-1] == i)).sum()) for i in range(len(sizes))]
    compact = min(near / max(2 * n - 2 * math.sqrt(n), 1) for near, n in zip(beside, held))
    # Somebody right below somebody else loses the head to them, so the middles of the
    # regions are to be spread from left to right, like the joints of a brick wall
    middle = sorted(float(np.where(grid == i)[1].mean()) for i in range(len(sizes)))
    wanted = 0.7 * cols / len(sizes)
    crowded = sum(max(0.0, 1.0 - (b - a) / wanted) for a, b in zip(middle, middle[1:])) / (len(sizes) - 1)
    off = max(abs(math.log(have / size)) for have, size in zip(held, sizes))
    # A head that does not fit reaches into the region above, and takes the hair from there
    heights = [np.ptp(np.where(grid == i)[0]) + 1 for i in range(len(sizes))]
    low = sum(max(0.0, 1.0 - height / (0.6 * rows)) for height in heights) / len(sizes)
    return grid, off + 2.0 * (1.0 - compact) + min(1.0, cols / rows) * (STAGGER * crowded + HEADROOM * low)


def enlarge(grid, height, width):
    """The grid laid onto a picture or latent of that size."""
    rows, cols = grid.shape
    return grid[np.arange(height) * rows // height][:, np.arange(width) * cols // width]


def randdealer(self, p, aratios, bratios):
    """The areas of the regions as masks for all generation modes: ransors, one for each
    region less the share of the base prompt, and ranbase, what is left to the base."""
    count = getattr(p, "region_count", None) or count_regions(p.prompt, self.usecom, self.usebase, self.optbreak)
    grid = layout(count, read_weights(aratios, count), p.width / p.height, self.layout_seed, self.layout_variation)
    owner = torch.from_numpy(enlarge(grid, p.height // 8, p.width // 8)).to(devices.device)

    shares = [floatdef(b, 0) for b in re.split("[,;]", bratios or "0")] if self.usebase else [0]
    shares += shares[:1] * (count - len(shares))
    self.ransors = [(owner == i).float() * (1 - shares[i]) for i in range(count)]
    self.ranbase = 1 - sum(self.ransors)
    self.aratios = [RegionRow(0, 1, [RegionCell(0, 0, 0, 0) for _ in range(count)])]


class Layouts:
    """The layout seed of every image: a fixed one, or that of the image itself."""
    def __init__(self, p, seed):
        fixed = seed is not None and int(seed) >= 0
        self.size = max(1, p.batch_size)
        seeds = [int(s) for s in getattr(p, "all_seeds", None) or [getattr(p, "seed", 0) or 0]]
        self.seeds = [int(seed)] if fixed else seeds
        self.source = None  # what the layouts are made from. V-Gate asks for them itself

    def of_image(self, index):
        return self.seeds[min(index, len(self.seeds) - 1)]

    def of_batch(self, number):
        """One for each image, or a single one where they are all the same."""
        seeds = [self.of_image(number * self.size + i) for i in range(self.size)]
        return seeds if len(set(seeds)) > 1 else seeds[:1]


def lay_out_batch(self, seeds):
    """The areas for every image of a batch, in ranbatch. Those of the first one stay in
    ransors and ranbase, where everything looks that has no image to go by."""
    self.ranbatch, self.ranshares = [], {}
    if self.layouts.source:
        from scripts.regions import matrixdealer
        for seed in reversed(seeds):
            self.layout_seed = seed
            matrixdealer(self, *self.layouts.source, self.mode)
            self.ranbatch.insert(0, (self.ranbase, self.ransors))
    self.layout_seed = seeds[0]


def varied(self):
    """Whether the images of this batch are divided differently."""
    return "Ran" in self.mode and len(getattr(self, "ranbatch", ())) > 1


def areas_of(self, image=0):
    """The areas of one image in the order of the prompt, with the base in front."""
    base, regions = self.ranbatch[min(image, len(self.ranbatch) - 1)] if varied(self) else (self.ranbase, self.ransors)
    return [base] + list(regions) if self.usebase else list(regions)


def new_seed():
    return random.randrange(2 ** 32)


def preview(ratios, usecom, usebase, options, seed, variation, height, width, prompt, image=None, alpha=0.5):
    """(picture of the layout, template of the prompt). The numbers are those of the regions."""
    options = options or []
    keep_break = any("BREAK" in option and "AND" not in option for option in options)
    if any(key in prompt for key in ALLALLKEYS):
        count = count_regions(prompt, usecom, usebase, keep_break)
    else:
        count = len(re.split("[,;]", ratios))
    seed = new_seed() if seed is None or int(seed) < 0 else int(seed)
    grid = layout(count, read_weights(ratios, count), width / height, seed, variation)

    w = 160 if width >= height else max(60, int(160 * width / height))
    h = max(60, int(w * height / width))
    colours = np.array([[int(255 * v) for v in _colour(i, count)] for i in range(count)], np.uint8)
    picture = Image.fromarray(colours[enlarge(grid, h, w)])
    draw = ImageDraw.Draw(picture)
    for i in range(count):
        cells = np.argwhere(grid == i)
        r, c = min(cells, key=lambda cell: ((cells - cell) ** 2).sum())  # the middle, but inside of it
        shown = count - 1 - i if "Flip prompts" in options else i
        draw.text(((c + 0.5) * w / grid.shape[1] - 3, (r + 0.5) * h / grid.shape[0] - 5), str(shown), "black")
    picture = picture.resize(image.size if image is not None else (int(width), int(height)), Image.NEAREST)
    if image is not None:
        picture = Image.blend(picture, image.convert("RGB"), alpha)

    template = f" {KEYBRK} \n" * (count - 1)
    for key, wanted in ((KEYBASE, usebase), (KEYCOMM, usecom)):
        template = f" {key} \n" + template if wanted else template
    return picture, template, seed


def _colour(i, count):
    import colorsys
    return colorsys.hsv_to_rgb(i / count, 0.45 if i % 2 else 0.65, 0.95)
