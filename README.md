# Regional Prompter
![top](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/top2.jpg)
- custom script for [AUTOMATIC1111's stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) 
- Different prompts can be specified for different regions

- [AUTOMATIC1111's stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) 用のスクリプトです
- 垂直/平行方向に分割された領域ごとに異なるプロンプトを指定できます

[<img src="https://img.shields.io/badge/言語-日本語-green.svg?style=plastic" height="25" />](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/main/README.JP.md)
[<img src="https://img.shields.io/badge/Support-%E2%99%A5-magenta.svg?logo=github&style=plastic" height="25" />](https://github.com/sponsors/hako-mikan)

## Updates 2026.12.29.0000 (JST)
- new generation mode [V-Gate](#v-gate): all regions in a single pass, also at CFG 1
- [NegPiP](#negpip) is built in: `(word:-1.0)` takes a word away from the region it is written in, or from the whole picture when the prompt has no regions
- Prompt mode works on Anima, Z-Image and MOSS-Image, through V-Gate
- the [Random](#random) division is new: it fits large and small regions into each other like the blocks of Tetris, for a dynamic composition with people in front of and behind each other
- add [Region Start](#regionstart) (Forge Neo only): for the first steps every region is drawn as a picture of its own, so that fewer people go missing or blend into each other when there are many
- how long Attention mode holds the regions of Anima apart, 35% of the steps so far, can be changed in the [settings](#anima-end)
- the self attention penalty of Attention mode on Anima can be changed in the [settings](#anima-penalty), for when more people appear than asked for
- support Forge Neo 2.34, where regions of different length raised `'list' object has no attribute 'shape'`
- fix Latent mode on Forge Neo with SD1.5 and SDXL, where the regions were not separated and the picture came out burnt
- fix a LoRA in the common prompt being applied once per region when a region has a LoRA of its own, which broke the picture with several LoRAs (#422)
- fix a LoRA used in several regions being added up on A1111 and reForge
- fix `AND` inside of a region or the common prompt breaking the picture in Attention mode with "disable convert 'AND' to 'BREAK'" (#426)
- fix regions moving to their neighbour in batches whose prompts differ, as with Dynamic Prompts (#403)
- fix Attention mode computing with the wrong number of heads on A1111 when the negative prompt is as long as all regions together
- fix the positive and the negative prompt being mixed up with DDIM, PLMS and UniPC in the same case
- fix Attention mode with hires fix stopping with `shape ... is invalid for input of size` on Forge Neo, which rounds the size
- fix Latent with Prompt mode multiplying the CFG scale on the Forges
- fix the negative prompt vanishing with "Use common negative prompt" and no separator in it, and the tab not switching when an infotext is pasted
- fix the NegPiP extension cutting prompts at `BREAK` or `AND` after Regional Prompter had been used once, even with it switched off again
- fix Latent mode mixing all regions, and the checkbox of one panel switching the other one on, with sd-webui-vgate-regional installed
- the preset file is no longer lost when the web-ui is closed while it is written

**Pictures can differ from earlier versions** where one of these applied, most of all with a LoRA in the common prompt: its strength is now what is written, so raise it if the effect is too weak.

## Updates 2026.10.25.0100 (JST)
- support MOSS-Image on Forge Neo, in Latent and Attention mode
- fix Regional Prompter doing nothing on A1111 and reForge since the update of 2026.09.04, which raised `No module named 'backend'` there
- fix the checkbox of Regional Prompter switching LoRA Block Weight instead (and the other way round) when both are installed: their accordions shared element ids
- fix the LoRA stop step raising `object of type 'int' has no len()` on Forge (#400)
- fix two LoRAs in Latent mode coming out weaker and different on every run with the same settings on Forge (#400)
- fix Regional Prompter switching Forge's on-the-fly LoRA off after every generation, active or not, which broke the LoRA on GGUF and low bit Flux models (#409)

## Updates 2026.09.04 (JST)
- support the Forge Neo models: Z-Image, Anima, Krea2
- fix the guidance being multiplied by the number of regions on those models

| Model \ Mode  | Latent | Attention | Region LoRA |
|---------------|--------|-----------|-------------|
| Z-Image       | ○      | △         | ×           |
| Krea2         | ○      | ○         | ×           |
| Anima         | ○      | ○         | ×           |
| MOSS-Image    | ○      | ○         | ×           |

○ : Supported  
△ : Scenery and figures separate well, but two regions that each want to be the single centred subject on a plain background tend to merge into one.  
× : Not supported  

Region LoRA still names blocks the way the U-Nets do, so it has nothing to match on these models and does nothing.

These models do not cut the prompt into 75 token chunks, so Attention mode cannot
divide one prompt the way it does on SD and SDXL. Each region is encoded on its
own instead, and the regions are separated inside the model's own attention:
an image token still sees the whole image, which is what keeps the result one
picture rather than a collage, but it only sees the prompt of its own region.
This is the method described [here (Japanese)](https://note.com/gcem156/n/n5489ac014a55).
MOSS-Image lays its sequence out the other way round, image first and text after
it, and its two text embedder blocks see the text alone, so those are kept to one
region each as well. The token grid is 16 pixels, so the edge between two regions
can come out stepped.

Anima has a cross attention of its own instead, so there is no single softmax to
separate the regions inside. Its cross attention is blocked in the same way, and
its self attention is leaned on with a small penalty rather than closed, for the
first third of the schedule only; after that nothing is masked and the model
knits the regions together. This follows what the ComfyUI node
[Anima Regional Conditioning](https://github.com/Sen-sou/Comfyui-Anima-Regional-Conditioning)
arrived at. Closing the self attention instead separates the regions harder but
turns the picture into a collage, each region composing for its own half.
The penalty can be changed in the [settings](#anima-penalty).

Attention mode costs about the same as Latent mode here for two regions, and
less as regions are added, since the model runs once rather than once per region.
It is still slower than a plain generation: a masked attention has to go through
PyTorch's own kernel, because SageAttention and the other fused kernels take a
mask argument and then ignore it.

## Updates 2025.01.28.2000 (JST)
- support reForge
- reForgeに対応

| Mode \ Client             |  A1111      | Forge         | reForge      
|------------------|--------------------|---------------|---------------|
| Attention Mode   | ○                 | ○            | ○            |
| Latent Mode      | ○                 | △             | △             |
| LoRA (Latent)           | ○                 | ○             | ×             |

○ : Supported  
△: Supported, but may not function properly with large batch sizes. Depends on VRAM.  
×: Not supported

## for LoHa, LoCon users 
**About LoRA/LoCon/LoHa**  
There are certain constraints due to the specifications of the Web-UI regarding the following:
These constraints arise because the Web-UI cannot perform specific optimizations when applying LoRA and does not support mid-strength changes to LoRA.
- **LoRA**: Can be applied without a decrease in speed.
- **LoCon/LoHa**: It can be used when the "Use LoHa or other" option is enabled, but this results in a slower generation speed. This constraint is based on the Web-UI's specifications.

**LoRA/LoCon/LoHaについて**
LoRAの種類別の使用条件です。
- **LoRA**: 速度低下なく適用可能です。
- **LoCon/LoHa**: "Use LoHa or other" オプションを有効にすると使用できますが、生成速度が遅くなります。この制約はWeb-UIの仕様に基づいています。Forgeの場合制限はありません。


# Overview
Latent couple extension performs U-Net calculations on a per-prompt basis, but this extension performs per-prompt calculations inside U-Net. See [here(Japanese)](https://note.com/gcem156/n/nb3d516e376d7) for details. Thanks to furusu for initiating the idea. Additional, Latent mode also supported.

## index
- [2D regions](#2D)
- [Latent mode(LoRA)](#latent) 
- [regions by inpaint](#inpaint) 
- [regions by prompt](#divprompt) 

## Usage
This section explains how to use the following image, explaining how to create the following image.  
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/sample.jpg)  
Here is the prompt.
```
green hair twintail BREAK
red blouse BREAK
blue skirt
```
setting
```
Active : On
Use base prompt : Off
Divide mode : Vertical
Divide Ratio : 1,1,1
Base Ratio : 
````
This setting divides the image vertically into three parts and applies the prompts "green hair twintail" ,"red blouse" ,"blue skirt", from top to bottom in order.

### Active  
This extension is enabled only if "Active" is toggled.

### Prompt
Prompts for different regions are separated by `BREAK` keywords. 
Negative prompts can also be set for each area by separating them with `BREAK`, but if `BREAK` is not entered, the same negative prompt will be set for all areas.

Using `ADDROW` or `ADDCOL` anywhere in the prompt will automatically activate [2D region mode](#2D).

### Use base prompt
Check this if you want to use the base prompt, which is the same prompt for all areas. Use this option if you want the prompt to be consistent across all areas.
When using base prompt, the first prompt separated by `BREAK` is treated as the base prompt.
Therefore, when this option is enabled, one extra `BREAK`-separated prompt is required compared to Divide ratios.

Automatically turned on when `ADDBASE` is entered.

### Divide ratio
If you enter 1,1,1, the image will be divided into three equal regions (33,3%, 33,3%, 33,3%); if you enter 3,1,1, the image will be divided into 60%, 20%, and 20%. Fractions can also be entered: 0.1,0.1,0.1 is equivalent to 1,1,1. For greatest accuracy, enter pixel values corresponding to height / width (vertical / horizontal mode respectively), eg 300,100,112 -> 512.

Using a `;` separator will automatically activate 2D region mode.

### Base ratio
Sets the ratio of the base prompt; if base ratio is set to 0.2, then resulting images will consist of `20%*BASE_PROMPT + 80%*REGION_PROMPT`. It can also be specified for each region, in the same way as "Divide ratio" - 0.2, 0.3, 0.5, etc. If a single value is entered, the same value will be applied to all areas.

### split mode
Specifies the direction of division. Horizontal and vertical directions can be specified.
In order to specify both horizontal and vertical regions, see 2D region mode.

## calcutation mode  
Internally, system use BREAK in Attention mode and AND in Latent mode. AND/BREAK is automatically converted depending on the mode being used, but there is no problem whether you input BREAK or AND in the prompt.
### Attention  
Normally, use this one.  
### Latent
Slower, but allows separating LoRAs to some extent. The generation time is the number of areas x the generation time of one pic. See [known issues](#knownissues).

Example of Latent mode for [nendoorid](https://civitai.com/models/7269/nendoroid-figures-lora),
[figma](https://civitai.com/models/7984/figma-anime-figures) LoRA separated into left and right sides to create.  
<img src="https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/sample2.jpg" width="400">

### <a id="v-gate">V-Gate</a>
Attention and Latent mode compute every region on its own and put the results together. V-Gate runs the model once on a prompt that holds all regions, and changes only the Values of the attention: inside a region the words of its own prompt are amplified, and those of the other regions subtracted. The composition stays that of one picture, borders between the regions hardly show, and it works at CFG 1.

| | SD1.5, SDXL | Anima | Z-Image, Lumina2 | MOSS-Image | Krea2, Flux |
|---|---|---|---|---|---|
| A1111, reForge, Forge | ○ | - | - | - | × |
| Forge Neo | ○ | ○ | ○ | ○ | × |

Where it is not supported, Attention mode is used instead.

- Own strength: how much the words of a region are amplified in it. 1 leaves them as they are.
- Cross strength: how much of the other regions remains. 1 leaves them as they are, 0 removes them, below 0 pushes away from them.
- Border of the regions: `exact_mask` keeps to the mask, `voronoi_soft` blends the regions into each other. With many narrow regions the colours of `voronoi_soft` leak into the neighbours.
- Apply (word:1.5) to the Values as well: emphasis without a shift of the composition. It multiplies the Own strength, so (word:1.1) is a little stronger than the bare word. This also works on the models that ignore emphasis.

Matrix, Mask and Prompt (Prompt-Ex) can be used as in the other modes. LoRAs cannot be separated by region, and the negative prompt has no regions. V-Gate comes from sd-webui-vgate-regional; MiniMax-H3, which that extension also has code for, is not included because none of the web-uis runs it.

Prompt does not use the Divide Ratio. It looks for the place of each prompt in the picture, so the order of the regions is not kept: use Matrix to line people up. The same Own and Cross strength act more strongly in Prompt.

### <a id="negpip">NegPiP</a>
With "NegPiP" checked, a word with a negative weight is drawn less instead of more. It counts for the region it is written in, in all three modes:
```
2girls, street ADDCOMM silver hair, (glasses:-1.5) ADDCOL orange hair, round glasses
```
In the common or base prompt it counts for all regions. A word that is in the common prompt and in a region counts once there, with the weight of the region. It also works without any region in the prompt, as long as Regional Prompter is active. Weights between -0.5 and -2 are a good start; on Krea2 the effect is weak. On Anima a weight acts about as strongly in Attention and Latent mode as in V-Gate, and five times stronger in a prompt without regions, as with the extension.

This is the method of [sd-webui-negpip](https://github.com/hako-mikan/sd-webui-negpip). Both can be installed: while Regional Prompter is active and "NegPiP" is checked, the other extension is switched off for that generation, whatever its own checkbox says. Otherwise it works as before, and so it does in the pass ADetailer makes over the faces.

### Use common prompt
If this option enabled, first part of the prompt is added to all region parts.

Automatically turned on when `ADDCOMM` is entered.
```
best quality, 20yo lady in garden BREAK
green hair twintail BREAK
red blouse BREAK
blue skirt
```
If common is enabled, this prompt is converted to the following:
```
best quality, 20yo lady in garden, green hair twintail BREAK
best quality, 20yo lady in garden, red blouse BREAK
best quality, 20yo lady in garden, blue skirt
```
So you must set 4 prompts for 3 regions. If `Use base prompt` is also enabled 5 prompts are needed. The order is as follows: common, base, prompt1,prompt2,...

## <a id="random">Random</a>
With `Random` as the `Main Splitting`, the regions are laid out for you: large and small ones, fitted into each other without a gap like the blocks of Tetris. Even columns or rows line everybody up at the same size. Here size and place differ, so people stand in front of and behind each other. It works in Attention, Latent and V-Gate mode; to keep several people apart, V-Gate is the best choice.
```
6girls, fighting, dynamic pose BREAK
1girl, red hair, red dress BREAK
1girl, orange hair, holding hammer BREAK
...
```
The number of regions is that of the prompt. `ADDCOL`, `ADDROW` and `BREAK` all do the same here.

- Divide Ratio: the size of each region on average. With `2,1,1` the first is about twice as large as the others. What is missing counts as 1.
- layout seed: decides the layout. At -1 it follows the seed of the image, so every generation gets another one. The value is written into the picture's parameters, and pasting them brings the layout back.
- difference in size: 0 makes the regions about the same size, 1 as different as possible.
- shuffle and keep: makes a new layout, shows it and fixes its seed.
- new one for each seed: sets the layout seed back to -1.
- visualize and make template: shows the layout for the size and the prompt of the page. At a layout seed of -1 it is one example.

At a layout seed of -1 every image has a layout of its own, within a batch as well, and the seed of an image is enough to get its layout back. Enter a number to give the whole batch the same one.

## <a id="regionstart">Region Start</a>
Forge Neo only. For the first steps every region is cut out and drawn as a picture of its own. The other steps finish the whole as one picture, in the calculation mode you chose (Attention, Latent or V-Gate).

A model reads `6girls` for the picture as a whole, and somebody whose region is a sixth of it easily goes missing or blends into the neighbours. With Region Start each region is a small picture of one person while the composition forms, so more of them turn up. It does the most together with [Random](#random).

The slider sets the share of the steps that are drawn this way. 0 switches it off. Good values to start from:

|Model|Value|
|----|----|
|Anima, Krea 2, MOSS-Image|0.35|
|SDXL|0.3|
|Z-Image|0.25|
|SD1.5|0.2|

- lower it when the borders of the regions stay visible like the panels of a comic, raise it when somebody is missing
- the number of people is adjusted for you: `6girls` in the common prompt is `1girl` in each of six regions. With fewer people than regions some regions are taken for scenery, and the number is left out. A region that says `1girl` or `2girls` itself is taken at its word
- an empty region, and what no mask covers, is drawn as part of the whole picture as before
- it works in the first pass of txt2img only, not in img2img, in the second pass of Hires. fix or in Prompt mode
- NegPiP and ControlNet do not act on the regions during these steps. They do in all the others
- the value is written to the infotext

## <a id="2D">2D region assignment</a>
You can specify a region in two dimensions. Using a special separator (`ADDCOL/ADDROW`), the area can be divided horizontally and vertically. Starting at the upper left corner, the area is splited by columns when separated by `ADDCOL` and rows when separated by `ADDROW`. The ratio of division is specified as a ratio separated by a semicolon. An example is shown below; although it is possible to use `BREAK` alone to describe only the ratio, it is easier to understand if COL/ROW is explicitly specified. Using `ADDBASE `as the first separator will result in the base prompt. If no ratio is specified or if the ratio does not match the number of separators, all regions are automatically treated as equal multiples.
In this mode, the direction selected in `Divide mode` changes which separator is applied first:
- In `Coloms` mode, the image is first split to rows with `ADDROW` or `;` in Divide ratio, then each row is split to regions with `ADDCOL` or `,` in Divide ratio.
- In `Rows` mode, the image is first split to columns with `ADDCOL` or `,` in Divide ratio, then each column is split to regions with `ADDROW` or `;` in Divide ratio.
- When the flip option is enabled, it swaps the , and ;. This allows you to obtain an area that is rotated 90 degrees while keeping the same ratios used in Columns/Rows.
  
In any case, the conversion of prompt clauses to rows and columns is from top to bottom, left to right.

```
(blue sky:1.2) ADDCOL
green hair twintail ADDCOL
(aquarium:1.3) ADDROW
(messy desk:1.2) ADDCOL
orange dress and sofa
```

```
Active : On
Use base prompt : Off
Main splitting : Columns
Divide Ratio : 1,2,1,1;2,4,6
Base Ratio : 
```

![2d](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/2d.jpg)									

## <a id="visualize">visualize and make template</a>
Areas can be visualized and templates for prompts can be created.

![tutorial](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/tutorial.jpg)

Enter the area ratio and press the button to make the area appear. Next, copy and paste the prompt template into the prompt input field.

```
fantasy ADDCOMM
sky ADDROW
castle ADDROW
street stalls ADDCOL
2girls eating and walking on street ADDCOL
street stalls
```
Result is following,
![tutorial](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/sample3.jpg)


This is an example of an area using 1,1;2,3,2;3,2,3. In Columns, it would look like this:  
![flip](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/msapmle1.png)  
In Rows, it would appear as follows:  
![flip](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/msapmle2.png)  
When the flip option is enabled in Rows, it would appear as follows:  
![flip](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/msapmle3.png)	  			

"Overlay ratio" is primarily used in inpaint. By loading an image intended for inpaint on the visualize screen, you can view the regions. For further details, please refer to the following [issue](https://github.com/hako-mikan/sd-webui-regional-prompter/issues/234).


## <a id="inpaint">Mask regions aka inpaint+ (experimental function)</a>
It is now possible to specify regions using either multiple hand drawn masks or an uploaded image containing said masks (more on that later).
- First, make sure you switch to `mask divide mode` next to `Colums` / `Rows`. Otherwise the mask will be ignored and regions will be split by ratios as usual.
- Set `canvas width and height` according to desired image's, then press `create mask area`. If a different ratio or size is specified, the masks may be applied inaccurately (like in inpaint "just resize").
- Draw an outline / area of the region desired on the canvas, then press `draw region`. This will fill out the area, and colour it according to the `region` number you picked. **Note that the drawing is in black only, filling and colouring are performed automatically.** The region mask will be displayed below, to the right.
- Pressing `draw region` will automatically advance to the next region. It will also keep a list of which regions were used for building the masks later. Up to 360 regions can be used currently, but note that a few of them on the higher end are identical.
- It's possible to add to existing regions by reselecting the same number and drawing as usual.
- The special region number -1 will clear out (colour white) any drawn areas, and display which parts still contain regions in mask.
- Once the region masks are ready, write your prompt as usual: Divide ratios are ignored. Base ratios still apply to each region. All flags are supported, and all BREAK / ADDX keywords (ROW/COL will just be converted to BREAK). Attention and latent mode supported (loras maybe).
- `Base` has unique rules in mask mode: When base is off, any non coloured regions are added to the first mask (therefore should be filled with the first prompt). When base is on, any non coloured regions will receive the base prompt in full, whilst coloured regions will receive the usual base weight. This makes base a particularly useful tool for specifying scene / background, with base weight = 0.
- Masks are saved to and loaded from presets whose divide mode is `mask`. The mask is saved in the extension directory, under the folder `regional_masks`, as {preset}.png file.
- Masks can be uploaded from any image by using the empty component labelled `upload mask here`. It will automatically filter and tag the colours approximating matching those used for regions, and ignore the rest. The region / nonregion sections will be displayed under mask. **Do not upload directly to sketch area, and read the [known issues](#knownissues) section.**
- If you wish to draw masks in an image editor, this is how the colours correspond to regions: The colours are all variants of `HSV(degree,50%,50%)`, where degree (0:360) is calculated as the maximally distant value from all previous colours (so colours are easily distinguishable). The first few values are essentially: 0, 180, 90, 270, 45, 135, 225, 315, 22.5 and so on. The choice of colours decides to which region they correspond.
- Protip: You may upload an openpose / depthmap / any other image, then trace the regions accordingly. Masking will ignore colours which don't belong to the expected colour standard.

![RegionalMaskGuide2](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/RegionalMaskGuide2.jpg)
![RegionalMaskGuide2B](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/RegionalMaskGuide2B.jpg)


Here is sample and code  
using mask and prompt`landscape BREAK moon BREAK girl`.
Using XYZ plot prompt S/R, changed `moon BREAK girl` to others.  
![RegionalMaskSample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/isample1.png)



## <a id="divprompt">region specification by prompt (experimental)</a>
The region is specified by the prompt. The picture below was created with the following prompt, but the prompt `apple printed` should only affect the shirt, but the actual apples are shown and so on. 
```
lady smiling and sitting, twintails green hair, white skirt, apple printed shirt
```
![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample1.png)
If you enhance the effect of `apple printed` to `:1.4`, you get, 

![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample4.png)
The prompt region specification allows you to calculate the region for the "shirt" and adapt the "printed apples".

![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample6.png)
```
lady smiling and sitting, twintails green hair, white skirt, shirt BREAK
(apple printed:1.4),shirt
```
![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample2.png)

### How to use
### syntax
```
baseprompt target1 target2 BREAK
effect1, target1 BREAK
effect2 ,target2
```

First, write the base prompt. In the base prompt, write the words (target1, target2) for which you want to create a mask. Next, separate them with BREAK. Next, write the prompt corresponding to target1. Then enter a comma and write target1. The order of the targets in the base prompt and the order of the BREAK-separated targets can be back to back.

```
target2 baseprompt target1  BREAK
effect1, target1 BREAK
effect2 ,target2
```
is also effective.

### threshold
The threshold used to determine the mask created by the prompt. This can be set as many times as there are masks, as the range varies widely depending on the target prompt. If multiple areas are used, enter them separated by commas. For example, hair tends to be ambiguous and requires a small value, while face tends to be large and requires a small value. These should be ordered by BREAK.

```
a lady ,hair, face  BREAK
red, hair BREAK
tanned ,face
```
`threshold : 0.4,0.6`
If only one input is given for multiple regions, they are all assumed to be the same value.

### Prompt and Prompt-EX
The difference is that in Prompt, duplicate areas are added, whereas in Prompt-EX, duplicate areas are overwritten sequentially. Since they are processed in order, setting a TARGET with a large area first makes it easier for the effect of small areas to remain unmuffled.

### Accuracy
In the case of a 512 x 512 image, Attention mode reduces the size of the region to about 8 x 8 pixels deep in the U-Net, so that small areas get mixed up; Latent mode calculates 64*64, so that the region is exact.  
```
girl hair twintail frills,ribbons, dress, face BREAK
girl, ,face
```
Prompt-EX/Attention
![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample5.png)
Prompt-EX/Latent
![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample3.png)


### Mask
When an image is generated, the generated mask is displayed. It is generated at the same size as the image, but is actually used at a much smaller size.

## Difference between base and common
```
a girl ADDCOMM (or ADDBASE)
red hair BREAK
green dress
```
If there is a prompt that says `a girl` in the common clause, region 1 is generated with the prompt `a girl , red hair`. In the base clause, if the base ratio is 0.2, it is generated with the prompt `a girl` * 0.2 + `red hair` * 0.8. Basically, common clause combines prompts, and base clause combines weights (like img2img denoising strength). You may want to try the base if the common prompt is too strong, or fine tune the (emphasis).
The immediate strength that corresponds to the target should be stronger than normal. Even 1.6 doesn't break anything.

## <a id="knownissues">Known issues</a>
- Due to an [issue with gradio](https://github.com/gradio-app/gradio/issues/4088), uploading a mask or loading a mask preset more than twice in a row will fail. There are two workarounds for this:
1) Before EVERY upload / load, press `create mask area`.
2) Modify the code in gradio.components.Image.preprocess; add the following at the beginning of the function (temporarily):
```
        if self.tool == "sketch" and self.source in ["upload", "webcam"]:
            if x is not None and isinstance(x, str):
                x = {"image":x, "mask": x[:]}
```
The extension cannot perform this override automatically, because gradio doesn't currently support [custom components](https://github.com/gradio-app/gradio/issues/1432). Attempting to override the component / method in the extension causes the application to not load at all.

3) Wait until a fix is published.

- Lora corruption in latent mode. Some attempts have been made to improve the output, but no solution as of yet. Suggestions below.
1) Reduce cfg, reduce lora weight, increase sampling steps.
2) Use the `negative textencoder` + `negative U-net` parameters: these are weights between 0 and 1, comma separated like base. One is applied to each lora in order of appearance in the prompt. A value of 0 (the default) will negate the effect of the lora on other regions, but may cause it to be corrupted. A value of 1 should be closer to the natural effect, but may corrupt other regions (greenout, blackout, SBAHJified etc), even if they don't contain any loras. In both cases, a higher lora weight amplifies the effect. The effect seems to vary per lora, possibly per combination.
3) It has been suggested that [lora block weight](https://github.com/hako-mikan/sd-webui-lora-block-weight) can help.
4) If all else fails, inpaint.

Here are samples of a simple prompt, two loras with negative te/unet values per lora of: (0,0) default, (1,0), (0,1), (1,1).
![MeguminMigurdiaCmp](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/MeguminMigurdiaCmp.jpg)

If you come across any useful insights on the phenomenon, do share.

## Settings
###Hide subprompt masks in prompt mode
In prompt mode, don't show the generated mask.

###Disable ImageEditor
Disable the mask editor (this is to fix an issue where CPU usage hits 100% in some browsers).

###Use old active check box
Use the old Active button (when using TabExtension).

### <a id="anima-penalty">Anima, Attention mode: penalty on the self attention between regions</a>
Forge Neo only. How strongly the regions are held apart while the layout is decided, from -2 to 0; the default is -0.6. The value is written into the picture's parameters.
- With the default, more people than asked for can appear, since a region does not know that somebody is standing next door. For people, use 0 (or -0.1 for up to four of them). With six or more even 0 can give one too many, where V-Gate is the better choice.
- Closer to 0, regions of different mood or background, night and day say, run into each other.

### <a id="anima-end">Anima, Attention mode: share of the steps in which the regions are held apart</a>
Forge Neo only. For how much of the steps, counted from the first, the regions are held apart, from 0 to 1; the default is 0.35. The value is written into the picture's parameters.
- After that nothing holds them apart any more and the model makes one picture of them, in which hair and clothes can take on features of the neighbours.
- Closer to 1 the features mix less, and the composition is bound more to the borders of the regions.

## How to Use via API
The following format is used when utilizing this extension via the API.

```
  "prompt": "green hair twintail BREAK red blouse BREAK blue skirt",
	"alwayson_scripts": {
		"Regional Prompter": {
			"args": [True,False,"Matrix","Vertical","Mask","Prompt","1,1,1","",False,False,False,"Attention",False,"0","0","0",""]
}}
```
Please refer to the table below for each setting in `args`. No. corresponds to the order. When the type is text, please enclose it with `""`. Modes 3-6 ignore submodes that do not correspond to the mode selected in mode 3. For the mask in 17., please specify the address of the image data. Absolute paths or relative paths from the web-ui root can be used. Please create the mask using the color specified in the mask item.

|  No.  |  setting  |choice| type  | default |
| ---- | ---- |---- |----| ----|
|  1  |  Active  |True, False|Bool|False| 
|  2  | debug   |True, False|Bool|False| 
|  3  | Mode  |Matrix, Mask, Prompt|Text| Matrix|
|  4  | Mode (Matrix)|Horizontal, Vertical, Columns, Rows, Random|Text|Columns
|  5  | Mode (Mask)| Mask |Text|Mask 
|  6  | Mode (Prompt)| Prompt, Prompt-Ex |Text|Prompt
|  7 |  Ratios||Text|1,1,1
|  8 |  Base Ratios  |  |Text| 0
|  9 |  Use Base  |True, False|Bool|False| 
|  10 | Use Common |True, False|Bool|False| 
|  11 | Use Neg-Common   |True, False|Bool| False| 
|  12 | Calcmode| Attention, Latent, V-Gate | Text  | Attention
|  13 | Not Change AND   |True, False|Bool|False| 
|  14 | LoRA Textencoder  ||Text|0|  
|  15 | LoRA U-Net   |  | Text  | 0
|  16 | Threshold   |  |Text| 0
|  17 | Mask   |  | Text | 
|  18 | LoRA stop step   |  | Text | 0
|  19 | LoRA Hires stop step   |  | Text | 0
|  20 | flip   |True, False| Bool | False
|  21 | NegPiP   |True, False| Bool | True
|  22 | V-Gate: apply (word:1.5) to the Values   |True, False| Bool | True
|  23 | V-Gate: own strength   | 0.8 - 3.0 | Number | 1.6
|  24 | V-Gate: cross strength   | -3.5 - 1.0 | Number | -1.2
|  25 | V-Gate: border   | exact_mask, voronoi_soft | Text | exact_mask
|  26 | Random: layout seed   | -1, 0 - 4294967295 | Number | -1
|  27 | Random: difference in size   | 0 - 1 | Number | 0.5
|  28 | Region Start (Forge Neo)   | 0 - 1 | Number | 0

The last ones can be left out.

### Example Settings
#### Matrix
```
  "prompt": "green hair twintail BREAK red blouse BREAK blue skirt",
	"alwayson_scripts": {
		"Regional Prompter": {
			"args": [True,False,"Matrix","Vertical","Mask","Prompt","1,1,1","",False,False,False,"Attention",False,"0","0","0",""]
}}
```
Result
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/asample1.png)  

#### Mask
```
   "prompt": "masterpiece,best quality 8k photo of BREAK (red:1.2) forest BREAK yellow chair BREAK blue dress girl",
	"alwayson_scripts": {
		"Regional Prompter": {
			"args":	[True,False,"Mask","Vertical","Mask","Prompt","1,1,1","",False,True,False,"Attention",False,"0","0","0","mask.png"]
```
Mask used
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/mask.png)  
Result
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/asample2.png)  

#### Prompt
```
 "prompt": "masterpiece,best quality 8k photo of BREAK a girl hair blouse skirt with bag BREAK (red:1.8) ,hair BREAK (green:1.5),blouse BREAK,(blue:1.7), skirt BREAK (yellow:1.7), bag",
	"alwayson_scripts": {
		"Regional Prompter": {
			"args":	[True,False,"Prompt","Vertical","Mask","Prompt-EX","1,1,1","",False,True,False,"Attention",False,"0","0","0.5,0.6,0.5",""]
}}
```
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/asample3.png)  


## Troubleshooting
### Input type (struct c10::Half) and bias type (float) should be the same
If you encounter above error while using LoRA with the MIDVRAM option or similar settings, please enable the **"Use LoHa or other"** option.

### IndexError: list index out of range
#### context = contexts[:,tll[i][0] * TOKENSCON:tll[i][1] * TOKENSCON,:]
#### fil = self.filters[a + b*areas]
This happens when the number of BREAKs doesn’t match the number of areas. If "use base" is checked, try unchecking it and see if that helps.  

## Acknowledgments
I thank [furusu](https://note.com/gcem156) for suggesting the Attention couple, [opparco](https://github.com/opparco) for suggesting the Latent couple, and [Symbiomatrix](https://github.com/Symbiomatrix) for helping to create the 2D generation code.



## Updates 2025.01.27.0100 (JST)  
- Fixed several bugs (related to Forge)  
- Added support for Latent Mode and region-specific LoRA in Forge (only basic LoRA has been tested so far).  
- いくつかのバグフィックス(Forge関連)
- ForgeにおいてLatentモード対応、領域別LoRA対応（基本的なLoRAしか試してません。）

### Updates
- モード名が変更になりました。`Horizontal` -> `columns`, `Vertical` -> `Rows`
(日本語で横に分割を英訳したSplit Horizontalは英語圏では逆の意味になるようです。水平線「で」分割するという意味になるそう)
- `,`,`;`を入れ替えるオプションを追加

- Split Mode name changed, `Horizontal` -> `columns`, `Vertical` -> `Rows`
- flip `,`,`;` option added

- add LoRA stop step
LoRAを適用するのをやめるstepを指定できます。10 step程度で停止することで浸食、ノイズ等の防止、生成速度の向上を期待できます。
You can specify the step at which to stop applying LoRA. By stopping around 10 steps, you can expect to prevent erosion and noise, and to improve generation speed.
(0に設定すると無効になります。0 is disable)

- support SDXL
- support web-ui 1.5

- add [guide for API users](#how-to-use-via-api)

- prompt mode improved
- プロンプトモードの動作が改善しました  
(The process has been adjusted to generate masks in three steps, and to recommence generation from the first stage./3ステップでマスクを生成し、そこから生成を1stepからやり直すよう修正しました)

- New feature : [regions by inpaint](#inpaint) (thanks [Symbiomatrix](https://github.com/Symbiomatrix))
- New feature : [regions by prompt](#divprompt) ([Tutorial](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/main/prompt_en.md)) 
- 新機能 : [インペイントによる領域指定](#inpaint) (thanks [Symbiomatrix](https://github.com/Symbiomatrix))
- 新機能 : [プロンプトによる領域指定](#divprompt) ([チュートリアル](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/main/prompt_ja.md))

## Updates
- New feature, "2D-Region"
- New generation method "Latent" added. Generation is slower, but LoRA can be separated to some extent.
- Supports over 75 tokens
- Common prompts can be set
- Setting parameters saved in PNG info
