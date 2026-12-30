import inspect
import os.path
import re
import time
from types import SimpleNamespace
from importlib import reload
import launch
from pprint import pprint
import gradio as gr
import numpy as np
from PIL import Image
import modules.ui
import modules # SBM Apparently, basedir only works when accessed directly.
from modules import paths, scripts, shared, extra_networks, prompt_parser, launch_utils
from modules.processing import Processed
from modules.script_callbacks import (on_ui_settings, CFGDenoisedParams, CFGDenoiserParams, on_cfg_denoised, on_cfg_denoiser)
import json  # Presets.
from json.decoder import JSONDecodeError
import scripts.attention as att
from scripts.attention import (TOKENS, hook_forwards, reset_pmasks, savepmasks)
import scripts.latent as lat
from scripts.latent import (denoised_callback_s, denoiser_callback_s, lora_namer, setuploras, unloadlorafowards, forge_linear_forward)
from scripts.negpip_engine import NegPiP, has_negative_words, model_kind
from scripts.rows import RowMap
from scripts import blocks
from scripts.region_start import RegionStart
from scripts.vgate import VGate, architecture, diffusion_model
from scripts.vgate import OWN as VGATE_OWN, CROSS as VGATE_CROSS, FIELD as VGATE_FIELD, FIELDS as VGATE_FIELDS
from scripts.lora_compat import regional_loras, deduplicate_loras, generation_cleanup, supports_region_patches
from scripts.regions import (MAXCOLREG, IDIM, KEYBRK, KEYBASE, KEYCOMM, KEYPROMPT, ALLKEYS, ALLALLKEYS,
                             create_canvas, draw_region, change_color,#detect_mask, detect_polygons,  
                             draw_image, save_mask, load_mask, changecs,
                             floatdef, inpaintmaskdealer, makeimgtmp, matrixdealer)
from io import BytesIO
import base64
from packaging import version
from functools import wraps

OPT_RP_DISABLE_IMAGE_EDITOR = "regional_prompter_disable_iamgeeditor"
disable_image_editor = getattr(shared.opts,"regprp_" + OPT_RP_DISABLE_IMAGE_EDITOR, False)

ANIMA_PENALTY = "anima_self_penalty"
ANIMA_PENALTY_INFO = "RP Anima Self Penalty"
ANIMA_END = "anima_region_end"
ANIMA_END_INFO = "RP Anima Region End"

USE_OLD_ACTIVE = "old_active_check"
use_old_active = getattr(shared.opts,"regprp_" + USE_OLD_ACTIVE, False)

forge = launch_utils.git_tag()[0:2] == "f2" or launch_utils.git_tag().split(" ")[0] == "neo"
neo = launch_utils.git_tag().split(" ")[0] == "neo"

# Forge Neo's architectures whose prompt goes through an LLM instead of CLIP. They
# do not cut the prompt into 75 token chunks, so there are no chunk boundaries for
# Attention mode to slice the conditioning at. Latent mode does not need any,
# since each region is a conditioning of its own.
LLM_TE_MODELS = ("ZImage", "Anima", "Krea2", "Lumina2", "Chroma", "QwenImage", "Flux2", "ErnieImage", "MOSSImage")
reforge = launch_utils.git_tag()[0:2] == "f1" or launch_utils.git_tag().split(" ")[0] == "classic"
print(f"Forge: {forge}, reForge: {reforge}")

KEYBRK_R = "RP_TEMP_REPLACE"
FLJSON = "regional_prompter_presets.json"
OPTAND = "disable convert 'AND' to 'BREAK'"
OPTUSEL = "Use LoHa or other"
OPTBREAK = "Use BREAK to change chunks"
OPTFLIP = "Flip prompts"
OPTCOUT = "Comment Out `#`"
OPTAHIRES = "Enabled only in Hires Fix"
OPTDHIRES = "Disabled in Hires Fix"

OPTIONLIST = [OPTAND,OPTUSEL,OPTBREAK,OPTFLIP,OPTCOUT,OPTAHIRES,OPTDHIRES,"debug", "debug2"]

# Modules.basedir points to extension's dir. script_path or scripts.basedir points to root.
PTPRESET = modules.scripts.basedir()
PTPRESETALT = os.path.join(paths.script_path, "scripts")

def lange(l):
    return range(len(l))

orig_batch_cond_uncond = shared.opts.batch_cond_uncond if hasattr(shared.opts,"batch_cond_uncond") else shared.batch_cond_uncond

PRESETSDEF =[
    ["Vertical-3", "Vertical",'1,1,1',"",False,False,False,"Attention",False,"0","0"],
    ["Horizontal-3", "Horizontal",'1,1,1',"",False,False,False,"Attention",False,"0","0"],
    ["Horizontal-7", "Horizontal",'1,1,1,1,1,1,1',"0.2",True,False,False,"Attention",False,"0","0"],
    ["Twod-2-1", "Horizontal",'1,2,3;1,1',"0.2",False,False,False,"Attention",False,"0","0"],
]

ATTNSCALE = 8 # Initial image compression in attention layers.

fhurl = lambda url, label: r"""<a href="{}">{}</a>""".format(url, label)
GUIDEURL = r"https://github.com/hako-mikan/sd-webui-regional-prompter"
MATRIXURL = GUIDEURL + r"#2d-region-assignment"
MASKURL = GUIDEURL + r"#mask-regions-aka-inpaint-experimental-function"
PROMPTURL = GUIDEURL + r"/blob/main/prompt_en.md"
PROMPTURL2 = GUIDEURL + r"/blob/main/prompt_ja.md"
VGATEURL = GUIDEURL + r"#v-gate"
NEGPIPURL = GUIDEURL + r"#negpip"

CALCMODES = ["Attention", "Latent", "V-Gate"]


def ui_tab(mode, submode, eladd):
    """Structures components for mode tab.
    
    Semi harcoded but it's clearer this way.
    """
    vret = None
    if mode == "Matrix":
        with gr.Row():
            mguide = gr.HTML(value = fhurl(MATRIXURL, "Matrix mode guide")) 
        with gr.Row():
            mmode = gr.Radio(label="Main Splitting", choices=submode, value="Columns", type="value", interactive=True,elem_id="RP_main_splitting" + eladd)
            ratios = gr.Textbox(label="Divide Ratio",lines=1,value="1,1",interactive=True,elem_id="RP_divide_ratio" + eladd,visible=True)
        with gr.Row():
            layout_seed = gr.Number(label="Random: layout seed (-1: follows the seed of the image)", value=-1, precision=0, interactive=True, elem_id="RP_layout_seed" + eladd)
            layout_variation = gr.Slider(label="Random: difference in size", minimum=0, maximum=1, step=0.05, value=blocks.VARIATION, interactive=True, elem_id="RP_layout_variation" + eladd)
            shuffle = gr.Button(value="Random: shuffle and keep", elem_id="RP_layout_shuffle" + eladd)
            follow = gr.Button(value="Random: new one for each seed", elem_id="RP_layout_follow" + eladd)
        with gr.Row():
            with gr.Column():
                with gr.Row():
                    twid = gr.Slider(label="Width", minimum=64, maximum=2048, value=512, step=8,elem_id="RP_matrix_width" + eladd)
                    thei = gr.Slider(label="Height", minimum=64, maximum=2048, value=512, step=8,elem_id="RP_matrix_height" + eladd)
                maketemp = gr.Button(value="visualize and make template")

                template = gr.Textbox(label="template",interactive=True,visible=True,elem_id="RP_matrix_template" + eladd)
                flipper = gr.Checkbox(label = 'flip "," and ";"', value = False,elem_id="RP_matrix_flip" + eladd)
                overlay = gr.Slider(label="Overlay Ratio", minimum=0, maximum=1, step=0.1, value=0.5,elem_id="RP_matrix_overlay" + eladd)

            with gr.Column():
                areasimg = gr.Image(type="pil", show_label  = False, height=256, width=256,source = "upload", interactive=True)
        # Need to add maketemp function based on base / common checks.
        vret = [mmode, ratios, maketemp, template, areasimg, flipper, thei, twid, overlay, layout_seed, layout_variation, shuffle, follow]
    elif mode == "Mask":
        with gr.Row():
            xguide = gr.HTML(value = fhurl(MASKURL, "Inpaint+ mode guide"))
        with gr.Row(): # Creep: Placeholder, should probably make this invisible.
            xmode = gr.Radio(label="Mask mode", choices=submode, value="Mask", type="value", interactive=True,elem_id="RP_mask_mode" + eladd)
        with gr.Row(): # CREEP: Css magic to make the canvas bigger? I think it's in style.css: #img2maskimg -> height.
            if IS_GRADIO_4:
                if disable_image_editor:
                    polymask = gr.Image(label = "Image",elem_id="polymask" + eladd,
                                source = "upload", mirror_webcam = False, type = "numpy")#.style(height=480)
                else:
                    polymask = gr.ImageEditor(elem_id="polymask" + eladd, image_mode = "RGB",canvas_size = (512,512),
                        source = "upload", mirror_webcam = False, type = "numpy", tool = "sketch",
                        brush = gr.Brush(colors=["#804040"], color_mode='fixed'))#.style(height=480)
            else:
                polymask = gr.Image(label = "Do not upload here until bugfix",elem_id="polymask" + eladd,
                                source = "upload", mirror_webcam = False, type = "numpy", tool = "sketch")#.style(height=480)
        with gr.Row():
            if IS_GRADIO_4:
                with gr.Column():
                    num = gr.Slider(label="Mask Paint", minimum=-1, maximum=MAXCOLREG, step=1, value=1,elem_id="RP_mask_region" + eladd)
                    canvas_width = gr.Slider(label="Inpaint+ Width", minimum=64, maximum=2048, value=512, step=8,elem_id="RP_mask_width" + eladd)
                    canvas_height = gr.Slider(label="Inpaint+ Height", minimum=64, maximum=2048, value=512, step=8,elem_id="RP_mask_height" + eladd)
                num.change(fn=change_color,inputs = [num], outputs = [polymask])
                canvas_width.change(fn=lambda x, y:gr.update(canvas_size = (x,y)),inputs = [canvas_width, canvas_height], outputs = [polymask])
                canvas_height.change(fn=lambda x, y:gr.update(canvas_size = (x,y)),inputs = [canvas_width, canvas_height], outputs = [polymask])
                showmask = uploadmask = None
                
                with gr.Column():
                    save_mask_btn = gr.Button(value="Save Mask")
                    mask_filename = gr.Textbox(label="Mask Filename",interactive=True,visible=True,elem_id="RP_Mask_Filename" + eladd)
                                
                def save_mask_btn_click(_mask, _filename):
                    save_mask(_mask, os.path.join(PTPRESET, _filename + ".png"))
                
                save_mask_btn.click(fn=save_mask_btn_click, inputs=[polymask, mask_filename])   
                
            else:           
                with gr.Column():
                    num = gr.Slider(label="Region", minimum=-1, maximum=MAXCOLREG, step=1, value=1,elem_id="RP_mask_region" + eladd)
                    canvas_width = gr.Slider(label="Inpaint+ Width", minimum=64, maximum=2048, value=512, step=8,elem_id="RP_mask_width" + eladd)
                    canvas_height = gr.Slider(label="Inpaint+ Height", minimum=64, maximum=2048, value=512, step=8,elem_id="RP_mask_height" + eladd)
                    btn = gr.Button(value = "Draw region + show mask")
                    # btn2 = gr.Button(value = "Display mask") # Not needed.
                    cbtn = gr.Button(value="Create mask area")
                with gr.Column():
                    showmask = gr.Image(label = "Mask", shape=(IDIM, IDIM))
                    # CONT: Awaiting fix for https://github.com/gradio-app/gradio/issues/4088.
                    uploadmask = gr.Image(label="Upload mask here cus gradio",source = "upload", type = "numpy")
                # btn.click(detect_polygons, inputs = [polymask,num], outputs = [polymask,num])
                btn.click(draw_region, inputs = [polymask, num], outputs = [polymask, num, showmask])
                # btn2.click(detect_mask, inputs = [polymask,num], outputs = [showmask])
                cbtn.click(fn=create_canvas, inputs=[canvas_height, canvas_width], outputs=[polymask])   
                uploadmask.upload(fn = draw_image, inputs = [uploadmask], outputs = [polymask, uploadmask, showmask])


            vret = [xmode, polymask, num, canvas_width, canvas_height, showmask, uploadmask]
        
    elif mode == "Prompt":
        with gr.Row():
            pguide = gr.HTML(value = fhurl(PROMPTURL, "Prompt mode guide"))
            pguide2 = gr.HTML(value = fhurl(PROMPTURL2, "Extended prompt guide (jp)"))
        with gr.Row():
            pmode = gr.Radio(label="Prompt mode", choices=submode, value="Prompt", type="value", interactive=True, elem_id="RP_prompt_mode" + eladd)
            threshold = gr.Textbox(label = "threshold", value = 0.4, interactive=True, elem_id="RP_prompt_threshold" + eladd)
        
        vret = [pmode, threshold]

    return vret
            
# modes, submodes. Order must be maintained so dict is inadequate. Must have submode for component consistency.
RPMODES = [
("Matrix", ("Columns","Rows","Random")),
("Mask", ("Mask",)),
("Prompt", ("Prompt", "Prompt-Ex")),
]
fgrprop = lambda x: {"label": x, "id": "t" + x, "elem_id": "RP_" + x}

def mode2tabs(mode):
    """Converts mode (in preset) to gradio tab + submodes.
    
    I dunno if it's possible to nest components or make them optional (probably not),
    so this is the best we can do.
    """
    vret = ["Nope"] + [None] * len(RPMODES)
    for (i,(k,v)) in enumerate(RPMODES):
        if mode in v:
            vret[0] = k
            vret[i + 1] = mode
    return vret
    
def pasted_tab(params):
    """The tab an infotext asks for, for the hidden text box that switches the tabs. Clicking
    a tab leaves that box alone, so the same name again would be no change and go unnoticed."""
    tab = params.get("RP Divide mode")
    return f"{tab} {time.time()}" if tab else None

def tabs2mode(tab, *submode):
    """Converts ui tab + submode list to a single value mode.
    
    Picks current submode based on tab, nothing clever. Submodes must be unique.
    """
    for (i,(k,_)) in enumerate(RPMODES):
        if tab == k:
            return submode[i]
    return "Nope"
    
def expand_components(l):
    """Converts json preset to component format.
    
    Assumes mode is the first value in list.
    """
    l = list(l) # Tuples cannot be altered.
    tabs = mode2tabs(l[0])
    return tabs + l[1:]

def compress_components(l):
    """Converts component values to preset format.
    
    Assumes tab + submodes are the first values in list.
    """
    l = list(l)
    mode = tabs2mode(*l[:len(RPMODES) + 1])
    return [mode] + l[len(RPMODES) + 1:]
    
class Script(modules.scripts.Script):
    def __init__(self,active = False,mode = "Matrix",calc = "Attention",h = 0, w =0, debug = False, debug2 = False, usebase = False, 
    usecom = False, usencom = False, batch = 1,lstop=0, lstop_hr=0, diff = None):
        self.active = active
        if mode == "Columns": mode = "Horizontal"
        if mode == "Rows": mode = "Vertical"
        self.mode = mode
        self.calc = calc
        self.h = h
        self.w = w
        self.debug = debug
        self.debug2 = debug2
        self.usebase = usebase
        self.usecom = usecom
        self.usencom = usencom
        self.batch_size = batch

        model = shared.sd_model
        self.is_sdxl = type(model).__name__ == "StableDiffusionXL" or getattr(model,'is_sdxl', False)
        self.is_sd2 = type(model).__name__ == "StableDiffusion2" or getattr(model,'is_sd2', False)
        self.is_sd1 = type(model).__name__ == "StableDiffusion" or getattr(model,'is_sd1', False)
        self.is_flux = type(model).__name__ == "Flux" or getattr(model,'is_flux', False)
        self.is_llm_te = type(model).__name__ in LLM_TE_MODELS
        # Attention mode on these takes a different route: the regions arrive as
        # separate conditionings rather than as chunks of one prompt, and they
        # are held apart inside the model's own attention. Prompt mode is left
        # out, it reads attention maps these do not produce in a usable shape.
        self.dit_kind = type(model).__name__
        self.dit_attn = (self.dit_kind in att.DIT_ATTENTION_MODELS
                         and "Att" in self.calc and "Pro" not in self.mode)
        
        self.aratios = []
        self.bratios = []
        self.divide = 0
        self.count = 0
        self.eq = True
        self.pn = True
        self.pn_s = True
        self.cshape = None
        self.ucshape = None
        self.only_r = False
        self.hr = False
        self.hr_scale = 0
        self.hr_w = 0
        self.hr_h = 0
        self.in_hr = False
        self.xsize = 0
        self.imgcount = 0
        self.hiresacts = [False, False]
        # for latent mode
        self.filters = []
        self.dit_maskcache = self.dit_textcache = self.dit_jointcache = None
        self.dit_animacache = None
        self.anima_penalty = anima_penalty()
        self.anima_end = anima_end()
        # for the Random division
        self.layouts = None
        self.ranbatch, self.ranshares = [], {} # the areas of every image of the batch
        self.layout_rows = None # the images the attention masks are for, where they differ
        self.layout_seed, self.layout_variation = 0, blocks.VARIATION
        self.start = RegionStart()
        self.lora_applied = False
        self.lstop = 2244096 if int(0 if lstop =="" else lstop) == 0 else int(lstop)
        self.lstop_hr = 2244096 if int(0 if lstop_hr =="" else lstop_hr) == 0 else int(lstop_hr)

        # for inpaintmask
        self.regmasks = None
        self.regbase = None
        #for prompt region
        self.pe = []
        self.step = 0

        self.need_hook = False
        
        #for Differential
        self.diff = diff
        self.rps = None

        #script communicator
        self.hooked = False
        self.condi = 0

        # kept across a reset, they hold the hooks they have to take back
        if not hasattr(self, "words"):
            self.words = NegPiP()     # (word:-1.0)
            self.vgate = VGate()
            self.rowmap = RowMap()    # which prompt the rows of a model call belong to
        self.negpip = None            # the NegPiP extension, where it is installed
        self.words_only = False       # NegPiP without any regions
        self.seps = None              # what the regions are cut at; the NegPiP extension reads it
        self.owner = None             # the processing all of this was set up for
        self.and_counts = None        # how many prompts AND makes of each
        self.tagged_prompts = None    # the prompts with the LoRA tags of every region
        self.pt = self.nt = []

        self.used_prompt = ""
        self.logprops = ["active","mode","usebase","usecom","usencom","batch_size","is_sdxl","h","w","aratios",
                        "divide","count","eq","pn","hr","pe","step","diff","used_prompt"]
        self.log = {}

    def logger(self):
        for prop in self.logprops:
            print(f"{prop} = {getattr(self,prop,None)}")
        for key in self.log.keys():
            print(f"{key} = {self.log[key]}")

    def title(self):
        return "Regional Prompter"

    def show(self, is_img2img):
        return modules.scripts.AlwaysVisible

    infotext_fields = None
    paste_field_names = []

    def after_component(self, component, **kwargs):
        """The size and the prompt of the page this panel is on, for the preview of Random."""
        for name in ("prompt", "width", "height"):
            if kwargs.get("elem_id") in (f"txt2img_{name}", f"img2img_{name}"):
                self.__dict__.setdefault("page", {})[name] = component

    def ui(self, is_img2img):
        filepath = os.path.join(PTPRESET, FLJSON)

        presets = []

        eladd = "i2i" if is_img2img else "t2i"

        presets = loadpresets(filepath)
        presets = LPRESET.update(presets)

        with InputAccordion(False, label=self.title()) as active:
            with gr.Row():
                if use_old_active:
                    active = gr.Checkbox(value=False, label="Active",interactive=True,elem_id="RP_active" + eladd)
                urlguide = gr.HTML(value = fhurl(GUIDEURL, "Usage guide"))
            with gr.Row():
                #smode = gr.Radio(label="Divide mode", choices=["Horizontal", "Vertical","Mask","Prompt","Prompt-Ex"], value="Horizontal",  type="value", interactive=True)
                calcmode = gr.Radio(label="Generation Mode", choices=CALCMODES, value="Attention",  type="value", interactive=True, elem_id="RP_generation_mode" + eladd,)
            with gr.Row(visible=True):
                # ratios = gr.Textbox(label="Divide Ratio",lines=1,value="1,1",interactive=True,elem_id="RP_divide_ratio",visible=True)
                baseratios = gr.Textbox(label="Base Ratio", lines=1,value="0.2",interactive=True,  elem_id="RP_base_ratio" + eladd, visible=True)
            with gr.Row():
                usebase = gr.Checkbox(value=False, label="Use base prompt",interactive=True, elem_id="RP_usebase" + eladd)
                usecom = gr.Checkbox(value=False, label="Use common prompt",interactive=True,elem_id="RP_usecommon" + eladd)
                usencom = gr.Checkbox(value=False, label="Use common negative prompt",interactive=True,elem_id="RP_usecommon_negative" + eladd)
            
            with gr.Row():
                enable_negpip = gr.Checkbox(value=True, label="NegPiP: draw less of (word:-1.0), in its own region",interactive=True, elem_id="RP_negpip" + eladd)
            with gr.Row(visible=neo):
                region_start = gr.Slider(label="Region Start: share of the steps in which each region is drawn as a picture of its own (0: off)",
                                         minimum=0, maximum=1, step=0.05, value=0, interactive=True, elem_id="RP_region_start" + eladd)
            with gr.Accordion("V-Gate settings",open = False, elem_id="RP_vgate" + eladd):
                gr.HTML(value = fhurl(VGATEURL, "V-Gate guide"))
                with gr.Row():
                    vgate_own = gr.Slider(label="Own strength", minimum=0.8, maximum=3.0, step=0.05, value=VGATE_OWN, interactive=True, elem_id="RP_vgate_own" + eladd)
                    vgate_cross = gr.Slider(label="Cross strength", minimum=-3.5, maximum=1.0, step=0.05, value=VGATE_CROSS, interactive=True, elem_id="RP_vgate_cross" + eladd)
                with gr.Row():
                    vgate_field = gr.Dropdown(label="Border of the regions", choices=VGATE_FIELDS, value=VGATE_FIELD, interactive=True, elem_id="RP_vgate_field" + eladd)
                    vgate_emphasis = gr.Checkbox(value=True, label="Apply (word:1.5) to the Values as well",interactive=True, elem_id="RP_vgate_emphasis" + eladd)

            # Tabbed modes.
            with gr.Tabs(elem_id="RP_mode" + eladd) as tabs:
                rp_selected_tab = gr.State("Matrix") # State component to document current tab for gen.
                # ltabs = []
                ltabp = []
                for (i, (md,smd)) in enumerate(RPMODES):
                    with gr.TabItem(**fgrprop(md)) as tab: # Tabs with a formatted id.
                        # ltabs.append(tab)
                        ltabp.append(ui_tab(md, smd, eladd))
                    # Tab switch tags state component.
                    tab.select(fn = lambda tabnum = i: RPMODES[tabnum][0], inputs=[], outputs=[rp_selected_tab])

            # Hardcode expansion back to components for any specific events.
            (mmode, ratios, maketemp, template, areasimg, flipper, thei, twid, overlay, layout_seed, layout_variation, shuffle, follow) = ltabp[0]
            (xmode, polymask, num, canvas_width, canvas_height, showmask, uploadmask) = ltabp[1]
            (pmode, threshold) = ltabp[2]
            
            with gr.Accordion("Presets",open = False):
                with gr.Row():
                    availablepresets = gr.Dropdown(label="Presets", choices=presets, type="index")
                    applypresets = gr.Button(value="Apply Presets",variant='primary',elem_id="RP_applysetting" + eladd)
                with gr.Row():
                    presetname = gr.Textbox(label="Preset Name",lines=1,value="",interactive=True,elem_id="RP_preset_name" + eladd,visible=True)
                    savesets = gr.Button(value="Save to Presets",variant='primary',elem_id="RP_savesetting" + eladd)
            with gr.Row():
                lstop = gr.Textbox(label="LoRA stop step",value="0",interactive=True,elem_id="RP_ne_tenc_ratio" + eladd,visible=True)
                lstop_hr = gr.Textbox(label="LoRA Hires stop step",value="0",interactive=True,elem_id="RP_ne_unet_ratio" + eladd,visible=True)
                lnter = gr.Textbox(label="LoRA in negative textencoder",value="0",interactive=True,elem_id="RP_ne_tenc_ratio_negative" + eladd,visible=True)
                lnur = gr.Textbox(label="LoRA in negative U-net",value="0",interactive=True,elem_id="RP_ne_unet_ratio_negative" + eladd,visible=True)
            with gr.Row():
                options = gr.CheckboxGroup(value=[], label="Options",choices=OPTIONLIST, interactive=True, elem_id="RP_options" + eladd)
                options_text = gr.Textbox(visible=False, value = "")
            mode = gr.Textbox(value = "Matrix",visible = False, elem_id="RP_divide_mode" + eladd)

            dummy_img = gr.Image(type="pil", show_label  = False, height=256, width=256,source = "upload", interactive=True, visible = False)

            dummy_false = gr.Checkbox(value=False, visible=False)

            areasimg.upload(fn=lambda x: x,inputs=[areasimg],outputs = [dummy_img])
            areasimg.clear(fn=lambda : None,outputs = [dummy_img])

            def changetabs(mode):
                modes = ["Matrix", "Mask", "Prompt"]
                mode = mode.split(" ")[0] if mode else "" # see pasted_tab
                if mode not in modes: mode = "Matrix"
                return getattr(gr.Tabs, "update", gr.update)(selected="t"+mode), mode # gone since Gradio 4
            
            def options_dealer(options_text):
                if options_text == "No Options":
                    return []
                else:
                    return [y for y in options_text.split(",")]

            mode.change(fn = changetabs,inputs=[mode],outputs=[tabs, rp_selected_tab])
            options_text.change(fn=options_dealer, inputs=[options_text], outputs=[options])
            settings = [rp_selected_tab, mmode, xmode, pmode, ratios, baseratios, usebase, usecom, usencom, calcmode, options, lnter, lnur, threshold, polymask, lstop, lstop_hr, flipper,
                        enable_negpip, vgate_emphasis, vgate_own, vgate_cross, vgate_field, layout_seed, layout_variation, region_start]
        
        self.infotext_fields = [
                (active, "RP Active"),
                (mode, pasted_tab),
                (mmode, "RP Matrix submode"),
                (xmode, "RP Mask submode"),
                (pmode, "RP Prompt submode"),
                (calcmode, "RP Calc Mode"),
                (ratios, "RP Ratios"),
                (baseratios, "RP Base Ratios"),
                (usebase, "RP Use Base"),
                (usecom, "RP Use Common"),
                (usencom, "RP Use Ncommon"),
                (options_text,"RP Options"),
                (lnter,"RP LoRA Neg Te Ratios"),
                (lnur,"RP LoRA Neg U Ratios"),
                (threshold,"RP threshold"),
                (lstop,"RP LoRA Stop Step"),
                (lstop_hr,"RP LoRA Hires Stop Step"),
                (flipper, "RP Flip"),
                (enable_negpip, "RP NegPiP"),
                (vgate_emphasis, "RP V-Gate Emphasis"),
                (vgate_own, "RP V-Gate Own"),
                (vgate_cross, "RP V-Gate Cross"),
                (vgate_field, "RP V-Gate Field"),
                (layout_seed, "RP Layout Seed"),
                (layout_variation, "RP Layout Variation"),
                (region_start, "RP Region Start"),
        ]

        for _,name in self.infotext_fields:
            self.paste_field_names.append(name)

        def setpreset(select, *settings):
            """Load preset from list.
            
            SBM: The only way I know how to get the old values in gradio,
            is to pass them all as input.
            Tab mode converts ui to single value.
            """
            # Need to swap all masked images to the source,
            # getting "valueerror: cannot process this value as image".
            # Gradio bug in components.postprocess, most likely.
            settings = [s["image"] if (isinstance(s,dict) and "image" in s) else s for s in settings]
            presets = loadpresets(filepath)
            if select is None or not 0 <= select < len(presets):
                return settings + [gr.update()]
            preset = presets[select]
            preset = loadblob(preset)
            # what the preset does not know, such as a setting newer than it, stays None
            preset = [(k, fmt, preset.get(k, vdef)) for (k,fmt,vdef) in PRESET_KEYS]
            preset = [None if value is None and k != "polymask" else fmt(value) for (k,fmt,value) in preset]
            preset = preset[1:] # Remove name.
            preset[0] = {"Vertical": "Rows", "Horizontal": "Columns"}.get(preset[0], preset[0]) # names of old presets
            preset = expand_components(preset)
            # Change nulls to original value.
            preset = [settings[i] if p is None else p for (i,p) in enumerate(preset)]
            # return [gr.update(value = pr) for pr in preset] # SBM Why update? Shouldn't regular return do the job? 
            return preset + [changetabs(preset[0])[0]]

        def visualize(ratios, mmode, usecom, usebase, flipper, thei, twid, options, image, overlay, seed, variation, height, width, prompt):
            if mmode != "Random":
                return makeimgtmp(ratios, mmode, usecom, usebase, flipper, thei, twid, options, image, overlay)
            picture, text, _ = blocks.preview(ratios, usecom, usebase, options, seed, variation, height, width, prompt, image, overlay)
            return picture, gr.update(value = text)

        def shuffled(ratios, mmode, *args):
            picture, text, seed = blocks.preview(ratios, *args[:2], args[5], None, *args[9:13], args[6], args[7])
            return picture, gr.update(value = text), seed

        # the sliders of this tab stand in where the page has not been seen
        page = getattr(self, "page", {})
        shape = [ratios,mmode,usecom,usebase,flipper,thei,twid,options,dummy_img,overlay,layout_seed,layout_variation,
                 page.get("height", thei),page.get("width", twid),page.get("prompt", template)]
        maketemp.click(fn=visualize, inputs=shape, outputs = [areasimg,template])
        shuffle.click(fn=shuffled, inputs=shape, outputs=[areasimg,template,layout_seed])
        follow.click(fn=lambda: -1, inputs=[], outputs=[layout_seed])
        applypresets.click(fn=setpreset, inputs = [availablepresets, *settings], outputs=[*settings, tabs])
        savesets.click(fn=savepresets, inputs = [presetname,*settings],outputs=availablepresets)
        
        return [active, dummy_false, rp_selected_tab, mmode, xmode, pmode, ratios, baseratios,
                usebase, usecom, usencom, calcmode, options, lnter, lnur, threshold, polymask, lstop, lstop_hr, flipper,
                enable_negpip, vgate_emphasis, vgate_own, vgate_cross, vgate_field, layout_seed, layout_variation, region_start]

    def process(self, p, active, a_debug , rp_selected_tab, mmode, xmode, pmode, aratios, bratios,
                usebase, usecom, usencom, calcmode, options, lnter, lnur, threshold, polymask, lstop, lstop_hr, flipper,
                enable_negpip = True, vgate_emphasis = True, vgate_own = VGATE_OWN, vgate_cross = VGATE_CROSS, vgate_field = VGATE_FIELD,
                layout_seed = -1, layout_variation = blocks.VARIATION, region_start = 0):
        cleanup = getattr(self, "_rp_cleanup", None)
        if cleanup is not None:
            cleanup()
        
        if type(options) is bool:
            options = ["disable convert 'AND' to 'BREAK'"] if options else []
        elif type(options) is str:
            options = options.split(",")

        if a_debug == True:
            options.append("debug")

        options = [item for item in options if item in OPTIONLIST]

        debug = "debug" in options
        debug2 = "debug2" in options
        flip_prompt = OPTFLIP in options
        self.slowlora = OPTUSEL in options

        if type(polymask) == str and polymask.strip():
            image = None
            try:
                image = Image.open(polymask)
            except:
                if polymask.startswith("data:image/"):
                    polymask = polymask.split(";", maxsplit=1)[1].split(",", maxsplit=1)[1]
                try:
                    image = Image.open(BytesIO(base64.b64decode(polymask)))
                except:
                    print("Error: The mask image is either not a valid path or not a valid base64 encoded image.")
            if image is not None:
                polymask,_,_ = draw_image(np.array(image.convert('RGB')))
                
        elif isinstance(polymask, dict):
            if IS_GRADIO_4:
                composite = polymask.get("composite", None)
                if composite is not None and isinstance(composite, np.ndarray) and not np.any(composite):  # すべて0なら False
                    polymask = (polymask.get("layers", None) or [composite])[0]  # compositeが全ゼロ → layers を使う
                else:
                    polymask = composite  # composite に値がある → composite を使う
            else:
                polymask = polymask.get("image", None)

            polymask, _, _ = draw_image(polymask)

        if rp_selected_tab == "Nope": rp_selected_tab = "Matrix"

        if debug: pprint([active, debug, rp_selected_tab, mmode, xmode, pmode, aratios, bratios,
                usebase, usecom, usencom, calcmode, options, lnter, lnur, threshold, polymask, lstop, lstop_hr, flipper])

        tprompt = p.prompt[0] if type(p.prompt) == list else p.prompt

        if hasattr(p,"rps_diff"):
            if p.rps_diff:
                active = True
                mmode = "Prompt"
                xmode = "Prompt-Ex"
                diff = p.rps_diff
                if hasattr(p, "all_prompts_rps"):
                    p.all_prompts = p.all_prompts_rps
                if hasattr(p,"threshold"):
                    if p.threshold is not None:threshold = str(p.threshold)
        else:
            diff = False

        if not active:
            return unloader(self,p)

        words = enable_negpip and any(has_negative_words(text) for text in p.all_prompts + p.all_negative_prompts + hires_prompts(p))
        regions = any(key in tprompt for key in ALLALLKEYS)
        if diff and calcmode == "V-Gate": calcmode = "Attention" # it works on the masks of Prompt mode
        if calcmode != "V-Gate" and not diff and "Pro" in tabs2mode(rp_selected_tab, mmode, xmode, pmode) + ("Prompt" if KEYPROMPT in tprompt else ""):
            # Prompt mode reads the attention maps of a U-Net. V-Gate has a way of its
            # own to do that, which the DiT models can use as well
            if regions and type(p.sd_model).__name__ in LLM_TE_MODELS and architecture(p.sd_model, forge):
                print("Regional Prompter: Prompt mode runs through V-Gate on this model")
                calcmode = "V-Gate"
        if calcmode == "V-Gate" and architecture(p.sd_model, forge) is None:
            print("Regional Prompter: V-Gate does not support this model, using Attention mode instead")
            calcmode = "Attention"

        if not regions:
            weighted = calcmode == "V-Gate" and enable_negpip and vgate_emphasis and re.search(r":\s*-?[\d.]+\s*\)", tprompt)
            if not words and not weighted:
                return unloader(self,p)
            if calcmode != "V-Gate":
                return negpip_only(self, p, options)

        p.extra_generation_params.update({
            "RP Active":active,
            "RP Divide mode": rp_selected_tab,
            "RP Matrix submode": mmode,
            "RP Mask submode": xmode,
            "RP Prompt submode": pmode,
            "RP Calc Mode":calcmode,
            "RP Ratios": aratios,
            "RP Base Ratios": bratios,
            "RP Use Base":usebase,
            "RP Use Common":usecom,
            "RP Use Ncommon": usencom,
            "RP Options" : ",".join(options) if options else "No Options",
            "RP LoRA Neg Te Ratios": lnter,
            "RP LoRA Neg U Ratios": lnur,
            "RP threshold": threshold,
            "RP LoRA Stop Step":lstop,
            "RP LoRA Hires Stop Step":lstop_hr,
            "RP Flip": flipper,
            "RP NegPiP": bool(enable_negpip),
        })
        if calcmode == "V-Gate":
            p.extra_generation_params.update({
                "RP V-Gate Emphasis": bool(vgate_emphasis),
                "RP V-Gate Own": vgate_own,
                "RP V-Gate Cross": vgate_cross,
                "RP V-Gate Field": vgate_field,
            })

        savepresets("lastrun",rp_selected_tab, mmode, xmode, pmode, aratios,bratios,
                     usebase, usecom, usencom, calcmode, options, lnter, lnur, threshold, polymask,lstop, lstop_hr, flipper,
                     enable_negpip, vgate_emphasis, vgate_own, vgate_cross, vgate_field, layout_seed, layout_variation, region_start)

        if flipper:aratios = changecs(aratios)

        self.__init__(active, tabs2mode(rp_selected_tab, mmode, xmode, pmode) ,calcmode ,p.height, p.width, debug, debug2,
        usebase, usecom, usencom, p.batch_size, lstop, lstop_hr, diff = diff)

        if self.dit_attn and self.dit_kind == "Anima":
            p.extra_generation_params[ANIMA_PENALTY_INFO] = self.anima_penalty
            p.extra_generation_params[ANIMA_END_INFO] = self.anima_end

        if "Ran" in self.mode:
            self.layouts = blocks.Layouts(p, layout_seed)
            self.layout_seed, self.layout_variation = self.layouts.of_image(0), layout_variation
            p.extra_generation_params["RP Layout Seed"] = self.layout_seed
            p.extra_generation_params["RP Layout Variation"] = layout_variation

        if neo: # 0 as well, for pasting it to switch it off
            p.extra_generation_params["RP Region Start"] = region_start if self.start.begin(
                p, region_start, flip = flip_prompt, keep_break = OPTBREAK in options,
                keep_and = OPTAND in options and "Att" in calcmode and not self.dit_attn,
                clean = remove_comments if OPTCOUT in options else None) else 0

        self.owner = p
        if enable_negpip: pause_negpip_extension(self, p)
        self.all_prompts = p.all_prompts.copy()
        self._rp_batch_cond_uncond = shared.opts.batch_cond_uncond if hasattr(shared.opts, "batch_cond_uncond") else shared.batch_cond_uncond
        generation_cleanup(self, p, unloader)
        self.all_negative_prompts = p.all_negative_prompts.copy()
        self.optbreak = OPTBREAK in options
        self.hiresacts = [OPTAHIRES in options, OPTDHIRES in options]

        # SBM ddim / plms detection.
        self.isvanilla = p.sampler_name in ["DDIM", "PLMS", "UniPC"]
        if forge or reforge:
            self.isvanilla = not self.isvanilla

        if self.h % ATTNSCALE != 0 or self.w % ATTNSCALE != 0:
            # Testing shows a round down occurs in model.
            print("Warning: Nonstandard height / width.")
            self.h = self.h - self.h % ATTNSCALE
            self.w = self.w - self.w % ATTNSCALE

        if hasattr(p,"enable_hr"): # Img2img doesn't have it.
            self.hr = p.enable_hr
            self.hr_w = (p.hr_resize_x if p.hr_resize_x > p.width else p.width * p.hr_scale)
            self.hr_h = (p.hr_resize_y if p.hr_resize_y > p.height else p.height * p.hr_scale)
            if self.hr_h % ATTNSCALE != 0 or self.hr_w % ATTNSCALE != 0:
                # Testing shows a round down occurs in model.
                print("Warning: Nonstandard height / width for ulscaled size")
                self.hr_h = self.hr_h - self.hr_h % ATTNSCALE
                self.hr_w = self.hr_w - self.hr_w % ATTNSCALE
    
        loraverchekcer(self)                                                  #check web-ui version

        if calcmode == "V-Gate":
            if KEYPROMPT in p.prompt and "Pro" not in self.mode: self.mode = "Prompt"
            if OPTCOUT in options: commentouter(p)
            return vgate_begin(self, p, SimpleNamespace(
                ratios = aratios, base = bratios, threshold = str(threshold), mask = polymask, flip = flip_prompt, forge = forge,
                negpip = bool(enable_negpip), emphasis = bool(vgate_emphasis), own = float(vgate_own), cross = float(vgate_cross), field = vgate_field))

        # AND joins the regions in Latent mode and on the DiT models. In Attention mode
        # it can stay what it is, composable diffusion, with all regions in every part
        keep_and = OPTAND in options and "La" not in calcmode and not self.dit_attn
        if OPTAND not in options or self.dit_attn: allchanger(p, "AND", KEYBRK)                         #Change AND to BREAK
        if keep_and: split_and(self, p)
        if any(x in self.mode for x in ["Ver","Hor"]) and not self.optbreak:
            keyconverter(aratios, self.mode, usecom, usebase, p) #convert BREAKs to ADDROMM/ADDCOL/ADDROW
        bckeydealer(self, p)                                                      #detect COMM/BASE keys
        keycounter(self, p)                                                       #count keys and set to self.divide
            
        if "Pro" not in self.mode: # skip region assign in prompt mode
            ##### region mode
            if "Mask" in self.mode:
                keyreplacer(self, p) #change all keys to BREAK
                inpaintmaskdealer(self, p, bratios, usebase, polymask)

            elif any(x in self.mode for x in ["Ver","Hor","Ran"]):
                matrixdealer(self, p, aratios, bratios, self.mode)
                if self.layouts:
                    self.layouts.source = SimpleNamespace(prompt=p.prompt, width=p.width, height=p.height), aratios, bratios
    
            ##### calcmode 
            if "Att" in calcmode:
                hook_forwards(self, p)
                if hasattr(shared.opts,"batch_cond_uncond"):
                    shared.opts.batch_cond_uncond = self._rp_batch_cond_uncond
                else:                    
                    shared.batch_cond_uncond = self._rp_batch_cond_uncond
                unloadlorafowards(self)
                denoiserdealer(self, True)
            else:
                hook_forwards(self, p, remove = True)
                # SBM It is vital to use local activation because callback registration is permanent,
                # and there are multiple script instances (txt2img / img2img). 

        elif "Pro" in self.mode: #Prompt mode use both calcmode
            self.ex = "Ex" in self.mode
            if not usebase : bratios = "0"
            hook_forwards(self, p)
            if "La" in self.calc: lat.setup_blending(self)
            denoiserdealer(self, False)

        if OPTCOUT in options: commentouter(p)
        neighbor(self,p)                                                    #detect other extention
        if self.optbreak: allchanger(p,KEYBRK,KEYBRK_R)
        keyreplacer(self, p)                                                      #replace all keys to BREAK
        blankdealer(self, p)                                               #add "_" if prompt of last region is blank
        commondealer(p, self.usecom, self.usencom, flip_prompt)          #add commom prompt to all region
        by_and = "La" in self.calc or self.dit_attn
        if by_and: allchanger(p, KEYBRK,"AND")      #replace BREAK to AND in Latent mode, and for the DiT models whose prompt is not chunked
        if self.is_llm_te: # the negative prompt is a single one there, and an LLM would read the AND
            p.all_negative_prompts = [re.sub(r"\s*\bAND\b\s*", ", ", text) for text in p.all_negative_prompts]
        self.region_lora = regional_loras(p.all_prompts, "AND" if by_and else KEYBRK)
        if forge and self.is_llm_te and self.region_lora:
            unsupported_loras(self, p, "regional LoRAs are not supported for this model. "
                              "Put the same global LoRA in every region (or use ADDCOMM).")
        if "La" in self.calc and "Pro" not in self.mode:
            # Stop-step controls still need region switching on the U-Net models.
            self.region_lora = self.region_lora or (not self.is_llm_te and any(int(value or 0) for value in (lstop, lstop_hr)))
            if forge and self.region_lora and not supports_region_patches(p.sd_model):
                unsupported_loras(self, p, "this Forge backend's patch format does not support "
                                  "regional LoRA switching or LoRA stop steps. Global LoRAs work with ADDCOMM "
                                  "in Attention and Latent modes.")
            setuploras(self)

        # ADDCOMM writes the LoRAs of the common prompt into every region, and the
        # web-uis add up what they find more than once. The strength of each region is
        # set by lora_namer in Latent mode, which has to see all of the tags
        self.tagged_prompts = p.all_prompts.copy()
        if "La" not in self.calc or not self.region_lora:
            p.all_prompts = [deduplicate_loras(prompt) for prompt in p.all_prompts]
        elif not forge and not reforge:
            p.all_prompts = [deduplicate_loras(prompt, by_name = True) for prompt in p.all_prompts]

        if words:                                                                 #take (word:-1) out of the prompts
            kind = model_kind(p.sd_model, forge)
            if kind:
                p.all_prompts, p.all_negative_prompts = self.words.collect(
                    kind, p.all_prompts, p.all_negative_prompts, "AND" if by_and else KEYBRK, not by_and, self.and_counts)

        if tokendealer(self, p): return unloader(self,p)          #count tokens and calcrate target tokens
        join_and(self, p)
        allchanger(p,KEYBRK_R,KEYBRK)
        thresholddealer(self, p, threshold)                          #set threshold
        
        bratioprompt(self, bratios)
        if not self.diff: hrdealer(p)

        print(f"Regional Prompter Active, Pos tokens : {self.ppt}, Neg tokens : {self.pnt}")
        self.used_prompt = p.all_prompts[0]

        if debug : debugall(self)

    def before_process_batch(self, p, *args, **kwargs):
        if self.active:
            batch = batch_slice(p, kwargs.get("batch_number", p.iteration))
            self.current_prompts = self.tagged_prompts[batch] if self.tagged_prompts else kwargs["prompts"].copy()
            p.disable_extra_networks = False

    def process_before_every_sampling(self, p, *args, **kwargs):
        if self.active and forge and self.need_hook:
            hook_forwards(self, p)
        hook_extras(self, p)
        if self.active and self.start.prompts:
            lat.hook_neo_cond_batch(self)

    def before_hr(self, p, active, _, rp_selected_tab, mmode, xmode, pmode, aratios, bratios,
                      usebase, usecom, usencom, calcmode,nchangeand, lnter, lnur, threshold, polymask,lstop, lstop_hr, flipper, *args):
        if self.active or self.words_only:
            self.in_hr = self.words.hires = True
        if self.active:
            if "La" in self.calc:
                lora_namer(self, p, lnter, lnur)
                self.log["before_hr"] = "passed"
                try:
                    import lora
                    self.log["before_hr_loralist"] = [x.name for x in lora.loaded_loras]
                except:
                    pass

    def process_batch(self, p, active, _, rp_selected_tab, mmode, xmode, pmode, aratios, bratios,
                      usebase, usecom, usencom, calcmode,nchangeand, lnter, lnur, threshold, polymask,lstop, lstop_hr,flipper,*args,**kwargs):
        # print(kwargs["prompts"])

        if self.active or self.words_only:
            resetpcache(p)
            self.in_hr = False
            self.xsize = 0
            if self.layouts and "Ran" in self.mode: next_layout(self, p, p.iteration)
            prepare_extras(self, p)

        if self.words_only:
            restore_prompts(self, p)

        if self.active:
            # SBM Before_process_batch was added in feb-mar, adding fallback.
            if not hasattr(self,"current_prompts"):
                self.current_prompts = kwargs["prompts"].copy()

            if self.debug : print(self.current_prompts)

            restore_prompts(self, p)
            if "Pro" in self.mode and self.calc != "V-Gate":
                reset_pmasks(self)
            if "La" in self.calc:
                lora_namer(self, p, lnter, lnur)
                try:
                    import lora
                    self.log["loralist"] = [x.name for x in lora.loaded_loras]
                except:
                    pass

                if self.lora_applied: # SBM Don't override orig twice on batch calls.
                    pass
                else:
                    denoiserdealer(self, False)
                    self.lora_applied = True
                #escape reload loras in hires-fix

    def postprocess(self, p, processed, *args):
        if self.active and self.layouts and "RP Layout Seed" in p.extra_generation_params:
            p.extra_generation_params["RP Layout Seed"] = self.layouts.of_image(0) # params.txt is about the first image
        if self.active and not getattr(shared.cmd_opts,"no_prompt_history", False): 
            with open(os.path.join(paths.data_path, "params.txt"), "w", encoding="utf8") as file:
                processedx = Processed(p, [], p.seed, "")
                file.write(processedx.infotext(p, 0))
        
        if "Pro" in self.mode and self.calc != "V-Gate" and not fseti("hidepmask"):
            savepmasks(self, processed)

        if self.debug or self.debug2 : self.logger()

        unloader(self, p)

    def denoiser_callback(self, params: CFGDenoiserParams):
        denoiser_callback_s(self, params)

    def denoised_callback(self, params):
        denoised_callback_s(self, params)
        
    def hr_returner(self):
        #0: enabled only hires, 1: disabled in hires
        if self.start.busy: # a region that is a picture of its own has no regions
            return True
        #print(self.in_hr,self.hiresacts,self.hiresacts[1] if self.in_hr else self.hiresacts[0])
        if self.in_hr:
            return self.hiresacts[1]
        else:
            return self.hiresacts[0]

def unsupported_loras(self, p, message):
    unloader(self, p)
    p.extra_generation_params["RP Active"] = False
    p.extra_generation_params["RP LoRA Error"] = message
    if hasattr(p, "comment"):
        p.comment("Regional Prompter: " + message)
    raise ValueError("Regional Prompter: " + message)


def unloader(self,p):
    # Disarm the close fallback on a normal postprocess or an early return.
    cleanup = getattr(self, "_rp_cleanup", None)
    if cleanup is not None:
        return cleanup()
    resume_negpip_extension(self)
    try:
        self.vgate.unload()
        self.words.unload()
        self.rowmap.clear()
        self._extra_root = None
        if self.hooked or lat.nactive:
            hook_forwards(self, p, remove=True)
    finally:
        try:
            unloadlorafowards(self)
        finally:
            saved_batch = self.__dict__.pop("_rp_batch_cond_uncond", None)
            self.__init__()
            if saved_batch is not None:
                if hasattr(shared.opts,"batch_cond_uncond"):
                    shared.opts.batch_cond_uncond = saved_batch
                else:
                    shared.batch_cond_uncond = saved_batch


############################################################
##### NegPiP and V-Gate

def next_layout(self, p, number):
    """Random divides every image anew. The infotexts of a batch are written at its end,
    and the web-uis take the one for the image out of a list."""
    seeds = self.layouts.of_batch(number)
    p.extra_generation_params["RP Layout Seed"] = seeds if len(seeds) > 1 else seeds[0]
    blocks.lay_out_batch(self, seeds)
    self.filters, self.filtershw = [], None
    self.dit_maskcache = self.dit_jointcache = self.dit_animacache = None

def batch_slice(p, number):
    return slice(number * p.batch_size, (number + 1) * p.batch_size)

def hires_prompts(p):
    if not getattr(p, "enable_hr", False):
        return []
    return list(getattr(p, "all_hr_prompts", None) or []) + list(getattr(p, "all_hr_negative_prompts", None) or [])

def restore_prompts(self, p):
    """The infotext is to show what the user wrote. By now the web-ui has taken its copy
    of the rewritten prompts."""
    batch = batch_slice(p, p.iteration)
    p.all_prompts[batch] = self.all_prompts[batch]
    p.all_negative_prompts[batch] = self.all_negative_prompts[batch]

def set_hires_prompts(p, positives, negatives):
    if getattr(p, "enable_hr", False):
        p.all_hr_prompts, p.all_hr_negative_prompts = list(positives), list(negatives)

def begin_without_regions(self, p, active):
    """What V-Gate and NegPiP on its own need of the state that regions set up."""
    self.active = active
    self.batch_size = p.batch_size
    self.all_prompts, self.all_negative_prompts = p.all_prompts.copy(), p.all_negative_prompts.copy()
    if not hasattr(self, "_rp_batch_cond_uncond"):
        self._rp_batch_cond_uncond = shared.opts.batch_cond_uncond if hasattr(shared.opts, "batch_cond_uncond") else shared.batch_cond_uncond
    if getattr(self, "_rp_cleanup", None) is None:
        generation_cleanup(self, p, unloader)
    denoiserdealer(self, True)

def negpip_extensions(p):
    runner = getattr(p, "scripts", None)
    return [script for script in getattr(runner, "alwayson_scripts", None) or []
            if os.path.basename(getattr(script, "filename", None) or "") == "negpip.py"]

def pause_negpip_extension(self, p):
    """NegPiP is done here, so the extension of that name has to stay out of this
    generation. Two of them would take the same word away twice, or take out each
    other's hooks.

    Its checkbox is left alone. The extension ignores it while its panel is hidden, and
    ADetailer hands a copy of it to the pass over the faces, which Regional Prompter has
    no part in and where the extension still has to do the work. So its process_batch is
    skipped instead, for this processing only."""
    resume_negpip_extension(self)
    if model_kind(p.sd_model, forge) is None:
        return # the words are left in the prompt here, so it may try

    for script in negpip_extensions(p):
        def process_batch(current, *args, _script = script, _original = script.process_batch, **kwargs):
            if current is not p:
                return _original(current, *args, **kwargs)
            # what an earlier generation left behind goes as well
            _script.postprocess(current, None)
            _script.active = False
            _script.conds = _script.unconds = None

        self._paused_negpip.append((script, process_batch))
        script.process_batch = process_batch

def resume_negpip_extension(self):
    for script, installed in getattr(self, "_paused_negpip", []):
        if script.__dict__.get("process_batch") is installed:
            del script.process_batch
    self._paused_negpip = []

def negpip_only(self, p, options):
    """The prompt has no regions but words to take away from the whole picture."""
    unloader(self, p)
    kind = model_kind(p.sd_model, forge)
    if kind is None:
        print("Regional Prompter: NegPiP does not support this model")
        return
    begin_without_regions(self, p, False)
    self.owner = p
    pause_negpip_extension(self, p)
    self.words_only = True
    self.hiresacts = [OPTAHIRES in options, OPTDHIRES in options]

    same = getattr(p, "all_hr_prompts", None) == p.all_prompts and getattr(p, "all_hr_negative_prompts", None) == p.all_negative_prompts
    p.all_prompts, p.all_negative_prompts = self.words.collect(kind, p.all_prompts, p.all_negative_prompts)
    if same:
        set_hires_prompts(p, p.all_prompts, p.all_negative_prompts)
    elif getattr(p, "enable_hr", False):
        if not self.words.found: # they are in the prompt of the hires pass only
            blank = [[""] for _ in p.all_prompts]
            self.words.kind, self.words.sources = kind, {True: blank, False: blank}
        set_hires_prompts(p, *self.words.collect_hires(list(p.all_hr_prompts), list(p.all_hr_negative_prompts)))
    p.extra_generation_params.update({"RP Active": True, "RP NegPiP": True})
    print("Regional Prompter: no regions in the prompt, NegPiP only")

def vgate_begin(self, p, settings):
    begin_without_regions(self, p, True)
    p.all_prompts, p.all_negative_prompts = self.vgate.begin(
        self, architecture(p.sd_model, forge), p.all_prompts, p.all_negative_prompts, settings)
    p.prompt, p.negative_prompt = p.all_prompts[0], p.all_negative_prompts[0]
    set_hires_prompts(p, p.all_prompts, p.all_negative_prompts)
    self.used_prompt = p.all_prompts[0]

def prepare_extras(self, p):
    """Once the LoRAs of the batch are loaded and before the prompts are encoded."""
    start, hires = p.iteration * p.batch_size, getattr(p, "enable_hr", False)
    lat.regioner.paused = True # these are not the prompt of a region
    try:
        if self.vgate.arch:
            if not self.vgate.prepare(self, p, start, p.batch_size, hires):
                print("Regional Prompter: V-Gate found nothing to do in this prompt")
            if hires: p.hr_prompts = list(p.prompts)
        if self.words.found:
            tokenizer = get_tokenize_line(self, p)
            self.words.prepare(p, start, p.batch_size, lambda text: tokenizer(text)[1], hires)
        if self.active:
            self.start.prepare(self, p, start, p.batch_size)
    finally:
        lat.regioner.paused = False
    self._extra_root = None # another extension may have taken the hooks out since the last batch
    hook_extras(self, p)

def hook_extras(self, p):
    """The hooks beyond those of the regions. The model may have been replaced since,
    by a refiner or by another checkpoint for the hires pass."""
    if not (self.vgate.active or self.words.found):
        return
    root = diffusion_model(p.sd_model, forge)
    if root is None or getattr(self, "_extra_root", None) is root:
        return
    self._extra_root = root
    self.words.unhook()
    self.vgate.uninstall()
    if self.vgate.active:
        if architecture(p.sd_model, forge) == self.vgate.arch:
            self.vgate.install(self, root, self.rowmap)
        return
    if self.words.kind != model_kind(p.sd_model, forge):
        return
    if self.words.kind == "UNet":
        # main_forward takes care of it where the regions have the cross attention
        if not self.hooked:
            self.words.hook_unet(root, self.rowmap)
    else:
        self.words.hook_dit(root)
        lat.hook_neo_cond_batch(self)

############################################################
##### AND inside of a region, in Attention mode

RE_AND = re.compile(r"\bAND\b")
RE_WEIGHT = re.compile(r"\s*:\s*([-+]?(?:\d+\.?\d*|\.\d+))\s*$")

def and_parts(prompt, keys):
    """A prompt with composable diffusion as [(prompt with all regions, weight), ...].

    AND may join prompts that each have all regions already. More often it is written
    inside of one region or of the common prompt, "a AND b ADDCOMM c ADDCOL d", where
    the web-ui would cut the prompt in two at that point and leave neither half with
    the regions it needs. It then means "a ADDCOMM c ADDCOL d AND b ADDCOMM c ADDCOL d"."""
    splitter = re.compile("(" + "|".join(keys) + ")")
    parts = RE_AND.split(prompt)
    if len(parts) < 2:
        return [(prompt, None)]

    def weight_of(text):
        found = RE_WEIGHT.search(text)
        return (text[:found.start()], found.group(1)) if found else (text, None)

    found = {tuple(splitter.findall(part)) for part in parts}
    if len(found) == 1 and found != {()}:
        return [weight_of(part) for part in parts]

    sections = splitter.split(prompt)
    choices = [[weight_of(part) for part in RE_AND.split(section)] if i % 2 == 0 else [(section, None)]
               for i, section in enumerate(sections)]
    out = []
    for k in range(max(len(choice) for choice in choices)):
        picked = [choice[min(k, len(choice) - 1)] for choice in choices]
        out.append(("".join(text for text, _ in picked), next((weight for _, weight in picked if weight), None)))
    return out

def split_and(self, p):
    """Let the rest of process see every part as a prompt of its own."""
    keys = [key for key in ALLKEYS + [KEYBRK] if not (key == KEYBRK and self.optbreak)]
    parts = [and_parts(prompt, keys) for prompt in p.all_prompts]
    if all(len(one) == 1 for one in parts):
        return
    self.and_counts = [len(one) for one in parts]
    self.and_weights = [weight for one in parts for _, weight in one]
    p.all_prompts = [text for one in parts for text, _ in one]
    p.prompt = p.all_prompts[0]

def join_and(self, p):
    if self.and_counts is None:
        return
    parts = [text if weight is None else f"{text} :{weight}" for text, weight in zip(p.all_prompts, self.and_weights)]
    joined, at = [], 0
    for count in self.and_counts:
        joined.append(" AND ".join(parts[at:at + count]))
        at += count
    p.all_prompts = joined
    p.prompt = joined[0]

def denoiserdealer(self, only_r):
    if not hasattr(self,"dr_callbacks"):
        self.dr_callbacks = on_cfg_denoiser(self.denoiser_callback)

    if only_r:
        self.only_r = True
        return

    if self.calc =="Latent": # prompt mode use only denoiser callbacks
        if not hasattr(self,"dd_callbacks"):
            self.dd_callbacks = on_cfg_denoised(self.denoised_callback)
        if hasattr(shared.opts,"batch_cond_uncond"):
            shared.opts.batch_cond_uncond = False
        else:                    
            shared.batch_cond_uncond = False

    if self.diff:
        if not hasattr(self,"dd_callbacks"):
            self.dd_callbacks = on_cfg_denoised(self.denoised_callback)
        if forge or reforge:
            shared.sd_model.forge_objects.unet.set_model_unet_function_wrapper(lambda apply, params: denoised_callback_s(apply, params, p3=self))

############################################################
##### prompts, tokens
def blankdealer(self, p):
    seps = "AND" if "La" in self.calc else KEYBRK
    all_prompts=[]
    for prompt in p.all_prompts:
        regions = prompt.split(seps)
        if regions[-1].strip() in ["",","]:
            prompt = prompt + " _"
        all_prompts.append(prompt)
    p.all_prompts = all_prompts

def commondealer(p, usecom, usencom, flip):
    all_prompts = []
    all_negative_prompts = []

    def comadder(prompt):
        ppl = prompt.split(KEYBRK)
        if len(ppl) < 2: return prompt # nothing to share, and nothing to share it with
        for i in range(len(ppl)):
            if i == 0:
                continue
            ppl[i] = ppl[0] + ", " + ppl[i]
        ppl = ppl[1:]
        if flip:
            ppl = ppl[::-1]
        prompt = f" {KEYBRK} ".join(ppl)
        return prompt

    if usecom:
        for pr in p.all_prompts:
            all_prompts.append(comadder(pr))
        p.all_prompts = all_prompts
        p.prompt = all_prompts[0]

    if usencom:
        for pr in p.all_negative_prompts:
            all_negative_prompts.append(comadder(pr))
        p.all_negative_prompts = all_negative_prompts
        p.negative_prompt = all_negative_prompts[0]

def remove_comments(text):
    lines = text.split("\n")
    processed_lines = []
    for line in lines:
        comment_index = line.find("#")
        if comment_index != -1:
            processed_lines.append(line[:comment_index].strip())
        else:
            processed_lines.append(line.strip())
    return "\n".join(line for line in processed_lines if line)

def commentouter(p):
    all_prompts = []
    all_negative_prompts = []

    for pr in p.all_prompts:
        all_prompts.append(remove_comments(pr))
    p.prompt = remove_comments(p.prompt)
    p.all_prompts = all_prompts

    for pr in p.all_negative_prompts:
        all_negative_prompts.append(remove_comments(pr))
    p.negative_prompt = remove_comments(p.negative_prompt)
    p.all_negative_prompts = all_negative_prompts
 
def hrdealer(p):
    p.hr_prompt = p.prompt
    p.hr_negative_prompt = p.negative_prompt
    p.all_hr_prompts = p.all_prompts
    p.all_hr_negative_prompts = p.all_negative_prompts

def allchanger(p, a, b):
    # as a word of its own: STANDING has an AND in it too
    change = lambda text: re.sub(rf"\b{a}\b", b, text)
    p.prompt = change(p.prompt)
    for i in lange(p.all_prompts):
        p.all_prompts[i] = change(p.all_prompts[i])
    p.negative_prompt = change(p.negative_prompt)
    for i in lange(p.all_negative_prompts):
        p.all_negative_prompts[i] = change(p.all_negative_prompts[i])

def get_tokenize_line(self, p):
    """The name of the text processing engine depends on the architecture: Forge
    calls it text_processing_engine(_l), while Forge Neo names it after the
    encoder it holds, so find it rather than guessing.

    The classic engine returns (chunks, token count); the LLM based engines of
    Forge Neo return only the chunks, because there is nothing to chunk."""
    if forge:
        engine = None
        for name in ("text_processing_engine_l", "text_processing_engine"):
            engine = getattr(p.sd_model, name, None)
            if engine is not None and hasattr(engine, "tokenize_line"):
                break
            engine = None

        if engine is None:
            for name in dir(p.sd_model):
                if not name.startswith("text_processing_engine"):
                    continue
                candidate = getattr(p.sd_model, name, None)
                if candidate is not None and hasattr(candidate, "tokenize_line"):
                    engine = candidate
                    break

        if engine is None:
            return None
        tokenize_line = engine.tokenize_line
    elif self.is_sdxl:
        tokenize_line = shared.sd_model.conditioner.embedders[0].tokenize_line
    else:
        tokenize_line = shared.sd_model.cond_stage_model.tokenize_line

    def call(line):
        result = tokenize_line(line)
        if isinstance(result, tuple) and len(result) == 2:
            return result
        chunks = result
        count = 0
        for chunk in chunks:
            tokens = getattr(chunk, "tokens", None)
            if tokens is None:
                tokens = getattr(chunk, "qwen_tokens", [])
            count += len(tokens)
        return chunks, count

    return call


def align_chunks(prompts, tokenizer, steps):
    """The [first chunk, end] of every region, the same for all of these prompts.

    The regions are cut out of the encoded prompt by the number of their chunks. In a
    batch whose prompts differ, as Dynamic Prompts makes them, a region can be a chunk
    longer in one image than in the next, and every region after it was then read one
    chunk too early or too late (#403). Fill up the shorter ones with empty chunks."""
    cut = [prompt.split(KEYBRK) for prompt in prompts]
    sizes = {}

    def chunks(text):
        if text not in sizes:
            text_only, _ = extra_networks.parse_prompt(text)
            scheduled = prompt_parser.get_learned_conditioning_prompt_schedules([text_only], steps)[0][0][1]
            made, count = tokenizer(scheduled.replace(KEYBRK_R, KEYBRK))
            # 75 tokens fill one chunk and do not start another
            sizes[text] = len(made) if hasattr(made, "__len__") and len(made) else count // TOKENS + 1
        return sizes[text]

    most = max(len(regions) for regions in cut)
    for regions in cut:
        regions += [regions[-1]] * (most - len(regions))
    widths = [max(chunks(regions[i]) for regions in cut) for i in range(most)]
    for n, regions in enumerate(cut):
        filled = [text + f" {KEYBRK_R} " * (widths[i] - chunks(text)) for i, text in enumerate(regions)]
        if filled != prompts[n].split(KEYBRK):
            prompts[n] = KEYBRK.join(filled)

    spans, at = [], 0
    for width in widths:
        spans.append([at, at + width])
        at += width
    return spans


def tokendealer(self, p):
    seps = "AND" if "La" in self.calc or self.dit_attn else KEYBRK
    self.seps = seps
    
    text, _ = extra_networks.parse_prompt(p.all_prompts[0]) # SBM From update_token_counter.
    text = prompt_parser.get_learned_conditioning_prompt_schedules([text],p.steps)[0][0][1]
    ppl = text.split(seps)
    ppl = [p.replace(KEYBRK_R,KEYBRK) for p in ppl]

    ntext, _ = extra_networks.parse_prompt(p.all_negative_prompts[0]) 
    npl = ntext.split(seps)
    npl = [p.replace(KEYBRK_R,KEYBRK) for p in npl]
    eqb = len(ppl) == len(npl)
    targets =[p.split(",")[-1] for p in ppl[1:]]
    pt, nt, ppt, pnt, tt = [], [], [], [], []

    tokenizer = get_tokenize_line(self, p)

    if tokenizer is None or self.is_llm_te:
        if "La" not in self.calc and not self.dit_attn:
            print("Regional Prompter: Attention mode does not support this model yet, "
                  "its prompt is not cut into chunks to divide. Use Latent mode.")
            return True

        # Latent mode never looks at the chunk spans: every region is a
        # conditioning of its own, joined by AND, not a slice of one prompt
        self.pt = [[i, i + 1] for i in range(len(ppl))]
        self.nt = [[i, i + 1] for i in range(len(npl))]
        self.pe = []
        self.ppt = [0] * len(ppl)
        self.pnt = [0] * len(npl)
        self.eq = eqb
        return False

    if "La" in self.calc: # every region is a conditioning of its own
        pt, nt = [[i, i + 1] for i in range(len(ppl))], [[0, 1]]
    else:
        pt = align_chunks(p.all_prompts, tokenizer, p.steps)
        nt = align_chunks(p.all_negative_prompts, tokenizer, p.steps)
    ppt = [tokenizer(pp)[1] for pp in ppl]
    pnt = [tokenizer(np)[1] for np in npl]

    if "Pro" in self.mode:
        for target in targets:
            ptokens, tokensnum = tokenizer(ppl[0])
            ttokens, _ = tokenizer(target)

            i = 1
            tlist = []
            while ttokens[0].tokens[i] != 49407:
                for (j, maintok) in enumerate(ptokens): # SBM Long prompt.
                    if ttokens[0].tokens[i] in maintok.tokens:
                        tlist.append(maintok.tokens.index(ttokens[0].tokens[i]) + len(maintok.tokens) * j)
                i += 1
            if tlist != [] : tt.append(tlist)

    self.eq = pt == nt

    self.pt = pt
    self.nt = nt
    self.pe = tt
    self.ppt = ppt
    self.pnt = pnt

    notarget = "Pro" in self.mode and tt == []
    if notarget:
        print("No target word is detected in Prompt mode")
    return notarget

def thresholddealer(self, p ,threshold):
    if "Pro" in self.mode:
        threshold = threshold.split(",")
        while len(self.pe) >= len(threshold) + 1:
            threshold.append(threshold[0])
        self.th = [floatdef(t, 0.4) for t in threshold] * self.batch_size
        if self.debug :print ("threshold", self.th)

def bratioprompt(self, bratios):
    if not "Pro" in self.mode: return self
    bratios = bratios.split(",")
    bratios = [floatdef(b, 0) for b in bratios]
    while len(self.pe) >= len(bratios) + 1:
        bratios.append(bratios[0])
    self.bratios = bratios

def neighbor(self,p):
    from modules.scripts import scripts_txt2img
    # Also while it is paused: it has no words then, except in the pass of ADetailer,
    # where it leaves the cross attention to the hooks of the regions
    for script in negpip_extensions(p):
        self.negpip = script

    for script in scripts_txt2img.selectable_scripts:
        if "rps.py" in script.filename:
            self.rps = script
            #print(dir(script))
            #script.test1 = "kawattayone?"
            #script.settest1("kawatta?") 

    try:
        args = p.script_args
        multi = ["MultiDiffusion",'Mixture of Diffusers']
        if any(x in args for x in multi):
            for key in multi:
                if key in args:
                    self.nei_multi = [args[args.index(key)+5],args[args.index(key)+6]]
    except:
        pass

#####################################################
##### Presets - Save  and Load Settings

fimgpt = lambda flnm, fext, *dirparts: os.path.join(*dirparts, flnm + fext)

class PresetList():
    """Preset list must be the same object throughout its lifetime, otherwise updates will err.

    See gradio issue #4210 for details.
    """
    def __init__(self):
        self.lpr = []
    
    def update(self, newpr):
        """Replace all values, return the reference.
        
        Will convert dicts to the names only.
        Might be more efficient to add the new names only, but meh.
        """
        if len(newpr) > 0 and isinstance(newpr[0],dict):
            newpr = [pr["name"] for pr in newpr] 
        self.lpr.clear()
        self.lpr.extend(newpr)
        return self.lpr
        
    def get(self):
        return self.lpr

class JsonMask():
    """Mask saved as image with some editing work.
    
    """
    blobdir = "regional_masks"
    ext = ".png"
    
    def __init__(self, img):
        self.img = img
    
    def makepath(self, name):
        pt = fimgpt(name, self.ext, PTPRESET, self.blobdir)
        os.makedirs(os.path.dirname(pt), exist_ok = True)
        return pt
    
    def save(self, name, preset = None):
        """Save image to subdir.
        
        Only saved when in mask mode - Hardcoded, don't have a better idea atm.
        """
        if (preset is None) or (preset[1] == "Mask"): # Check mode.  
            save_mask(self.img, self.makepath(name))
            return name
        return None
    
    def load(self, name, preset = None):
        """Load image from subdir (no editing, that comes later).
        
        Prefer to use the given key, rather than name. SBM CONT: Load / save in dict mode? Debugging needed.
        """
        if name is None or self.img is None:
            return None
        return load_mask(self.makepath(self.img))

LPRESET = PresetList()

fcountbrk = lambda x: x.count(KEYBRK)
fint = lambda x: int(x)

# Json formatters.
fjstr = lambda x: x.strip()
#fjbool = lambda x: (x.upper() == "TRUE" or x.upper() == "T")
fjbool = lambda x: x # Json can store booleans reliably.
fjmask = lambda x: draw_image(x, inddict = False)[0] # Ignore mask reset value. 

# (json_name, value_format, default)
# If default = none then will use current gradio value. 
PRESET_KEYS = [
("name",fjstr,"") , # Name is special, preset's key.
("mode", fjstr, None) ,
("ratios", fjstr, None) ,
("baseratios", fjstr, None) ,
("usebase", fjbool, None) ,
("usecom", fjbool, False) ,
("usencom", fjbool, False) ,
("calcmode", fjstr, "Attention") , # Generation mode.
("nchangeand", fjbool, False) ,
("lnter", fjstr, "0") ,
("lnur", fjstr, "0") ,
("threshold", fjstr, "0") ,
("polymask", fjmask, "") , # Mask has special corrections and logging.
("lstop", fjstr, None) ,
("lstop_hr", fjstr, None) ,
("flipper", fjbool, None) ,
("negpip", fjbool, None) ,
("vgate_emphasis", fjbool, None) ,
("vgate_own", fjbool, None) ,
("vgate_cross", fjbool, None) ,
("vgate_field", fjstr, None) ,
("layout_seed", fjbool, None) ,
("layout_variation", fjbool, None) ,
("region_start", fjbool, None) ,
]
# (json_name,blob_class)
# Handles save + lazy load of blob data outside of presets.
BLOB_KEYS = {
"polymask": JsonMask
}

def saveblob(preset):
    """Preset variables saved externally (blob).
    
    Returns modified list containing the refernces instead of data.
    Currently, this includes polymask, which is saved as an image,
    with a filename = preset.
    A blob class should contain a save method which returns the reference. 
    """
    preset = list(preset) # Tuples don't have copy.
    for (i,(vkey,vfun,vdef)) in enumerate(PRESET_KEYS):
        if vkey in BLOB_KEYS:
            # Func should accept raw form and convert it to a class.
            x = BLOB_KEYS[vkey](preset[i])
            # Class should have a save func given identifier, returning an access key.
            x = x.save(preset[0], preset)
            # Update the preset.
            preset[i] = x
    return preset

def loadblob(preset):
    """Load blob presets based on key.
    
    Returns modified list containing the refernces instead of 
    Currently, this includes polymask, which is saved as an image,
    with a filename = preset.
    A blob class should contain a load method which retrieves the data based on reference. 
    """
    for (vkey,vval) in BLOB_KEYS.items():
        # Func should accept refrence form and convert it to a class.
        x = vval(preset.get(vkey))
        # Class should have a load func given identifier, returning data.
        x = x.load(preset["name"], preset)
        # Update the preset.
        preset[vkey] = x
    return preset

def savepresets(*settings):
    # NAME must come first.
    name = settings[0]
    settings = [name] + compress_components(settings[1:])
    settings = saveblob(settings)
    
    # path_root = modules.scripts.basedir()
    # filepath = os.path.join(path_root, "scripts", "regional_prompter_presets.json")
    filepath = os.path.join(PTPRESET, FLJSON)

    try:
        with open(filepath, mode='r', encoding="utf-8") as f:
            # presets = json.loads(json.load(f))
            presets = json.load(f)
            pr = {PRESET_KEYS[i][0]:settings[i] for i,_ in enumerate(PRESET_KEYS)}
            # SBM Ordereddict might be better than list, quick search.
            written = False
            # if name == "lastrun": # SBM We should check the preset is unique in any case.
            for i, preset in enumerate(presets):
                if name == preset["name"]:
                # if "lastrun" in preset["name"]:
                    presets[i] = pr
                    written = True
            if not written:
                presets.append(pr)
        writepresets(filepath, presets)
    except Exception as e:
        print(e)

    presets = loadpresets(filepath)
    presets = LPRESET.update(presets)
    return gr.update(choices=presets)

def writepresets(filepath, presets):
    """Every generation saves its settings as "lastrun". Write to a new file first, so
    that being closed in the middle of it does not cost all the other presets."""
    text = json.dumps(presets, indent = 2)
    with open(filepath + ".tmp", mode='w', encoding="utf-8") as f:
        f.write(text)
    os.replace(filepath + ".tmp", filepath)

def presetfallback():
    """Swaps main json dir to alt if exists, attempts reload.
    
    """
    global PTPRESET
    global PTPRESETALT
    
    if PTPRESETALT is not None:
        print("Unknown preset error, fallback.")
        PTPRESET = PTPRESETALT
        PTPRESETALT = None
        return loadpresets(PTPRESET)
    else: # Already attempted swap.
        print("Presets could not be loaded.") 
        return None

def loadpresets(filepath):
    presets = []
    try:
        with open(filepath, encoding="utf-8") as f:
            # presets = json.loads(json.load(f))
            presets = json.load(f)
            # presets = loadblob(presets) # DO NOT load all blobs - that's the point.
    except OSError as e:
        print("Init / preset error.")
        presets = initpresets(filepath)
    except TypeError:
        print("Corrupted preset file, resetting.")
        presets = initpresets(filepath)
    except JSONDecodeError:
        print("Preset file could not be decoded.")
        presets = initpresets(filepath)
    return presets

def initpresets(filepath):
    lpr = PRESETSDEF
    # if not os.path.isfile(filepath):
    try:
        lprj = []
        for pr in lpr:
            plen = min(len(PRESET_KEYS), len(pr)) # Future setting additions ignored.
            prj = {PRESET_KEYS[i][0]:pr[i] for i in range(plen)}
            lprj.append(prj)
        if os.path.isfile(filepath):
            # It cannot be read, but whoever saved presets in it may still repair it
            os.replace(filepath, filepath + ".broken")
            print(f"The old preset file was kept as {filepath}.broken")
        writepresets(filepath, lprj)
        return lprj
    except Exception as e:
        return presetfallback()

#####################################################
##### Global settings


EXTKEY = "regprp"
EXTNAME = "Regional Prompter"
# (id, label, type, extra_parms)
EXTSETS = [
#("debug", "(PLACEHOLDER, USE THE ONE IN 2IMG) Enable debug mode", "check", dict()),
("hidepmask", "Hide subprompt masks in prompt mode", "check", dict()),
(OPT_RP_DISABLE_IMAGE_EDITOR, "Disable ImageEditor", "check", dict()),
(USE_OLD_ACTIVE, "Use old active check box", "check", dict()),
]
if neo:
    EXTSETS.append((ANIMA_PENALTY, "Anima, Attention mode: penalty on the self attention between regions "
                    "(0: right number of people, -0.6: regions of different mood or background stay apart)", "slider",
                    dict(minimum = -2, maximum = 0, step = 0.05, vdef = att.ANIMA_SELF_PENALTY, infotext = ANIMA_PENALTY_INFO)))
    EXTSETS.append((ANIMA_END, "Anima, Attention mode: share of the steps in which the regions are held apart "
                    "(0.35: they blend into one picture, 1: they stay apart to the end)", "slider",
                    dict(minimum = 0, maximum = 1, step = 0.05, vdef = att.ANIMA_END, infotext = ANIMA_END_INFO)))
# Dynamically constructed list of default values, because shared doesn't allocate a value automatically.
# (id: def)
DEXTSETV = dict()
fseti = lambda x: shared.opts.data.get(EXTKEY + "_" + x, DEXTSETV[x])

def anima_penalty():
    """How much Anima's self attention is held back across regions, 0 or below."""
    value = shared.opts.data.get(EXTKEY + "_" + ANIMA_PENALTY, att.ANIMA_SELF_PENALTY)
    try:
        return min(float(value), 0.0)
    except (TypeError, ValueError):
        return att.ANIMA_SELF_PENALTY

def anima_end():
    """The share of the steps in which the regions of Anima are held apart, 0 to 1."""
    value = shared.opts.data.get(EXTKEY + "_" + ANIMA_END, att.ANIMA_END)
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        return att.ANIMA_END

class Setting_Component():
    """Creates gradio components with some standard req values.
    
    All must supply an id (used in code), label, component type. 
    Default value and specific type settings can be overridden. 
    """
    section = (EXTKEY, EXTNAME)
    def __init__(self, cid, clabel, ctyp, vdef = None, infotext = None, **kwargs):
        self.cid = EXTKEY + "_" + cid
        self.clabel = clabel
        self.ctyp = ctyp
        self.infotext = infotext
        method = getattr(self, self.ctyp)
        method(**kwargs)
        if vdef is not None:
            self.vdef = vdef
        
    def get(self):
        """Get formatted setting.
        
        Input for shared.opts.add_option().
        """
        if self.ctyp == "textb":
            return (self.cid, shared.OptionInfo(self.vdef, self.clabel, section = self.section))
        return (self.cid, shared.OptionInfo(self.vdef, self.clabel,
                                            self.ccomp, self.cparms, section = self.section))
    
    def textb(self, **kwargs):
        """Textbox unusually requires no component.
        
        """
        self.ccomp = gr.Textbox
        self.vdef = ""
        self.cparms = {}
        self.cparms.update(kwargs)
    
    def check(self, **kwargs):
        self.ccomp = gr.Checkbox
        self.vdef = False
        self.cparms = {"interactive": True}
        self.cparms.update(kwargs)
        
    def slider(self, **kwargs):
        self.ccomp = gr.Slider
        self.vdef = 0
        self.cparms = {"minimum": 1, "maximum": 10, "step": 1}
        self.cparms.update(kwargs)

def ext_on_ui_settings():
    for (cid, clabel, ctyp, kwargs) in EXTSETS:
        comp = Setting_Component(cid, clabel, ctyp, **kwargs)
        opt = comp.get()
        if comp.infotext: opt[1].infotext = comp.infotext # pasting the picture's parameters restores it
        shared.opts.add_option(*opt)
        DEXTSETV[cid] = comp.vdef

def debugall(self):
    print(f"mode : {self.mode}\ncalcmode : {self.calc}\nusebase : {self.usebase}")
    print(f"base ratios : {self.bratios}\nusecommon : {self.usecom}\nusenegcom : {self.usencom}")
    print(f"divide : {self.divide}\neq : {self.eq}")
    print(f"tokens : {self.ppt},{self.pnt},{self.pt},{self.nt}")
    print(f"ratios : {self.aratios}\n")
    print(f"prompt : {self.pe}")
    print(f"env : before15:{self.isbefore15},isxl:{self.is_sdxl}")
    print(f"loras{self.log}")

def bckeydealer(self, p):
    '''
    detect COMM/BASE keys and set flags and change to BREAK
    '''
    if KEYCOMM in p.prompt:
        self.usecom = True
    if self.usecom and KEYCOMM not in p.prompt:
        p.prompt = p.prompt.replace(KEYBRK,KEYCOMM,1)
    
    if KEYCOMM in p.negative_prompt:
        self.usencom = True
    if self.usencom and KEYCOMM not in p.negative_prompt:
        p.negative_prompt = p.negative_prompt.replace(KEYBRK,KEYCOMM,1)
    
    if KEYBASE in p.prompt:
        self.usebase = True
    if self.usebase and KEYBASE not in p.prompt:
        p.prompt = p.prompt.replace(KEYBRK,KEYBASE,1)
        
    if KEYPROMPT in p.prompt.upper():
        self.mode = "Prompt"

def keyconverter(aratios,mode,usecom,usebase,p):
    '''convert BREAKS to ADDCOMM/ADDBASE/ADDCOL/ADDROW'''
    keychanger = makeimgtmp(aratios,mode,usecom,usebase,False,512,512,options = ",", inprocess = True)
    keychanger = keychanger[:-1]
    #print(keychanger,p.prompt)
    for change in keychanger:
        if change == KEYCOMM and KEYCOMM in p.prompt: continue
        if change == KEYBASE and KEYBASE in p.prompt: continue
        p.prompt= p.prompt.replace(KEYBRK,change,1)

def keyreplacer(self,p):
    '''
    replace all separators to BREAK
    p.all_prompt and p.all_negative_prompt
    '''
    for key in ALLKEYS:
        for i in lange(p.all_prompts):
            p.all_prompts[i]= p.all_prompts[i].replace(key,KEYBRK)
        
        for i in lange(p.all_negative_prompts):
            p.all_negative_prompts[i] = p.all_negative_prompts[i].replace(key,KEYBRK)

def keycounter(self, p):
    keys = ALLALLKEYS.copy()
    if self.optbreak:
        keys.remove(KEYBRK)
    pc = sum([p.prompt.count(text) for text in keys])
    npc = sum([p.negative_prompt.count(text) for text in keys])
    self.divide = [pc, npc]

def resetpcache(p):
    p.cached_c = [None, None]
    p.cached_uc = [None, None]
    p.cached_hr_c = [None, None]
    p.cached_hr_uc = [None, None]

def loraverchekcer(self):
    try:
        self.ui_version = int(launch.git_tag().replace("v","").replace(".",""))
    except:
        self.ui_version = 100
        
    try:
        import lora
        self.isbefore15 =  "assign_lora_names_to_compvis_modules" in dir(lora)
        self.layer_name = "lora_layer_name" if self.isbefore15 else "network_layer_name"
    except:
        self.isbefore15 = False
        self.layer_name = "lora_layer_name"

def log(prop):
    frame = inspect.currentframe().f_back
    local_vars = frame.f_locals
    var_name = None
    for k, v in local_vars.items():
        if v is prop:
            var_name = k
            break

    if var_name:
        print(f"{var_name} = {prop}")
    else:
        print("Property not found in local scope.")

on_ui_settings(ext_on_ui_settings)

class InputAccordionImpl(gr.Checkbox):
    webui_do_not_create_gradio_pyi_thank_you = True
    # the element id has to be unique across every extension that ships this
    # accordion. The shared counter with a per extension offset this used to have
    # collided with LoRA Block Weight, whose accordion is built more than twice, and
    # the javascript then wired the checkbox of one to the accordion of the other.
    # V-Gate Regional uses "rp", so ticking its panel switched this one on instead
    global_index = 0

    @wraps(gr.Checkbox.__init__)
    def __init__(self, value=None, setup=False, **kwargs):
        if not setup:
            super().__init__(value=value, **kwargs)
            return

        self.accordion_id = kwargs.get('elem_id')
        if self.accordion_id is None:
            self.accordion_id = f"input-accordion-m-regional-prompter-{InputAccordionImpl.global_index}"
            InputAccordionImpl.global_index += 1

        kwargs_checkbox = {
            **kwargs,
            "elem_id": f"{self.accordion_id}-checkbox",
            "visible": False,
        }
        super().__init__(value=value, **kwargs_checkbox)
        self.change(fn=None, _js='function(checked){ inputAccordionChecked("' + self.accordion_id + '", checked); }', inputs=[self])

        kwargs_accordion = {
            **kwargs,
            "elem_id": self.accordion_id,
            "label": kwargs.get('label', 'Accordion'),
            "elem_classes": ['input-accordion-m'],
            "open": False,
        }

        self.accordion = gr.Accordion(**kwargs_accordion)

    def extra(self):
        return gr.Column(elem_id=self.accordion_id + '-extra', elem_classes='input-accordion-extra', min_width=0)

    def __enter__(self):
        self.accordion.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.accordion.__exit__(exc_type, exc_val, exc_tb)

    def get_block_name(self):
        return "checkbox"

def InputAccordion(value=None, **kwargs):
    return InputAccordionImpl(value=value, setup=True, **kwargs)

# Check for Gradio version 4; see Forge architecture rework
IS_GRADIO_4 = version.parse(gr.__version__) >= version.parse("4.0.0")
# check if Forge or auto1111 pure; extremely hacky

# Forge patches

# See discussion at, class versus instance __module__
# https://github.com/LEv145/--sd-webui-ar-plus/issues/24
# Hack for Forge with Gradio 4.0; see `get_component_class_id` in `venv/lib/site-packages/gradio/components/base.py`
if IS_GRADIO_4:
    InputAccordionImpl.__module__ = "modules.ui_components"