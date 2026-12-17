# Models

Urakatsu's default models are downloaded on first use, pinned to exact revisions. Everything
else comes from the Models page, a Hugging Face catalog rated for your machine.

## Defaults

| Stage | Default |
| --- | --- |
| Detection | RF-DETR layout detection (`koharu-layout-rfdetr-seg-2xl`) |
| OCR | PaddleOCR-VL 1.6 |
| Translation | a local GGUF model run by llama.cpp |
| Inpainting | LaMa |
| Lettering | Urakatsu Styler (`urakatsu-styler`, needs PyTorch) |

Weights go to the models folder: `URAKATSU_HOME/models` by default, or the folder chosen in
Settings, then Pipeline, then Storage (also offered by the Windows setup).

## The Models page

Only the defaults and a few curated local translation models (see below) are named in code.
The Models page, like LM Studio's Discover,
searches Hugging Face per runtime (llama.cpp GGUF, stable-diffusion.cpp, PyTorch, ONNX), and
for every repository:

- asks each provider whether it can use it (`Provider.accepts(facts)`), from the repo's GGUF
  architecture, `config.json`, files and tags;
- rates every quantization against this machine (full GPU, partial offload, CPU only, or too
  large) from the file sizes, the KV cache for the stage's context (read from the GGUF header
  with ranged requests) and the free VRAM and RAM, and recommends the largest one that fits;
- checks the installed runtime release against the architectures and families it supports,
  read from that release's own sources.

Installed models are recorded in the models folder's `installed.json`, with each file's role.
Any stage can switch to one in Settings, or with "Use for" on the Installed tab. PyTorch models
must ship `.safetensors` weights; pickle checkpoints are never loaded.

Catalog answers (searches, model details, GGUF headers, model cards) are kept in
`URAKATSU_HOME/cache`, so the Models page opens instantly after a restart and refreshes in the
background.

## Diffusion models for inpainting

Any stable-diffusion.cpp image model can inpaint. `sd-server` ships a recipe per model
(`examples/server/recipes/*.json`: component slots, sampler defaults, features), read at the
installed release (`urakatsu/catalog/recipes.py`):

- A repo matches a recipe by its author repo or name. Every slot besides the model (text
  encoder, VAE, tokenizer, projector) is taken from the repo itself, or from the companion repos
  the family's `docs/<family>.md` links, and downloaded with it.
- The Diffusion model inpainter (`providers/inpainting/diffusion_recipe.py`) runs whichever one
  is installed. Editing models (recipes with `ref_images`, such as Qwen Image 2.1) get the crop
  as a reference and an instruction to remove the text; the others repaint the masked area.
- A recipe's fixed schedule (`custom_sigmas`, Qwen Image 2.1 Turbo's 8 steps) is sent while the
  steps are the recipe's. A LoRA picked in its settings (a few-step LoRA, for instance) goes to
  `sd-server` with each request. FLUX.3 Klein works on a crop of at most a megapixel, whatever
  the working size says, as Koharu draws it since koharu-rs/koharu#2046.
- Video models, and recipes that need an adapter input (ControlNet, IP-Adapter), are not offered.
- A repo that only holds a text encoder (its GGUF architecture is a language model llama.cpp
  runs) is marked as such and is not installed as an image model.

Koharu's edit models are inpainters of their own (`providers/inpainting/diffusion_presets.py`),
with the files, revisions and sampler Koharu pins. They download on first use and need nothing
from the Models page; each edits the crop it gets as a reference, at most a megapixel.

| Inpainter | Files (stable-diffusion.cpp recipe) | Sampler |
| --- | --- | --- |
| FLUX.3 Klein | `unsloth/flux-3-image-klein-GGUF` UD-Q4_K_XL, Qwen3-VL 4B Q4_K_M, the FLUX.2 small decoder as VAE (`flux3-klein`) | 16 steps, flow shift 16, `--vae-format flux2` |
| Qwen-Image 2.1 Turbo | `unsloth/Qwen-Image-2.1-Turbo-GGUF` Q4_K_M, Qwen3-VL 8B Q4_K_M with its vision projector, the 2.1 VAE (`qwen-image-21-turbo`) | Turbo's 8 fixed sigmas |
| Qwen-Image 2.1 Uncensored | ChatR Labs' `Qwen-Image-2.1-Uncensored-Omni-Quantized` Q4_K_M with their Turbo LoRA, the same encoder and VAE (`qwen-image-21`) | the LoRA's 8 steps (4 with the 4-step LoRA) on 2.1's schedule shifted for the crop, without the terminal stretch |
| Ideogram 4.6 dev | `leejet/Ideogram-4.6-dev-GGUF` Q4_K_M, Qwen3-VL 8B Q4_K_M, the FLUX.2 autoencoder from Klein 4B (`ideogram4-6`) | 12 Euler steps, logit-normal schedule |

Koharu 0.120 ran Turbo on the Omni weights with the 4-step LoRA; 0.121 split them and moved the
Omni weights to the 8-step LoRA, as the 4-step one left lettering or drew speech bubbles. The
4-step LoRA stays a setting of Qwen-Image 2.1 Uncensored. Ideogram 4.6 dev needs a
stable-diffusion.cpp release with the `ideogram4-6` recipe (master-1221 or later); an older
pinned release says so instead of loading it.

## Lettering styles

A manga letters each kind of line in its own kind of typeface: dialogue in antique, narration in
mincho, shouts in a heavy gothic, thoughts in a rounded gothic. The lettering stage reads which
one each line is in and gives its translation the matching style, as Koharu 0.100 does.

- It runs after text recognition, in any run that reads or translates text. **Run Lettering**
  in the stage menu runs it alone, so pages that are already detected and read get styles
  without being detected again. Settings, then Typesetting turns it off.
- The font reader names the likeliest of 6,150 Chinese, Japanese and Korean fonts for five crops
  of each line, and their probabilities are summed into 19 styles. A line takes a style only
  when the reader is sure of it; otherwise it is set as dialogue. A book's dialogue keeps one
  face from balloon to balloon.
- A line is set bold when its original's strokes are 1.3 times as thick as the book's
  dialogue, as in Koharu. The weights of the fonts the reader named guard that: a line whose
  fonts read lighter than the dialogue's is not bold, however thick its box measured (a
  balloon's outline or line art inside it), and they decide when no stroke could be measured.
- Settings, then Typesetting lists each style's font, weight and slant per script (Latin,
  Cyrillic, Greek, Chinese and Japanese), with **Restore defaults**. Changing a style's font
  restyles every text of that style. The type panel's **Lettering style** menu sets one text's
  style by hand; a font, weight or slant set on a text wins over its style's.
- The reader is trained on Chinese, Japanese and Korean lettering; what it makes of other
  scripts is not to be relied on. Without PyTorch a run leaves the stage out.

The rules and the measurements behind them are in `urakatsu/pipeline/lettering.py`, the style
table in `urakatsu/core/styles.py`.

## Local translation models

Built in, besides the default Gemma 4 12B Instruct (`gemma4-12b-it`), and downloaded on first
use at pinned revisions:

- **Qwen 4 35B A3B Uncensored** (`qwen4-35b-a3b-uncensored`, HauhauCS Balanced, reasoning and
  vision; Q4_K_P by default).
- **PLaMo 3 Translate** 0.8B, 2B, 8B and 31B (`plamo-3-translate-<size>`, text only, greedy
  decoding). Their chat template reads the target language as `target_lang` (`ja`, `en`,
  `zh-hans`, `pt`), which Urakatsu passes on every request.

Local models apply no repeat penalty unless Settings sets one, because it falls on the quote
that opens each text of the JSON answer and leaves texts blank. A page whose answer still
leaves a text blank is asked once more (a local model at a higher temperature, since it would
answer the same way otherwise).

## Hosted translation

Hosted providers (Claude, OpenAI, DeepL and others) need an API key: set it in Settings, then
Providers.

## Page storage

Imported and downloaded pages are stored as they arrive (JPEG, PNG or WebP).
Settings, then Pipeline, then Storage can store PNG pages as lossless WebP instead: about 15%
smaller, with identical pixels.
