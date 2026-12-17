"""Any stable-diffusion.cpp image model as an inpainter, driven by ``sd-server``'s recipes.

- the component slots, passed to ``sd-server`` as the matching command-line flags (read
  from ``sd-server --help``, e.g. ``llm`` -> ``--llm``, ``diffusion_model`` -> ``--diffusion-model``);
- the sampler defaults (method, steps, CFG, flow shift, scheduler), sent with each request;
- whether the model edits natively (``ref_images``): such models get the crop as a reference
  image and an instruction to remove the text; the others repaint the masked area from a
  description of a clean page.

Each crop is scaled to about the requested megapixels (diffusion models work at their
training size, not at the size of a speech balloon), generated, scaled back by the stage,
and blended so pixels outside the mask stay exactly as they were. FLUX.3 Klein never works
above a megapixel (``MEGAPIXEL_LIMITS``), as Koharu draws it since koharu-rs/koharu#2046: past
that it took a 6 GB GPU minutes a step.

A recipe's fixed schedule (``custom_sigmas``, Qwen Image 2.1 Turbo's 8 steps) is sent with its
step count. A LoRA picked in the settings goes to ``sd-server`` per request (``lora``), its folder
on the command line; on a worker the client sends the file first (``remote_files``).

On a worker the prompt, steps, guidance, strength and working size travel with each call
(``request_settings``), so changing them does not load the model there again.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, ClassVar, Optional

import numpy as np
from PIL import Image
from pydantic import Field

from urakatsu.catalog.recipes import Recipe
from urakatsu.core.errors import ProviderUnavailable
from urakatsu.core.registry import register
from urakatsu.providers.base import InpaintingProvider, ProviderSettings
from urakatsu.runtimes.device import Backend
from urakatsu.runtimes.hardware import system_profile
from urakatsu.runtimes.diffusion import SdServer, image_b64
from urakatsu.runtimes.store import WeightSource

from .common import LANCZOS3, apply_overlay, resize_pil

log = logging.getLogger(__name__)

GRID = 64  # a multiple of every model's VAE and patch size
MAX_UPSCALE = 4.0
# Room sd.cpp keeps on the GPU for a diffusion model's compute buffers (its ``--auto-fit`` reserve).
COMPUTE_RESERVE = 2 * 1024**3
# GiB of free memory sd.cpp leaves alone while it streams a model too big to hold whole. A negative
# ``--max-vram`` is measured while it runs, so it follows the GPU as other models come and go; a
# budget fixed at launch stays too small for a segment (about 2.5 GB) if the GPU was busy then.
VRAM_MARGIN = 1.0
EDIT_PROMPT = "Remove all the text and lettering. Fill those areas with the background and artwork around them, matching its style."
FILL_PROMPT = "clean manga artwork, seamless background, empty speech bubble, no text"
FILL_NEGATIVE = "text, letters, words, writing, watermark, signature"
# The most megapixels a crop is drawn at, by recipe: FLUX.3 Klein's windows, as Koharu's
# ``Flux3Klein`` inference caps them (koharu-rs/koharu#2046, ``max_reference_pixels``).
MEGAPIXEL_LIMITS: dict[str, float] = {"flux3-klein": 1.0, "flux3-klein-base": 1.0}
# A schedule for a step count at a working size: (width, height, steps) -> steps + 1 sigmas.
Schedule = Callable[[int, int, int], list[float]]


def offload_to_cpu(sizes: list[int], gpu_free: int, ram_available: int) -> bool:
    """Whether components of ``sizes`` bytes should wait in RAM and take turns on the GPU."""
    total = sum(sizes)
    return total > 0.8 * gpu_free and total <= 0.9 * ram_available and max(sizes) + COMPUTE_RESERVE <= gpu_free


def vram_budget(sizes: list[int], gpu_free: int) -> Optional[float]:
    """``--max-vram`` when the largest component, whole, would leave its compute buffers no room
    (Klein 9B Q8 on 12 GB fails or runs on a margin of what else holds the GPU): any budget makes
    sd.cpp cut it into segments that stream through."""
    return None if max(sizes) + COMPUTE_RESERVE <= gpu_free else -VRAM_MARGIN


class DiffusionRecipeSettings(ProviderSettings):
    prompt: Optional[str] = Field(default=None, description="Empty uses an instruction for editing models, a description of a clean page for the others.")
    negative_prompt: Optional[str] = Field(default=None, description="Empty uses a text-free negative prompt for models that use CFG.")
    steps: Optional[int] = Field(default=None, description="Sampling steps; empty uses the model's recipe.")
    cfg_scale: Optional[float] = Field(default=None, description="Guidance scale; empty uses the model's recipe.")
    strength: Optional[float] = Field(default=None, description="How much of the masked area is regenerated (0 to 1); empty uses the recipe, else 1.")
    megapixels: float = Field(default=1.0, gt=0, description="Working size of each crop, in megapixels (FLUX.3 Klein: at most 1).")
    reference: bool = Field(default=True, description="Give editing models the crop as a reference image.")
    lora: Optional[str] = Field(default=None, description="Pick one from the models folder's loras directory or type a path to a .safetensors file, such as a model's few-step LoRA.")
    lora_strength: float = Field(default=1.0, ge=0.0, le=2.0, description="How strongly the LoRA applies; 0 runs without one")


@functools.lru_cache(maxsize=4)
def slot_flags(executable: str, env: tuple[tuple[str, str], ...] = ()) -> dict[str, str]:
    """``sd-server``'s flag for each recipe slot, read from its ``--help``.

    ``env`` is the environment the server launches with: a ROCm build on Linux does not start
    without the ROCm libraries on ``LD_LIBRARY_PATH``, and then prints no help at all. A failure
    is raised (and not cached) rather than read as a release without the flags."""
    try:
        result = subprocess.run(
            [executable, "--help"],
            capture_output=True, text=True, timeout=30, env={**os.environ, **dict(env)},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )  # fmt: skip
        text, error = result.stdout, result.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        text, error = "", str(exc)
    flags = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9_-]*)", text))
    if not flags:
        detail = error.strip().splitlines()[-1] if error.strip() else "it printed nothing"
        raise ProviderUnavailable(f"stable-diffusion.cpp's sd-server did not start ({detail})")
    return {flag[2:].replace("-", "_"): flag for flag in flags}


def flag_for(slot: str, flags: dict[str, str]) -> str:
    if slot in flags:
        return flags[slot]
    if slot == "tae" and "taesd" in flags:
        return flags["taesd"]  # the legacy name of the tiny autoencoder flag
    raise ProviderUnavailable(f"this stable-diffusion.cpp release has no option for the {slot} component; update it in Settings, Runtimes")


def working_size(width: int, height: int, megapixels: float, limit: Optional[float] = None) -> tuple[int, int]:
    """The crop's size scaled to about ``megapixels``, on the model grid; with ``limit``, never
    more than that many megapixels (the grid rounds down instead)."""
    if limit is not None:
        megapixels = min(megapixels, limit)
    scale = math.sqrt(megapixels * 1_000_000 / max(width * height, 1))
    scale = min(scale, MAX_UPSCALE)
    size = (max(GRID, round(width * scale / GRID) * GRID), max(GRID, round(height * scale / GRID) * GRID))
    if limit is not None and size[0] * size[1] > limit * 1_000_000:
        size = (max(GRID, math.floor(width * scale / GRID) * GRID), max(GRID, math.floor(height * scale / GRID) * GRID))
    return size


def sample_params(defaults: dict[str, Any], settings: ProviderSettings) -> dict[str, Any]:
    """``sd-server``'s ``sample_params`` from the recipe defaults and the user's overrides. A
    recipe's fixed schedule (``custom_sigmas``) goes along while the steps are its own."""
    params: dict[str, Any] = {}
    guidance: dict[str, Any] = {}
    if defaults.get("sampling_method"):
        params["sample_method"] = defaults["sampling_method"]
    if defaults.get("scheduler"):
        params["scheduler"] = defaults["scheduler"]
    sigmas = defaults.get("custom_sigmas") or []
    steps = getattr(settings, "steps", None) or defaults.get("steps") or (len(sigmas) - 1 if sigmas else None)
    if steps:
        params["sample_steps"] = int(steps)
    if len(sigmas) > 1 and int(steps or 0) == len(sigmas) - 1:
        params["custom_sigmas"] = [float(sigma) for sigma in sigmas]
    if defaults.get("flow_shift") is not None:
        params["flow_shift"] = float(defaults["flow_shift"])
    cfg_scale = getattr(settings, "cfg_scale", None)
    cfg = cfg_scale if cfg_scale is not None else defaults.get("cfg_scale")
    if cfg is not None:
        guidance["txt_cfg"] = float(cfg)
    if defaults.get("img_cfg_scale") is not None:
        guidance["img_cfg"] = float(defaults["img_cfg_scale"])
    if defaults.get("distilled_guidance") is not None:
        guidance["distilled_guidance"] = float(defaults["distilled_guidance"])
    if guidance:
        params["guidance"] = guidance
    return params


class RecipeProcessor:
    """Requests for ``sd-server``. ``settings`` is ``DiffusionRecipeSettings`` or a narrower set
    (a preset's): what it lacks follows the recipe. ``loras`` are ``sd-server``'s per-request
    ``lora`` entries; ``schedule``, when given, makes each request's sigmas for its size."""

    def __init__(
        self,
        server: SdServer,
        edits: bool,
        defaults: dict[str, Any],
        settings: ProviderSettings,
        loras: Optional[list[dict[str, Any]]] = None,
        megapixel_limit: Optional[float] = None,
        schedule: Optional[Schedule] = None,
    ):
        self.server = server
        self.edits = edits and getattr(settings, "reference", True)
        self.defaults = defaults
        self.settings = settings
        self.loras = loras or []
        self.megapixel_limit = megapixel_limit
        self.schedule = schedule

    def request(self, init_image: Image.Image, mask: Image.Image, prompt: Optional[str] = None) -> dict[str, Any]:
        settings = self.settings
        prompt = prompt or getattr(settings, "prompt", None) or (EDIT_PROMPT if self.edits else FILL_PROMPT)
        cfg_scale, negative_prompt, strength = (getattr(settings, name, None) for name in ("cfg_scale", "negative_prompt", "strength"))
        cfg = cfg_scale if cfg_scale is not None else self.defaults.get("cfg_scale", 1)
        negative = negative_prompt if negative_prompt is not None else ("" if self.edits or float(cfg) <= 1 else FILL_NEGATIVE)
        strength = strength if strength is not None else self.defaults.get("strength", 1.0)
        params = sample_params(self.defaults, settings)
        if self.schedule is not None:
            steps = int(params.get("sample_steps") or 0)
            if steps:
                params["custom_sigmas"] = [float(sigma) for sigma in self.schedule(init_image.width, init_image.height, steps)]
        body: dict[str, Any] = {
            "prompt": prompt,
            "width": init_image.width,
            "height": init_image.height,
            "strength": float(strength),
            "seed": -1,
            "batch_count": 1,
            "init_image": image_b64(init_image),
            "mask_image": image_b64(mask),
            "sample_params": params,
            "output_format": "png",
        }
        if negative:
            body["negative_prompt"] = negative
        if self.edits:
            body["ref_images"] = [image_b64(init_image)]
        if self.loras:
            body["lora"] = self.loras
        return body

    def inference(self, image: Image.Image, mask: np.ndarray, prompt: Optional[str] = None) -> Image.Image:
        if image.size != (mask.shape[1], mask.shape[0]):
            raise ValueError(f"image/mask dimensions differ: image={image.size}, mask={mask.shape[1]}x{mask.shape[0]}")
        if not (mask >= 128).any():
            return image
        width, height = working_size(image.width, image.height, getattr(self.settings, "megapixels", 1.0), self.megapixel_limit)
        init_image = resize_pil(image.convert("RGB"), width, height, LANCZOS3)
        soft_mask = np.asarray(resize_pil(Image.fromarray(mask.astype(np.uint8), "L"), width, height, LANCZOS3))
        native_mask = Image.fromarray(np.where(soft_mask < 128, 0, 255).astype(np.uint8), "L")
        generated = self.server.generate(self.request(init_image, native_mask, prompt))
        if not generated:
            raise RuntimeError("the diffusion model returned no image")
        result = generated[0].convert("RGB")
        if result.size != (width, height):
            result = resize_pil(result, width, height, LANCZOS3)
        blended = Image.fromarray(apply_overlay(soft_mask, np.asarray(init_image), np.asarray(result)), "RGB")
        return resize_pil(blended, image.width, image.height, LANCZOS3)


def _is_text_encoder(installed) -> bool:
    """Installs from before the catalog told text encoders apart (a Qwen3-VL GGUF named after Qwen-Image)."""
    from urakatsu.catalog.support import SupportIndex
    from urakatsu.runtimes.packages import LLAMA_CPP, PackageManager

    if not installed.architecture:
        return False
    support = SupportIndex(PackageManager()).installed(LLAMA_CPP)
    return support is not None and installed.architecture in support.architectures


def _release_torch_cache() -> None:
    """Hands memory PyTorch cached for earlier stages (detection) back to the GPU for sd-server."""
    from urakatsu.runtimes.torch_runtime import release_cache

    release_cache()


@register
class DiffusionRecipeProvider(InpaintingProvider):
    id: ClassVar[str] = "diffusion-model"
    name: ClassVar[str] = "Diffusion model"
    description: ClassVar[str] = "Any image model stable-diffusion.cpp has a recipe for, installed from the Models page."
    runtimes: ClassVar[tuple[str, ...]] = ("diffusion",)
    prompted: ClassVar[bool] = True  # instructed per model: the installed model's recipe ``edits``
    Settings: ClassVar[type[ProviderSettings]] = DiffusionRecipeSettings
    # What a worker takes with each call rather than loading the model with (``Provider.request_settings``).
    request_settings: ClassVar[frozenset[str]] = frozenset({"prompt", "negative_prompt", "steps", "cfg_scale", "strength", "megapixels"})
    # The most megapixels a crop is drawn at, whatever the settings say (``MEGAPIXEL_LIMITS`` by recipe).
    max_megapixels: ClassVar[Optional[float]] = None

    @classmethod
    def accepts(cls, facts) -> Optional[str]:
        """Image models whose stable-diffusion.cpp recipe allows masked image-to-image."""
        if facts.runtime == "diffusion" and facts.recipe is not None and facts.recipe.cleans_pages():
            return "diffusion"
        return None

    def __init__(self, settings=None, runtimes=None, runtime=None):
        super().__init__(settings, runtimes, runtime)
        self._processor: RecipeProcessor | None = None
        self._loaded_recipe: Optional[Recipe] = None

    # -- LoRA, working size, worker ------------------------------------------------------------------

    def _loras(self) -> list[tuple[Path, float]]:
        """LoRA files and strengths every request runs with: the one ``DiffusionRecipeSettings``
        names. Providers with LoRA settings of their own (censor bars, colorization) pass theirs
        to ``sd-server`` themselves."""
        settings = self.settings
        if not isinstance(settings, DiffusionRecipeSettings) or not settings.lora or not settings.lora_strength:
            return []
        path = Path(settings.lora).expanduser()
        if not path.is_file():
            raise ProviderUnavailable(f"{self.name}: the LoRA {path} was not found")
        return [(path, float(settings.lora_strength))]

    def remote_files(self) -> dict[str, Path]:
        """A LoRA picked on this machine goes to the worker (``client.RemoteModel._send_files``)."""
        loras = self._loras()
        return {"lora": loras[0][0]} if loras else {}

    def _megapixel_limit(self, recipe: Optional[Recipe]) -> Optional[float]:
        if self.max_megapixels is not None:
            return self.max_megapixels
        return MEGAPIXEL_LIMITS.get(recipe.id) if recipe is not None else None

    def _schedule(self) -> Optional[Schedule]:
        """Sigmas per request, for a model whose schedule depends on the working size."""
        return None

    def resolve_weights(self, progress=None) -> list[Path]:
        """Every component (and LoRA) of the model the settings pick: a worker downloads them
        ahead of use (``worker.fetch``, a preload of a model that is not loaded yet)."""
        _, _, components = self._components()
        return [self.resolve(source, progress) for _, source in components] + [path for path, _ in self._loras()]

    def _settings_changed(self) -> None:
        """New per-call settings on a worker: the loaded server keeps running, the requests change."""
        if self._processor is not None:
            self._processor = self._processor_for(self._processor.server, self._loaded_recipe)

    def _installed(self):
        """The installed model chosen in settings."""
        from urakatsu.catalog.installed import InstalledModels

        model_id = self.settings.model
        if not model_id:
            raise ProviderUnavailable(f"{self.name}: pick an installed model in Settings, Pipeline (install one from the Models page)")
        installed = InstalledModels(self.store()).get(model_id)
        if installed is None or not installed.recipe:
            raise ProviderUnavailable(f"{self.name}: {model_id} is not an installed stable-diffusion.cpp model")
        if _is_text_encoder(installed):
            raise ProviderUnavailable(
                f"{self.name}: {installed.repo} is a text encoder ({installed.architecture}), not an image model, so it cannot clean pages. "
                "Remove it on the Models page and install a denoiser for its family instead."
            )
        return installed

    def _components(self) -> tuple[str, str, list[tuple[str, WeightSource]]]:
        """The server's name, the recipe id and each component as (slot, weights)."""
        installed = self._installed()
        components = [(f.role, installed.source(f.path)) for f in installed.files if f.role not in ("shard", "file")]
        return installed.id, installed.recipe, components

    def _recipe(self, tag: str, recipe_id: str) -> Recipe:
        from urakatsu.catalog.support import SupportIndex
        from urakatsu.runtimes.packages import STABLE_DIFFUSION_CPP, PackageManager

        support = SupportIndex(PackageManager()).for_tag(STABLE_DIFFUSION_CPP, tag)
        if support is None:  # the release is installed, but what it loads was never read (offline since)
            raise ProviderUnavailable(
                f"Urakatsu has not yet read which models stable-diffusion.cpp {tag} can load; "
                "connect to the internet once so it can read the release's recipes"
            )
        recipe = support.recipe(recipe_id)
        if recipe is None:
            raise ProviderUnavailable(f"stable-diffusion.cpp {tag} has no recipe {recipe_id}; update it in Settings, Runtimes")
        return recipe

    def _server_args(self, device) -> list[str]:
        """Flags beyond the components, placement and memory mapping."""
        args = ["--flash-attn", "on" if device.backend is Backend.CUDA else "off"]
        folders = {str(path.parent) for path, _ in self._loras()}
        if len(folders) > 1:
            raise ProviderUnavailable(f"{self.name}: sd-server reads LoRAs from one folder; put them together")
        return [*args, "--lora-model-dir", folders.pop()] if folders else args

    def _sampler_defaults(self, recipe: Recipe) -> dict[str, Any]:
        return dict(recipe.defaults)

    def _processor_for(self, server: SdServer, recipe: Recipe):
        loras = [{"path": path.name, "multiplier": strength} for path, strength in self._loras()]
        return RecipeProcessor(server, recipe.edits, self._sampler_defaults(recipe), self.settings, loras, self._megapixel_limit(recipe), self._schedule())

    def _load(self) -> None:
        name, recipe_id, components = self._components()
        runtime = self.runtime_instance()
        package = runtime.package()  # installs or updates stable-diffusion.cpp first
        recipe = self._recipe(package.tag, recipe_id)

        flags = slot_flags(str(package.executable), tuple(sorted(runtime.env(package).items())))
        args: list[str] = []
        sizes: list[int] = []
        for slot, source in components:
            path: Path = self.resolve(source)
            sizes.append(path.stat().st_size)
            args += [flag_for(slot, flags), str(path)]
        device = runtime.device
        args += self._server_args(device)
        # When the components do not fit the GPU together, keep them in RAM and move each one
        # in only while it runs (text encoder, then diffusion model, then VAE), as the model
        # docs do: the GPU is shared with the other stages' models and other programs, and
        # placement alone leaves no room for the compute buffers. ``--offload-to-cpu`` pins every
        # weight in RAM and turns ``--auto-fit`` off, so when RAM cannot hold them either (Qwen
        # Image on 16 GB), or the largest would fill the GPU while it runs (Klein 9B Q8 on 12 GB),
        # leave placement to ``--auto-fit``: GPU, then RAM, then disk.
        ram_available = system_profile().ram_available
        total = sum(sizes)
        gpu_free = device.memory_free or device.memory_total
        offload = device.is_accelerator and offload_to_cpu(sizes, gpu_free, ram_available)
        if offload:
            args.append("--offload-to-cpu")
        elif device.is_accelerator and (budget := vram_budget(sizes, gpu_free)) is not None:
            args += ["--max-vram", str(budget)]
        # Memory-mapping only speeds up loading. With offload the weights then live in mapped
        # pages that Windows evicts and re-reads from disk for every image: on a hard drive that
        # was ~5 MB/s and minutes per crop. Read them into RAM once when it fits.
        if not offload or ram_available < 1.2 * total:
            args.append("--mmap")
        _release_torch_cache()
        server = runtime.launch(re.sub(r"[^A-Za-z0-9_.-]+", "-", name)[:60], args)
        self._loaded_recipe = recipe
        self._processor = self._processor_for(server, recipe)
        # An editing model with the crop as its reference follows instructions over the whole crop.
        self.instructed = self.crop_edits = self._processor.edits
        log.info("loaded %s (recipe %s) on %s", name, recipe.id, runtime.device.label())

    def _unload(self) -> None:
        if self._processor is not None:
            self._processor.server.close()
        self._processor = None

    def _inpaint(self, image: Image.Image, mask: np.ndarray) -> Image.Image:
        if self._processor is None:
            raise RuntimeError("the diffusion model is not loaded")
        return self._processor.inference(image.convert("RGB"), mask)

    def _fill(self, image: Image.Image, mask: np.ndarray, prompt: Optional[str]) -> Image.Image:
        if self._processor is None:
            raise RuntimeError("the diffusion model is not loaded")
        return self._processor.inference(image.convert("RGB"), mask, prompt)
