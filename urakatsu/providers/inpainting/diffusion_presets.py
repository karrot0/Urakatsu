"""Koharu's diffusion inpainters, each a pinned set of files for stable-diffusion.cpp.

The edit models Koharu added (``koharu-pipeline/src/stages/inpaint/model.rs``), run like any
catalog diffusion model (``diffusion_recipe``): the components go to ``sd-server`` by their
recipe slot, the sampler follows the recipe of the installed release and Koharu's values over
it, and the crop goes in as the reference image of an edit. Their files download on first use
(on a worker, on the worker), so they need nothing from the Models page.

- FLUX.3 Klein (``flux3_klein``): unsloth's GGUF, the Qwen3-VL 4B text encoder, and the FLUX.2
  small decoder as its VAE; 16 steps with the reference implementation's flow shift of 16
  (sd.cpp's default, 6.93, is the reference's at release).
- Qwen-Image 2.1 Turbo (``qwen_image``): unsloth's GGUF of Turbo on its 8 fixed sigmas.
- Qwen-Image 2.1 Uncensored (``qwen_image_uncensored``): ChatR Labs' Uncensored Omni
  fine-tune with their Turbo LoRA, 8 steps by default. Koharu first ran their 4-step LoRA
  (0.120.0) and moved to the 8-step one (0.121.0): on a cover title and a manga panel the 4-step
  one left lettering or drew speech bubbles. The 4-step one stays a setting. Its schedule is
  2.1's shifted for the working size, without the terminal stretch the LoRA was not distilled
  for (``turbo_lora_sigmas``).
- Ideogram 4.6 dev (``ideogram4_6``): leejet's GGUF, the Qwen3-VL 8B text encoder, and the FLUX.2
  autoencoder from Klein 4B (not gated, as Ideogram's own copy is); 12 Euler steps on the
  logit-normal schedule of its recipe. It needs a stable-diffusion.cpp release with the
  ``ideogram4-6`` recipe (master-1221 or later), which the runtime updater installs unless the runtime is pinned.

Each works on a crop of at most a megapixel, as Koharu draws every edit model's window
(``max_reference_pixels`` since koharu-rs/koharu#2046): past that, a window's tokens and their
attention grow until a small GPU takes minutes a step.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Literal, Optional

from pydantic import Field

from urakatsu.catalog.recipes import Recipe
from urakatsu.core.errors import ProviderUnavailable
from urakatsu.core.registry import register
from urakatsu.providers.base import ProviderSettings
from urakatsu.runtimes.store import HuggingFaceFile

from .diffusion_recipe import DiffusionRecipeProvider, Schedule

# Shared components.
QWEN3_VL_8B, QWEN3_VL_8B_REVISION = "Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96"
QWEN3_VL_8B_TEXT = HuggingFaceFile(QWEN3_VL_8B, "Qwen3VL-8B-Instruct-Q4_K_M.gguf", QWEN3_VL_8B_REVISION)
QWEN3_VL_8B_VISION = HuggingFaceFile(QWEN3_VL_8B, "mmproj-Qwen3VL-8B-Instruct-F16.gguf", QWEN3_VL_8B_REVISION)
QWEN_IMAGE_21_VAE = HuggingFaceFile("Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors", "aacf31a6d48e707f352ecba714cee0680da3479b")

# Turbo's ``sample_sigmas`` and the terminal zero (the ``qwen-image-21-turbo`` recipe's ``custom_sigmas``).
QWEN_TURBO_SIGMAS = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0)
# ChatR Labs' Turbo LoRAs for the Omni fine-tune, by step count.
UNCENSORED_LORAS = {
    "8-step": HuggingFaceFile(
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1", "chatrlabs-omni-turbo-8step-fp32.safetensors", "63a5339deed64c829baef5600c8c199c64d18a58"
    ),
    "4-step": HuggingFaceFile(
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized", "chatrlabs-omni-turbo-4step-fp32.safetensors", "79d823a994650dd1d9ba3222f2950a4cc088570a"
    ),
}


def turbo_lora_sigmas(width: int, height: int, steps: int) -> list[float]:
    """``qwen_image_uncensored::sigmas``: ``np.linspace(1, 1 / steps, steps)`` shifted by
    ``calculate_shift`` of the output's latent tokens (one per 16x16 pixels) in Qwen-Image 2.1's
    scheduler, exponential time shift, then the terminal zero. sd.cpp's own 2.1 schedule also
    stretches it to ``shift_terminal`` 0.02, which the LoRA was not distilled for."""
    base_tokens, max_tokens, base_shift, max_shift = 256.0, 8192.0, 0.5, 0.9
    tokens = float((width // 16) * (height // 16))
    slope = (max_shift - base_shift) / (max_tokens - base_tokens)
    mu = math.exp(tokens * slope + base_shift - slope * base_tokens)
    sigmas = [mu / (mu + (1.0 / (1.0 - step / steps) - 1.0)) for step in range(steps)]
    return [*sigmas, 0.0]


class DiffusionPresetSettings(ProviderSettings):
    prompt: Optional[str] = Field(default=None, description="Instruction for the edit; empty asks the model to remove the text.")
    steps: Optional[int] = Field(default=None, ge=1, description="Sampling steps; empty uses the model's own.")
    megapixels: float = Field(default=1.0, gt=0, le=1.0, description="Working size of each crop, in megapixels: at most 1, as Koharu draws it.")


class QwenUncensoredSettings(DiffusionPresetSettings):
    steps: Optional[int] = Field(default=None, ge=1, description="Sampling steps; empty uses the Turbo LoRA's (8 or 4).")
    turbo_lora: Literal["8-step", "4-step"] = Field(
        default="8-step", description="ChatR Labs' Turbo LoRA. The 4-step one is faster but left lettering or drew speech bubbles in Koharu's tests."
    )


class DiffusionPreset(DiffusionRecipeProvider):
    """A pinned set of components for one stable-diffusion.cpp recipe, with Koharu's sampler."""

    runtimes: ClassVar[tuple[str, ...]] = ("diffusion",)
    prompted: ClassVar[bool] = True
    instructed: ClassVar[bool] = True  # every one edits the crop it gets as a reference image
    crop_edits: ClassVar[bool] = True
    Settings: ClassVar[type[ProviderSettings]] = DiffusionPresetSettings
    request_settings: ClassVar[frozenset[str]] = frozenset({"prompt", "steps", "megapixels"})
    max_megapixels: ClassVar[Optional[float]] = 1.0

    recipe_id: ClassVar[str] = ""
    # (recipe slot, file), in the order sd-server loads them.
    components: ClassVar[tuple[tuple[str, HuggingFaceFile], ...]] = ()
    # Koharu's sampler values over the recipe's.
    overrides: ClassVar[dict[str, Any]] = {}
    # Recipe defaults for when the release's recipes cannot be read (offline before they were cached).
    fallback_defaults: ClassVar[dict[str, Any]] = {}
    server_flags: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def accepts(cls, facts) -> Optional[str]:
        return None  # pinned files only; catalog models run on Diffusion model

    @classmethod
    def uses_catalog(cls) -> bool:
        return False  # so Settings shows no installed model to pick

    @classmethod
    def lora_source(cls, settings: Optional[ProviderSettings] = None) -> Optional[HuggingFaceFile]:
        return None

    @classmethod
    def weight_sources(cls, runtime=None):
        lora = cls.lora_source()
        return tuple(source for _, source in cls.components) + ((lora,) if lora is not None else ())

    def _components(self):
        return self.id, self.recipe_id, list(self.components)

    def _loras(self):
        source = self.lora_source(self.settings)
        return [(self.resolve(source), 1.0)] if source is not None else []  # at strength 1, as the model card loads it

    def remote_files(self):
        return {}  # the worker downloads the pinned files itself

    def _recipe(self, tag: str, recipe_id: str) -> Recipe:
        """The release's recipe; Koharu's values when its recipes were never read. A release that
        was read and has no such recipe cannot load the model."""
        from urakatsu.catalog.support import SupportIndex
        from urakatsu.runtimes.packages import STABLE_DIFFUSION_CPP, PackageManager

        support = SupportIndex(PackageManager()).for_tag(STABLE_DIFFUSION_CPP, tag)
        if support is None:
            return Recipe(id=recipe_id, name=self.name, features=frozenset({"ref_images"}), defaults=tuple(sorted(self.fallback_defaults.items())))
        recipe = support.recipe(recipe_id)
        if recipe is None:
            # The runtime updater moves to each new release on its own, so an old release here is
            # either pinned or not updated yet (offline, or the check has not run).
            pinned = PackageManager().pin(STABLE_DIFFUSION_CPP)
            hint = (
                f"it is pinned to {pinned} in Settings, Runtimes; unpin it to get the newest release"
                if pinned
                else "it updates to the newest release on its own while online, or update it now in Settings, Runtimes"
            )
            raise ProviderUnavailable(f"stable-diffusion.cpp {tag} cannot run {self.name} (it has no {recipe_id} recipe); {hint}")
        return recipe

    def _sampler_defaults(self, recipe: Recipe) -> dict[str, Any]:
        return {**dict(recipe.defaults), **self.overrides}

    def _server_args(self, device) -> list[str]:
        return [*super()._server_args(device), *self.server_flags]


@register
class Flux3KleinProvider(DiffusionPreset):
    id: ClassVar[str] = "flux3-klein"
    name: ClassVar[str] = "FLUX.3 Klein"
    description: ClassVar[str] = "FLUX.3 Image Klein edits each crop (stable-diffusion.cpp), at most a megapixel, as in Koharu."
    recipe_id = "flux3-klein"
    components = (
        ("diffusion_model", HuggingFaceFile("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-UD-Q4_K_XL.gguf", "12ef13ce920d53f45fe805093910c899668b9e76")),
        ("llm", HuggingFaceFile("Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen3VL-4B-Instruct-Q4_K_M.gguf", "1cd86afb9a95c410a6038ab3b40d8b578c892266")),
        ("vae", HuggingFaceFile("black-forest-labs/FLUX.2-small-decoder", "full_encoder_small_decoder.safetensors", "a3efc24f613ef42d9428af62fdbd6f5fd8856c4a")),
    )
    # ``FLOW_SHIFT``: the reference's since 62e90b9; sd.cpp's default is the one at release.
    overrides = {"flow_shift": 16.0}
    fallback_defaults = {"sampling_method": "euler", "cfg_scale": 1, "steps": 16}
    server_flags = ("--vae-format", "flux2")  # Koharu's ``VaeFormat::Flux2`` for the FLUX.2 autoencoder


@register
class QwenImageTurboProvider(DiffusionPreset):
    id: ClassVar[str] = "qwen-image-turbo"
    name: ClassVar[str] = "Qwen-Image 2.1 Turbo"
    description: ClassVar[str] = "Qwen-Image 2.1 Turbo edits each crop in 8 steps (stable-diffusion.cpp), as in Koharu."
    recipe_id = "qwen-image-21-turbo"
    components = (
        ("diffusion_model", HuggingFaceFile("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf", "bd53e520a64472adaff780da0b2f2d7eb1605e30")),
        ("llm", QWEN3_VL_8B_TEXT),
        ("llm_vision", QWEN3_VL_8B_VISION),
        ("vae", QWEN_IMAGE_21_VAE),
    )
    fallback_defaults = {"sampling_method": "euler", "cfg_scale": 1, "steps": 8, "custom_sigmas": list(QWEN_TURBO_SIGMAS)}


@register
class QwenImageUncensoredProvider(DiffusionPreset):
    id: ClassVar[str] = "qwen-image-uncensored"
    name: ClassVar[str] = "Qwen-Image 2.1 Uncensored"
    description: ClassVar[str] = "ChatR Labs' Uncensored Omni fine-tune of Qwen-Image 2.1 with their Turbo LoRA (stable-diffusion.cpp), as in Koharu."
    Settings: ClassVar[type[ProviderSettings]] = QwenUncensoredSettings
    recipe_id = "qwen-image-21"
    components = (
        ("diffusion_model", HuggingFaceFile("chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized", "qwen-image-2.1-step90000-Q4_K_M.gguf", "79d823a994650dd1d9ba3222f2950a4cc088570a")),
        ("llm", QWEN3_VL_8B_TEXT),
        ("llm_vision", QWEN3_VL_8B_VISION),
        ("vae", QWEN_IMAGE_21_VAE),
    )
    fallback_defaults = {"sampling_method": "euler", "cfg_scale": 1}

    @classmethod
    def lora_source(cls, settings: Optional[ProviderSettings] = None) -> Optional[HuggingFaceFile]:
        return UNCENSORED_LORAS[getattr(settings, "turbo_lora", None) or "8-step"]

    def _sampler_defaults(self, recipe: Recipe) -> dict[str, Any]:
        # No guidance, the LoRA's steps, and its own schedule (``_schedule``) over 2.1's.
        steps = 4 if self.settings.turbo_lora == "4-step" else 8
        defaults = {key: value for key, value in recipe.defaults if key not in ("flow_shift", "scheduler", "custom_sigmas")}
        return {**defaults, "sampling_method": "euler", "cfg_scale": 1, "steps": steps}

    def _schedule(self) -> Optional[Schedule]:
        return turbo_lora_sigmas


@register
class Ideogram46Provider(DiffusionPreset):
    id: ClassVar[str] = "ideogram-4.6"
    name: ClassVar[str] = "Ideogram 4.6 dev"
    description: ClassVar[str] = "Ideogram 4.6 dev edits each crop in 12 steps (stable-diffusion.cpp), as in Koharu."
    recipe_id = "ideogram4-6"
    components = (
        ("diffusion_model", HuggingFaceFile("leejet/Ideogram-4.6-dev-GGUF", "ideogram_4.6-Q4_K_M.gguf", "b04f25e3dbe125cfbcd83d4eeea372eef9ebd70b")),
        ("llm", QWEN3_VL_8B_TEXT),  # it reads only text, so the vision projector stays out
        ("vae", HuggingFaceFile("black-forest-labs/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors", "e7b7dc27f91deacad38e78976d1f2b499d76a294")),
    )
    # No ``--vae-format``: naming the VAE FLUX.2's would normalize the latents with FLUX.2's
    # statistics rather than 4.6's, which sd.cpp keys on the denoiser.
    fallback_defaults = {"sampling_method": "euler", "scheduler": "logit_normal", "cfg_scale": 1, "steps": 12}
