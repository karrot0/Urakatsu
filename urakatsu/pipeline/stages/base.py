"""Stage processor contract.

A stage processor owns the stage logic (what to read from the scene, how
to build the patch). The model it runs is a *provider*, selected by
configuration and bound to a runtime, so any provider of the right kind can be
swapped in without touching stage logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from urakatsu.pipeline.images import ImageCache
from urakatsu.pipeline.scope import Bounds, contains_entity
from urakatsu.providers.base import Provider
from urakatsu.scene import Edit, Generation, Patch, Snapshot
from urakatsu.scene.components import GeneratedOrigin


@dataclass
class InpaintingMask:
    page: str
    png: bytes
    # Generative fill (the canvas's selection + prompt): the fill model repaints one crop
    # around the mask, following ``prompt`` (empty removes). Remove-tool masks are not generative.
    # A run of the decensor stage reads this mask too, as the bars to reconstruct.
    prompt: Optional[str] = None
    generative: bool = False


@dataclass
class StageInput:
    scene: Snapshot
    page: str
    entities: Optional[set[str]]
    region: Optional[Bounds]
    images: ImageCache
    inpainting_mask: Optional[InpaintingMask] = None
    # ``SoundEffectsConfig.mode`` for this run: detection and the sound effects stage read it.
    sound_effects: str = "off"
    # Redo (an Urakatsu addition): stages that skip a page they already did (``done``) do it again,
    # replacing their own results but never what the user edited.
    force: bool = False

    def contains_entity(self, entity: str) -> bool:
        return contains_entity(self.scene, self.page, self.entities, self.region, entity)


class StageProcessor:
    """One stage. ``skip`` is cheap and runs before the provider is loaded."""

    def skip(self, input: StageInput, provider: Provider) -> bool:
        return False

    def done(self, input: StageInput) -> bool:
        """Whether the page already has this stage's results: a skip for that reason (not for
        having nothing to do) is reported as done, and a forced run does the stage again."""
        return False

    async def process(self, input: StageInput, provider: Provider) -> Patch:
        raise NotImplementedError


def generation(producer: str, model: str) -> Generation:
    return Generation(producer=producer, model=model)


def same_model(item: object, provider: Optional[Provider], model: Optional[str] = None) -> bool:
    """Whether ``item`` (an asset or component carrying ``origin``) was produced by ``provider``.

    Returns True when no provider/model is given or when ``item`` has no recorded generating model,
    so a stage only ignores its skip rule when a genuinely different model is selected.
    """
    if provider is None and model is None:
        return True
    origin = getattr(item, "origin", None)
    if not isinstance(origin, GeneratedOrigin):
        return True
    wanted = model if model is not None else getattr(provider, "id", None)
    return wanted is None or origin.generation.model == wanted


def finish(edit: Edit) -> Patch:
    return edit.finish()
