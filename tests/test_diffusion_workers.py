"""Diffusion inpainters on a Urakatsu worker: a Models page install (its components and LoRA),
the settings that travel with each call, and Koharu's pinned edit models (FLUX.3 Klein,
Qwen-Image 2.1 Turbo and Uncensored, Ideogram 4.6 dev). An in-process worker with a fake
``sd-server``: nothing downloads and no GPU runs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from urakatsu.catalog.installed import InstalledFile, InstalledModel, InstalledModels
from urakatsu.catalog.recipes import parse_recipe
from urakatsu.catalog.support import RuntimeSupport, SupportIndex
from urakatsu.core.config import PipelineConfig
from urakatsu.core.registry import Registry
from urakatsu.core.stage import Stage
from urakatsu.core.types import Availability
from urakatsu.providers.base import Provider
from urakatsu.providers.inpainting import diffusion_recipe
from urakatsu.providers.inpainting.diffusion_presets import (
    QWEN_TURBO_SIGMAS,
    UNCENSORED_LORAS,
    Flux3KleinProvider,
    Ideogram46Provider,
    QwenImageTurboProvider,
    QwenImageUncensoredProvider,
    turbo_lora_sigmas,
)
from urakatsu.providers.inpainting.diffusion_recipe import DiffusionRecipeProvider, working_size
from urakatsu.providers.inpainting.flux2_klein import Flux2KleinProvider
from urakatsu.remote import REMOTE
from urakatsu.remote import client as remote_client
from urakatsu.remote.worker import LoadRequest, Worker, create_app, model_id
from urakatsu.runtimes import models_folder
from urakatsu.runtimes.manager import RuntimeManager
from urakatsu.runtimes.store import ModelStore

TOKEN = "t0ken"
TAG = "master-1254-25168e5"
SLOTS = ("diffusion_model", "llm", "llm_vision", "vae", "tae")


def recipe(id: str, name: str, slots: tuple[str, ...], defaults: dict, features=("ref_images",)):
    return parse_recipe({"id": id, "name": name, "slots": [{"id": s, "required": s in ("diffusion_model", "llm")} for s in slots], "defaults": defaults, "features": list(features)})


# The recipes of stable-diffusion.cpp master-1254 (``examples/server/recipes``), as far as these models go.
RECIPES = (
    recipe("flux3-klein", "FLUX.3 Image Klein", ("diffusion_model", "llm", "vae", "tae"), {"sampling_method": "euler", "cfg_scale": 1, "steps": 16}, ("flow_shift", "ref_images")),
    recipe("qwen-image-21-turbo", "Qwen Image 2.1 Turbo", SLOTS, {"sampling_method": "euler", "cfg_scale": 1, "steps": 8, "custom_sigmas": list(QWEN_TURBO_SIGMAS)}),
    recipe("qwen-image-21", "Qwen Image 2.1", SLOTS, {"sampling_method": "euler", "cfg_scale": 1, "steps": 20}, ("flow_shift", "ref_images")),
    recipe("ideogram4-6", "Ideogram 4.6 dev", ("diffusion_model", "llm", "vae"), {"sampling_method": "euler", "scheduler": "logit_normal", "cfg_scale": 1, "steps": 12}),
)


class FakeSdServer:
    def __init__(self, args):
        self.args = list(args)
        self.requests: list[dict] = []
        self.closed = False

    def generate(self, request):
        self.requests.append(request)
        return [Image.new("RGB", (request["width"], request["height"]), (250, 0, 0))]

    def close(self):
        self.closed = True

    def flag(self, name: str) -> str:
        return self.args[self.args.index(name) + 1]


class FakeDiffusionRuntime:
    """The worker's ``diffusion`` runtime: launching records the command line and starts nothing."""

    def __init__(self, device):
        self.device = device
        self.servers: list[FakeSdServer] = []

    def package(self):
        return SimpleNamespace(tag=TAG, executable="sd-server")

    def env(self, package):
        return {}

    def launch(self, name, args):
        self.servers.append(FakeSdServer(args))
        return self.servers[-1]


class SharedClient:
    def __init__(self, client: TestClient):
        self.client = client
        self.posts: list[tuple[str, dict]] = []

    def request(self, method, path, *args, **kwargs):
        if method == "POST":
            self.posts.append((path, dict(kwargs.get("data") or {})))
        return self.client.request(method, path, *args, **kwargs)

    def delete(self, *args, **kwargs):
        return self.client.delete(*args, **kwargs)

    def close(self):
        pass


@pytest.fixture
def sd_worker(tmp_path, monkeypatch):
    """A worker whose store holds every file these models need (as if downloaded), and an app
    with a store of its own."""
    monkeypatch.setattr(models_folder, "_root", tmp_path / "app")  # the app's store
    monkeypatch.setattr(RuntimeManager, "availability", classmethod(lambda cls, name: Availability.yes()))
    monkeypatch.setattr(SupportIndex, "for_tag", lambda self, package, tag: RuntimeSupport("stable-diffusion.cpp", tag, recipes=RECIPES))
    monkeypatch.setattr(diffusion_recipe, "slot_flags", lambda executable, env=(): {s: "--" + s.replace("_", "-") for s in SLOTS})
    monkeypatch.setattr(diffusion_recipe, "system_profile", lambda: SimpleNamespace(ram_available=64 << 30))
    monkeypatch.setattr(diffusion_recipe, "_release_torch_cache", lambda: None)
    monkeypatch.setattr(diffusion_recipe, "_is_text_encoder", lambda installed: False)

    runtimes = RuntimeManager("cpu", ModelStore(tmp_path / "worker", offline=True))
    runtime = FakeDiffusionRuntime(runtimes.device)
    runtimes.runtime = lambda name: runtime
    registry = Registry()
    registry._discovered = True
    for cls in (DiffusionRecipeProvider, Flux2KleinProvider, Flux3KleinProvider, QwenImageTurboProvider, QwenImageUncensoredProvider, Ideogram46Provider):
        registry.add(cls)
    for cls in (Flux3KleinProvider, QwenImageTurboProvider, QwenImageUncensoredProvider, Ideogram46Provider):
        for source in (*cls.weight_sources(), *UNCENSORED_LORAS.values()):
            place(source.local_path(runtimes.store))
    instance = Worker(PipelineConfig(device="cpu"), runtimes, registry)
    with TestClient(create_app(instance, TOKEN)) as http:
        shared = SharedClient(http)

        def factory(url, headers):
            http.headers.clear()
            http.headers.update(headers)
            return shared

        monkeypatch.setattr(remote_client, "client_factory", factory)
        monkeypatch.setattr(remote_client, "POLL_WAIT", 0.05)
        yield SimpleNamespace(worker=instance, runtime=runtime, http=http, shared=shared, store=runtimes.store, tmp=tmp_path)


def place(path: Path, data: bytes = b"weights") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def remote(cls, **settings):
    return cls({"remote_url": "http://worker.test/", "remote_api_key": TOKEN, **settings}, None, REMOTE)


def crop(width=96, height=64):
    image = Image.new("RGB", (width, height), (10, 200, 30))
    mask = np.zeros((height, width), np.uint8)
    mask[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 255
    return image, mask


TURBO_INSTALL = InstalledModel(
    id="someone/Qwen-Image-2.1-Turbo-GGUF:Q4_K_M",
    repo="someone/Qwen-Image-2.1-Turbo-GGUF",
    revision="abc",
    runtime="diffusion",
    family="qwen_image_2.1",
    recipe="qwen-image-21-turbo",
    files=[
        InstalledFile(path="turbo-Q4_K_M.gguf", role="diffusion_model", size=7),
        InstalledFile(path="Qwen3VL-8B-Instruct-Q4_K_M.gguf", role="llm", size=7, repo="Qwen/Qwen3-VL-8B-Instruct-GGUF", revision="r1"),
        InstalledFile(path="vae/qwen_image_2.1_vae_bf16.safetensors", role="vae", size=7, repo="Comfy-Org/Qwen-Image-2.1", revision="r2"),
    ],
)


def install_turbo(sd_worker) -> None:
    """Added on the app's Models page "for workers": only the registry entry, no files here."""
    InstalledModels(ModelStore()).add(TURBO_INSTALL.model_copy(update={"workers_only": True}))
    for file in TURBO_INSTALL.files:  # what the worker downloads when it loads the model
        place(TURBO_INSTALL.source(file.path).local_path(sd_worker.store))


# ---- a Models page install ----------------------------------------------------------------------


async def test_an_installed_diffusion_model_runs_on_a_worker_with_its_components_lora_and_sampler(sd_worker):
    install_turbo(sd_worker)
    lora = place(sd_worker.tmp / "loras" / "detail.safetensors", b"a lora")
    provider = remote(DiffusionRecipeProvider, model=TURBO_INSTALL.id, lora=str(lora), lora_strength=0.75, prompt="Clean it")
    await provider.load()

    # The worker registered the app's install and loaded every component from its own store.
    assert InstalledModels(sd_worker.store).get(TURBO_INSTALL.id) is not None
    (server,) = sd_worker.runtime.servers
    for file in TURBO_INSTALL.files:
        assert server.flag("--" + file.role.replace("_", "-")) == str(TURBO_INSTALL.source(file.path).local_path(sd_worker.store))
    lora_folder = Path(server.flag("--lora-model-dir"))  # the worker's copy of the file sent to it
    assert lora_folder != lora.parent and (lora_folder / lora.name).read_bytes() == b"a lora"
    assert provider.instructed and provider.crop_edits  # the recipe edits, as the worker says

    image, mask = crop()
    result = provider._inpaint(image, mask)
    assert result.size == image.size
    request = server.requests[-1]
    assert request["prompt"] == "Clean it" and request["ref_images"]
    assert request["lora"] == [{"path": "detail.safetensors", "multiplier": 0.75}]
    assert request["sample_params"]["sample_steps"] == 8 and request["sample_params"]["custom_sigmas"] == list(QWEN_TURBO_SIGMAS)

    # Generative fill goes to the worker with its own prompt.
    provider._fill(image, mask, "a starry sky")
    assert server.requests[-1]["prompt"] == "a starry sky"


async def test_changing_the_prompt_or_steps_does_not_load_the_model_on_the_worker_again(sd_worker):
    install_turbo(sd_worker)
    first = remote(DiffusionRecipeProvider, model=TURBO_INSTALL.id, prompt="one")
    await first.load()
    second = remote(DiffusionRecipeProvider, model=TURBO_INSTALL.id, prompt="two", steps=4, megapixels=0.5)
    await second.load()
    assert len(sd_worker.worker.models) == 1 and len(sd_worker.runtime.servers) == 1
    (server,) = sd_worker.runtime.servers

    image, mask = crop(400, 300)
    second._inpaint(image, mask)
    request = server.requests[-1]
    assert request["prompt"] == "two" and request["sample_params"]["sample_steps"] == 4
    assert "custom_sigmas" not in request["sample_params"]  # the fixed schedule is for 8 steps only
    assert request["width"] * request["height"] <= 0.6e6
    path, data = sd_worker.shared.posts[-1]
    assert path.endswith("/inpaint") and json.loads(data["options"])["prompt"] == "two"

    # Two apps on one worker: each call carries its own settings.
    first._inpaint(image, mask)
    assert server.requests[-1]["prompt"] == "one" and server.requests[-1]["sample_params"]["sample_steps"] == 8

    # Changing the model itself (its LoRA) does load it again.
    lora = place(sd_worker.tmp / "loras" / "other.safetensors", b"other")
    third = remote(DiffusionRecipeProvider, model=TURBO_INSTALL.id, lora=str(lora))
    await third.load()
    assert len(sd_worker.runtime.servers) == 2 and sd_worker.runtime.servers[0].closed


async def test_an_app_that_sends_no_options_still_gets_its_settings(sd_worker):
    """An app from before per-call options sends the prompt only when it loads the model."""
    install_turbo(sd_worker)
    body = remote_client.load_request(remote(DiffusionRecipeProvider, model=TURBO_INSTALL.id, prompt="old"))
    first = sd_worker.http.post("/v1/models", json=body, headers={"Authorization": f"Bearer {TOKEN}"}).json()
    body["settings"]["prompt"] = "newer"
    second = sd_worker.http.post("/v1/models", json=body, headers={"Authorization": f"Bearer {TOKEN}"}).json()
    assert first["id"] == second["id"]
    assert sd_worker.worker.models[first["id"]].provider.settings.prompt == "newer"


async def test_a_worker_downloads_every_component_of_an_installed_model_ahead_of_use(sd_worker, monkeypatch):
    InstalledModels(ModelStore()).add(TURBO_INSTALL)
    resolved = []
    monkeypatch.setattr(Provider, "resolve", lambda self, source, progress=None: resolved.append(source) or Path("/x") / source.filename)
    body = remote_client.load_request(remote(DiffusionRecipeProvider, model=TURBO_INSTALL.id))
    await sd_worker.worker.fetch(LoadRequest.model_validate(body))
    assert resolved == [TURBO_INSTALL.source(file.path) for file in TURBO_INSTALL.files]


def test_the_model_id_leaves_out_what_travels_with_each_call():
    per_call = DiffusionRecipeProvider.request_settings
    base = {"model": "m", "prompt": "a", "steps": 4, "lora": "upload:abc/x.safetensors"}
    same = model_id(Stage.INPAINTING, "diffusion-model", {**base, "prompt": "b", "steps": 9}, per_call)
    assert model_id(Stage.INPAINTING, "diffusion-model", base, per_call) == same
    assert model_id(Stage.INPAINTING, "diffusion-model", {**base, "lora": "upload:def/y.safetensors"}, per_call) != same
    assert Flux2KleinProvider.request_settings == {"prompt", "steps", "cfg_scale"}


# ---- Koharu's edit models ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls, sampler",
    [
        (Flux3KleinProvider, {"sample_steps": 16, "flow_shift": 16.0, "sample_method": "euler"}),
        (QwenImageTurboProvider, {"sample_steps": 8, "custom_sigmas": list(QWEN_TURBO_SIGMAS)}),
        (QwenImageUncensoredProvider, {"sample_steps": 8}),
        (Ideogram46Provider, {"sample_steps": 12, "scheduler": "logit_normal"}),
    ],
)
async def test_koharus_edit_models_run_on_a_worker_with_their_pinned_files(sd_worker, cls, sampler):
    provider = remote(cls)
    await provider.load()
    (server,) = sd_worker.runtime.servers
    for slot, source in cls.components:
        assert server.flag("--" + slot.replace("_", "-")) == str(source.local_path(sd_worker.store))
    assert ("--vae-format" in server.args) == (cls is Flux3KleinProvider)
    assert provider.instructed and provider.crop_edits

    image, mask = crop(2400, 1800)  # a large window: drawn at a megapixel at most
    assert provider._inpaint(image, mask).size == image.size
    request = server.requests[-1]
    assert request["width"] * request["height"] <= 1_000_000 and request["width"] % 64 == 0 and request["height"] % 64 == 0
    assert request["ref_images"] and "Remove all the text" in request["prompt"]
    assert {key: request["sample_params"][key] for key in sampler} == sampler
    assert request["sample_params"]["guidance"]["txt_cfg"] == 1.0
    if cls is QwenImageUncensoredProvider:
        lora = UNCENSORED_LORAS["8-step"].local_path(sd_worker.store)
        assert server.flag("--lora-model-dir") == str(lora.parent)
        assert request["lora"] == [{"path": lora.name, "multiplier": 1.0}]
        assert request["sample_params"]["custom_sigmas"] == pytest.approx(turbo_lora_sigmas(request["width"], request["height"], 8))
    else:
        assert "lora" not in request and "--lora-model-dir" not in server.args


def test_qwen_image_uncensored_runs_the_4_step_lora_on_its_own_schedule():
    provider = QwenImageUncensoredProvider({"turbo_lora": "4-step"}, None, "diffusion")
    assert provider.lora_source(provider.settings) == UNCENSORED_LORAS["4-step"]
    provider.resolve = lambda source, progress=None: Path("/models") / source.filename  # nothing downloads
    processor = provider._processor_for(SimpleNamespace(), RECIPES[2])
    assert processor.loras == [{"path": "chatrlabs-omni-turbo-4step-fp32.safetensors", "multiplier": 1.0}]
    request = processor.request(Image.new("RGB", (1024, 1024)), Image.new("L", (1024, 1024)))
    sigmas = request["sample_params"]["custom_sigmas"]
    assert request["sample_params"]["sample_steps"] == 4 and len(sigmas) == 5
    assert sigmas[0] == 1.0 and sigmas[-1] == 0.0 and sigmas == sorted(sigmas, reverse=True)
    assert "flow_shift" not in request["sample_params"]


def test_the_presets_cap_the_working_size_at_a_megapixel():
    with pytest.raises(ValueError):
        Flux3KleinProvider({"megapixels": 2.0}, None, "diffusion")
    for width, height in ((1000, 1001), (3000, 2000), (999, 333), (5000, 700)):
        w, h = working_size(width, height, 1.0, limit=1.0)
        assert w * h <= 1_000_000 and w % 64 == 0 and h % 64 == 0
    assert working_size(1000, 1001, 1.0) == (1024, 1024)  # without a limit the grid may round up


def test_flux3_klein_from_the_models_page_is_capped_too():
    provider = DiffusionRecipeProvider({"model": "x", "megapixels": 2.0}, None, "diffusion")
    processor = provider._processor_for(FakeSdServer([]), RECIPES[0])
    processor.inference(*crop(3000, 2000))
    request = processor.server.requests[-1]
    assert request["width"] * request["height"] <= 1_000_000
    other = provider._processor_for(FakeSdServer([]), RECIPES[3])  # Ideogram from the Models page keeps the setting
    other.inference(*crop(3000, 2000))
    assert other.server.requests[-1]["width"] * other.server.requests[-1]["height"] > 1_500_000


def test_koharus_edit_models_are_pinned_files_not_catalog_choices():
    for cls in (Flux3KleinProvider, QwenImageTurboProvider, QwenImageUncensoredProvider, Ideogram46Provider):
        info = cls.info()
        assert cls.remotable and REMOTE in [r.name for r in info.runtimes]
        assert "model" not in info.settings_schema["properties"] and info.instructed
        assert all(source.revision and len(source.revision) == 40 for source in cls.weight_sources())
        assert cls.accepts(SimpleNamespace(runtime="diffusion", recipe=RECIPES[0], family=None)) is None
