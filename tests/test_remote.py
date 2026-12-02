"""The remote runtime (a worker running providers for another app), the cloud runtime (the same
client against Urakatsu Cloud), and attached servers."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from urakatsu.core.config import PipelineConfig
from urakatsu.core.errors import OutOfMemory, ProviderUnavailable, is_out_of_memory
from urakatsu.core.registry import Registry
from urakatsu.core.results import LayoutDetection, LayoutDetections, LayoutMask
from urakatsu.core.stop import StopToken, StoppedError, stopping
from pathlib import Path
from typing import Optional

from pydantic import Field

from urakatsu.providers.base import (
    CensorDetectionProvider,
    ColorizationProvider,
    DecensorProvider,
    DetectionProvider,
    InpaintingProvider,
    OcrProvider,
    ProviderSettings,
    TranslationProvider,
)
from urakatsu.providers.translation.backend import TranslationContext, TranslationRequest, TranslationTerm
from urakatsu.providers.translation.base import TranslatorProvider
from urakatsu.core.config import save_config
from urakatsu.remote import CLOUD, REMOTE, client as remote_client, cloud, wire
from urakatsu.remote.worker import Worker, create_app
from urakatsu.runtimes.manager import RuntimeManager

TOKEN = "s3cret"


class EchoDetector(DetectionProvider):
    id = "echo-detector"
    name = "Echo detector"
    loads = 0

    def _load(self):
        type(self).loads += 1

    def _detect(self, image):
        pixels = (np.asarray(image.convert("L")) < 128).astype(np.uint8)[10:30, 5:25]
        mask = LayoutMask(x=5, y=10, width=20, height=20, pixels=pixels)
        return LayoutDetections(image.width, image.height, [LayoutDetection(1, "text", 0.875, (5.0, 10.0, 25.0, 30.0), int(pixels.sum()), mask)])


class EchoOcr(OcrProvider):
    id = "echo-ocr"
    name = "Echo OCR"

    def _recognize(self, crops):
        return [f"{crop.width}x{crop.height}:{crop.mode}" for crop in crops]


class EchoInpainter(InpaintingProvider):
    id = "echo-inpainter"
    name = "Echo inpainter"
    prompted = True

    def _inpaint(self, image, mask):
        pixels = np.asarray(image.convert("RGB")).copy()
        pixels[mask != 0] = 255 - pixels[mask != 0]
        return Image.fromarray(pixels)

    def _fill(self, image, mask, prompt):
        pixels = np.asarray(image.convert("RGB")).copy()
        pixels[mask != 0] = len(prompt or "")
        return Image.fromarray(pixels)


class SlowOcr(OcrProvider):
    """Takes longer than a poll waits, as a diffusion model on a notebook GPU takes longer than a tunnel keeps a request."""

    id = "slow-ocr"
    name = "Slow OCR"
    seconds = 0.4

    def _recognize(self, crops):
        time.sleep(self.seconds)
        return ["slow" for _ in crops]


class ExhaustedInpainter(InpaintingProvider):
    id = "exhausted-inpainter"
    name = "Exhausted inpainter"

    def _inpaint(self, image, mask):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")


class LocalTranslator(TranslationProvider):
    id = "local-translator"


class EchoLlm(TranslatorProvider):
    """A language model a worker can run: echoes what reached it."""

    id = "echo-llm"
    name = "Echo LLM"
    remotable = True

    def _remote_methods(self, remote):
        async def translate(request, generation):
            return await asyncio.to_thread(remote.translate, request, generation)

        return {"_translate": translate}

    async def _translate(self, request, generation):
        image = f"{request.image.width}x{request.image.height}" if request.image is not None else "none"
        extra = f"{len(request.context)}:{request.glossary[0].note}:{sorted(request.sound_effects)}:{request.source_language.tag}"
        return [f"{segment}>{request.target_language.tag}|{image}|t={generation.temperature}|{extra}" for segment in request.segments]


class EchoBarDetector(CensorDetectionProvider):
    id = "echo-bar-detector"
    name = "Echo bar detector"

    def _detect_censorship(self, image):
        mask = np.zeros((image.height, image.width), np.uint8)
        mask[5:15, 10:30] = 255
        mask[15, 10:30] = 128  # a soft edge, kept as the reconstruction's alpha
        return mask


class EchoDecensor(DecensorProvider):
    id = "echo-decensor"
    name = "Echo decensor"

    def _reconstruct(self, image, mask, white):
        pixels = np.asarray(image.convert("RGB")).copy()
        pixels[mask > 0] = 250 if white else 3
        return Image.fromarray(pixels)


class LoraSettings(ProviderSettings):
    lora: Optional[str] = Field(default=None)
    reference: Optional[str] = Field(default=None)


class EchoColorizer(ColorizationProvider):
    """Tints the page by its LoRA file's first byte, and copies a reference's corner color."""

    id = "echo-colorizer"
    name = "Echo colorizer"
    Settings = LoraSettings

    def remote_files(self):
        return {"lora": Path(self.settings.lora)} if self.settings.lora else {}

    def reference_image(self):
        return Image.open(self.settings.reference).convert("RGB") if self.settings.reference else None

    def _colorize(self, image, reference=None):
        pixels = np.asarray(image.convert("RGB")).copy()
        pixels[..., 0] = Path(self.settings.lora).read_bytes()[0] if self.settings.lora else 0
        if reference is not None:
            pixels[..., 2] = reference.getpixel((0, 0))[2]
        return Image.fromarray(pixels)


def page() -> Image.Image:
    rng = np.random.default_rng(7)
    return Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8), "RGB")


class SharedClient:
    """One in-process worker connection for every ``RemoteModel``; closing it is a no-op."""

    def __init__(self, client: TestClient):
        self.client = client
        self.requests: list[tuple[str, str]] = []

    def request(self, method, path, *args, **kwargs):
        self.requests.append((method, path))
        return self.client.request(method, path, *args, **kwargs)

    def delete(self, *args, **kwargs):
        return self.client.delete(*args, **kwargs)

    def close(self):
        pass


@pytest.fixture
def worker(monkeypatch):
    registry = Registry()
    registry._discovered = True
    for cls in (EchoDetector, EchoOcr, SlowOcr, EchoInpainter, ExhaustedInpainter, EchoBarDetector, EchoDecensor, EchoColorizer, EchoLlm):
        registry.add(cls)
    instance = Worker(PipelineConfig(device="cpu"), RuntimeManager("cpu"), registry)
    with TestClient(create_app(instance, TOKEN)) as http:
        sent: list[dict] = []
        shared = SharedClient(http)

        def factory(url, headers):
            sent.append(headers)
            http.headers.clear()
            http.headers.update(headers)
            return shared

        monkeypatch.setattr(remote_client, "client_factory", factory)
        monkeypatch.setattr(remote_client, "POLL_WAIT", 0.05)
        instance.shared = shared
        yield instance, http, sent


def remote(cls, **settings):
    return cls({"remote_url": "http://worker.test/", "remote_api_key": TOKEN, **settings}, None, REMOTE)


# ---- declaration -----------------------------------------------------------------------------


def test_vision_providers_declare_remote_but_never_default_to_it():
    assert EchoOcr.runtimes_declared() == (REMOTE, CLOUD)
    assert EchoOcr.default_runtime() is None
    info = EchoInpainter.info()
    assert [r.name for r in info.runtimes] == [REMOTE, CLOUD]
    assert info.settings_schema["properties"]["remote_url"]["runtimes"] == [REMOTE]
    assert REMOTE not in LocalTranslator.runtimes_declared() and CLOUD not in LocalTranslator.runtimes_declared()
    assert "remote_url" not in LocalTranslator.info().settings_schema.get("properties", {})


# ---- wire --------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_images_cross_the_wire_unchanged(mode):
    image = page().convert(mode)
    back = wire.decode_image(wire.encode_image(image))
    assert back.mode == mode and np.array_equal(np.asarray(back), np.asarray(image))


@pytest.mark.parametrize("dtype", [np.uint8, np.bool_, np.float32])
def test_arrays_keep_dtype_and_values(dtype):
    array = (np.arange(35).reshape(5, 7) % 3).astype(dtype)
    back = wire.decode_array(wire.encode_array(array))
    assert back.dtype == array.dtype and np.array_equal(back, array)


def test_detections_round_trip():
    original = EchoDetector()._detect(page())
    back = wire.decode_detections(json.loads(json.dumps(wire.encode_detections(original))))
    assert back.image_width == 64 and back.image_height == 48
    (a,), (b,) = original.detections, back.detections
    assert (a.label_id, a.label, a.score, a.bbox, a.area) == (b.label_id, b.label, b.score, b.bbox, b.area)
    assert np.array_equal(a.mask.pixels, b.mask.pixels) and (a.mask.x, a.mask.y) == (b.mask.x, b.mask.y)


# ---- worker round trips -----------------------------------------------------------------------


async def test_remote_providers_match_local_runs(worker):
    _, _, sent = worker
    image = page()
    mask = np.zeros((48, 64), np.uint8)
    mask[8:20, 10:40] = 255

    detector = remote(EchoDetector)
    await detector.load()
    assert detector.loaded and sent[-1] == {"Authorization": f"Bearer {TOKEN}"}
    got = await detector.detect(image)
    want = EchoDetector()._detect(image)
    assert np.array_equal(got.detections[0].mask.pixels, want.detections[0].mask.pixels)

    ocr = remote(EchoOcr)
    await ocr.load()
    assert await ocr.recognize([image, image.convert("L").crop((0, 0, 9, 5))]) == ["64x48:RGB", "9x5:L"]
    assert await ocr.recognize([]) == []

    inpainter = remote(EchoInpainter)
    await inpainter.load()
    assert inpainter.instructed is False and inpainter.crop_edits is False  # what the worker's loaded model says
    # The stage calls these synchronously, per tile.
    assert np.array_equal(np.asarray(inpainter._inpaint(image, mask)), np.asarray(EchoInpainter()._inpaint(image, mask)))
    filled = np.asarray(inpainter._fill(image, mask, "abc"))
    assert (filled[8:20, 10:40] == 3).all() and np.array_equal(filled[30:], np.asarray(image)[30:])
    assert inpainter.unload() and not inpainter.loaded


async def test_censor_bars_are_found_and_reconstructed_on_a_worker(worker):
    image = page()
    detector = remote(EchoBarDetector)
    await detector.load()
    mask = await detector.detect_censorship(image)
    assert mask.dtype == np.uint8 and np.array_equal(mask, EchoBarDetector()._detect_censorship(image))

    decensor = remote(EchoDecensor)
    await decensor.load()
    # The stage calls it synchronously, once per group of bars.
    for white in (False, True):
        assert np.array_equal(np.asarray(decensor._reconstruct(image, mask, white)), np.asarray(EchoDecensor()._reconstruct(image, mask, white)))


async def test_a_colorizer_runs_on_a_worker_with_its_lora_and_reference(worker, tmp_path, monkeypatch):
    instance, _, _ = worker
    monkeypatch.setattr(remote_client, "UPLOAD_PART", 5)  # several parts, as a large LoRA over a tunnel
    lora = tmp_path / "here" / "color.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(bytes([77]) + b"lora weights")
    reference = tmp_path / "reference.png"
    Image.new("RGB", (8, 8), (0, 0, 201)).save(reference)

    colorizer = remote(EchoColorizer, lora=str(lora), reference=str(reference))
    await colorizer.load()
    (model,) = instance.models.values()
    copy = Path(model.provider.settings.lora)
    assert copy != lora and copy.read_bytes() == lora.read_bytes() and copy.name == lora.name
    assert model.provider.settings.reference == str(reference)  # never opened there: the image travels with the page

    pixels = np.asarray(await colorizer.colorize(page()))
    assert (pixels[..., 0] == 77).all() and (pixels[..., 2] == 201).all()


async def test_a_file_the_worker_has_is_not_sent_again(worker, tmp_path):
    instance, _, _ = worker
    lora = tmp_path / "color.safetensors"
    lora.write_bytes(b"\x05 weights")
    first = remote(EchoColorizer, lora=str(lora))
    await first.load()
    first.unload()
    instance.shared.requests.clear()
    second = remote(EchoColorizer, lora=str(lora))
    await second.load()
    assert not [path for method, path in instance.shared.requests if method == "PUT"]


def test_the_worker_refuses_a_damaged_or_misplaced_file(worker):
    instance, http, _ = worker
    data = b"some weights"
    digest = remote_client.hashlib.sha256(data).hexdigest()
    wrong = remote_client.hashlib.sha256(b"other").hexdigest()
    headers = {"Authorization": f"Bearer {TOKEN}"}
    assert http.put(f"/v1/files/{wrong}", params={"name": "x.safetensors", "size": len(data), "offset": 0}, content=data, headers=headers).status_code == 400
    assert http.get(f"/v1/files/{wrong}", headers=headers).json() == {"received": 0, "complete": False}
    assert http.put(f"/v1/files/{digest}", params={"name": "../x", "size": len(data), "offset": 0}, content=data, headers=headers).status_code == 400
    assert http.put(f"/v1/files/{digest}", params={"name": "x.safetensors", "size": len(data), "offset": 4}, content=data[4:], headers=headers).status_code == 400
    assert http.get("/v1/files/not-a-digest", headers=headers).status_code == 400
    sent = http.put(f"/v1/files/{digest}", params={"name": "x.safetensors", "size": len(data), "offset": 0}, content=data, headers=headers).json()
    assert sent == {"received": len(data), "complete": True}


def test_a_load_naming_a_file_never_sent_is_refused(worker):
    _, http, _ = worker
    body = {"stage": "colorization", "provider": "echo-colorizer", "settings": {"lora": "upload:" + "0" * 64 + "/x.safetensors"}}
    response = http.post("/v1/models", json=body, headers={"Authorization": f"Bearer {TOKEN}"})
    assert response.status_code == 400 and "was not sent" in response.json()["error"]


async def test_a_worker_without_the_provider_is_reported_as_outdated(worker, monkeypatch):
    instance, _, _ = worker
    original = instance.info

    def older():
        info = original()
        info["providers"] = [entry for entry in info["providers"] if entry["stage"] != "colorization"]
        return info

    monkeypatch.setattr(instance, "info", older)
    with pytest.raises(ProviderUnavailable, match="update Urakatsu on the worker"):
        await remote(EchoColorizer).load()


async def test_settings_reach_the_worker_without_the_connection(worker):
    instance, _, _ = worker
    provider = remote(EchoDetector, model=None)
    await provider.load()
    (model,) = instance.models.values()
    dumped = model.provider.settings.model_dump()
    assert dumped["remote_url"] is None and dumped["remote_api_key"] is None
    assert model.provider.runtime_name is None  # the worker's own choice, never remote


async def test_same_model_is_shared_and_another_for_the_stage_replaces_it(worker):
    instance, _, _ = worker
    first, second = remote(EchoOcr), remote(EchoOcr)
    await first.load()
    await second.load()
    assert len(instance.models) == 1 and first._remote.model_id == second._remote.model_id


async def test_wrong_token_is_refused(worker):
    provider = EchoOcr({"remote_url": "http://worker.test", "remote_api_key": "nope"}, None, REMOTE)
    with pytest.raises(ProviderUnavailable, match="token"):
        await provider.load()


async def test_missing_url_says_where_to_set_it(worker, monkeypatch):
    monkeypatch.delenv(remote_client.URL_ENV, raising=False)
    # No address of its own and no workers in Settings, Workers.
    with pytest.raises(ProviderUnavailable, match="Settings, Workers, or set this model's Worker URL"):
        await EchoOcr({}, None, REMOTE).load()


async def test_a_lost_model_is_loaded_again(worker):
    _, http, _ = worker
    EchoDetector.loads = 0
    provider = remote(EchoDetector)
    await provider.load()
    assert http.delete(f"/v1/models/{provider._remote.model_id}").status_code == 204  # the worker swapped it out
    result = await provider.detect(page())
    assert len(result.detections) == 1 and EchoDetector.loads == 2


async def test_worker_out_of_memory_reaches_the_pipeline_as_such(worker):
    provider = remote(ExhaustedInpainter)
    await provider.load()
    with pytest.raises(OutOfMemory) as raised:
        provider._inpaint(page(), np.ones((48, 64), np.uint8))
    assert is_out_of_memory(raised.value)


def _request(image=None) -> TranslationRequest:
    return TranslationRequest(
        segments=["こんにちは", "ドン"],
        target_language="en-US",
        source_language="ja",
        context=[TranslationContext("前", "before")],
        glossary=[TranslationTerm("先輩", "senpai", "keep it")],
        sound_effects=frozenset({1}),
        image=image,
    )


def test_a_translation_request_crosses_the_wire_whole():
    original = _request()
    back = TranslationRequest.from_json(json.loads(json.dumps(original.to_json())))
    assert back == original


async def test_a_language_model_translates_on_a_worker(worker):
    instance, _, _ = worker
    translator = remote(EchoLlm, translation={"generation": {"temperature": 0.3}})
    await translator.load()
    texts = await translator.translate(_request(page()))
    assert texts == [
        "こんにちは>en-US|64x48|t=0.3|1:keep it:[1]:ja-JP",
        "ドン>en-US|64x48|t=0.3|1:keep it:[1]:ja-JP",
    ]
    assert await translator.translate(_request()) == [t.replace("64x48", "none") for t in texts]
    assert "echo-llm" in [p["id"] for p in instance.info()["providers"]]


def test_a_worker_does_not_run_hosted_translation_services():
    from urakatsu.providers.translation.remote.openai_compatible import OpenAiCompatibleTranslator
    from urakatsu.remote.worker import LoadRequest

    registry = Registry()
    registry._discovered = True
    registry.add(EchoLlm)
    registry.add(OpenAiCompatibleTranslator)
    instance = Worker(PipelineConfig(device="cpu"), RuntimeManager("cpu"), registry)
    assert [p["id"] for p in instance.info()["providers"]] == ["echo-llm"]
    with pytest.raises(ValueError, match="hosted service"):
        asyncio.run(instance.load(LoadRequest(stage="translation", provider=OpenAiCompatibleTranslator.id)))


def test_the_local_llm_sends_a_worker_only_its_model_and_installed_entry(monkeypatch):
    from urakatsu.providers.translation.local import LocalTranslator as Llm

    assert REMOTE in Llm.runtimes_declared()
    provider = Llm({"translation": {"model": {"model": "gemma4-12b-it"}, "instructions": "Keep honorifics", "target_language": "fr-FR"}}, None, REMOTE)
    assert provider.worker_settings() == {"translation": {"model": provider.settings.translation.model.model_dump(mode="json")}}
    assert provider.installed_model() is None  # a built-in model: the worker knows it
    other = Llm({"translation": {"model": {"model": "someone/Some-GGUF:Q8_0"}}}, None, REMOTE)
    assert other.installed_model() == "someone/Some-GGUF:Q8_0"


async def test_unknown_provider_fails_the_load(worker):
    class Missing(OcrProvider):
        id = "not-on-the-worker"

    with pytest.raises(ProviderUnavailable, match="not-on-the-worker"):
        await remote(Missing).load()


# ---- attached servers ---------------------------------------------------------------------------


def _png_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def fake_llama(seen: list[httpx.Request]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/props":
            return httpx.Response(200, json={"media_marker": "<m>", "modalities": {"vision": True}})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": []})
        if request.url.path == "/completion":
            return httpx.Response(200, json={"content": "こんにちは"})
        return httpx.Response(404)

    return httpx.MockTransport(handle)


def fake_sd(seen: list[dict]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/sdcpp/v1/models/status":
            return httpx.Response(200, json={"state": "ready"})
        if request.url.path == "/sdcpp/v1/capabilities":
            return httpx.Response(200, json={"preview_modes": []})
        if request.url.path == "/sdcpp/v1/img_gen":
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job"})
        if request.url.path == "/sdcpp/v1/jobs/job":
            body = seen[-1]
            image = Image.new("RGB", (body["width"], body["height"]), "gray")
            return httpx.Response(200, json={"status": "completed", "result": {"images": [{"index": 0, "b64_json": _png_b64(image)}]}})
        return httpx.Response(404)

    return httpx.MockTransport(handle)


async def test_paddle_ocr_uses_an_attached_llama_server(monkeypatch):
    from urakatsu.providers.ocr import paddle_ocr_vl
    from urakatsu.runtimes.llama import LlamaServer

    seen: list[httpx.Request] = []
    original = LlamaServer.attach.__func__
    monkeypatch.setattr(paddle_ocr_vl.LlamaServer, "attach", classmethod(lambda cls, url, key=None: original(cls, url, key, fake_llama(seen))))
    provider = paddle_ocr_vl.PaddleOcrVlProvider({"server_url": "https://colab.example/", "server_api_key": "k"}, None, "llama")
    assert provider.attached()
    await provider.load()  # offline and without llama.cpp: nothing is installed or downloaded
    assert await provider.recognize([Image.new("RGB", (40, 20), "white")]) == ["こんにちは"]
    completion = next(r for r in seen if r.url.path == "/completion")
    assert completion.headers["authorization"] == "Bearer k"
    assert "<m>" in json.loads(completion.content)["prompt"]["prompt_string"]
    provider.unload()


def test_server_url_counts_only_on_its_runtime():
    from urakatsu.providers.ocr.paddle_ocr_vl import PaddleOcrVlProvider

    assert not PaddleOcrVlProvider({"server_url": "http://x"}, None, "torch").attached()
    assert not PaddleOcrVlProvider({"server_url": "  "}, None, "llama").attached()


async def test_flux2_klein_uses_an_attached_sd_server(monkeypatch):
    from urakatsu.providers.inpainting import flux2_klein
    from urakatsu.runtimes.diffusion import SdServer

    seen: list[dict] = []
    original = SdServer.attach.__func__
    monkeypatch.setattr(flux2_klein.SdServer, "attach", classmethod(lambda cls, url, key=None: original(cls, url, key, fake_sd(seen))))
    provider = flux2_klein.Flux2KleinProvider({"server_url": "http://gpu-box:1234"}, None, "diffusion")
    await provider.load()
    mask = np.zeros((64, 96), np.uint8)
    mask[16:48, 16:80] = 255
    result = provider._inpaint(Image.new("RGB", (96, 64), "white"), mask)
    assert result.size == (96, 64) and seen[0]["prompt"] == provider.settings.prompt
    assert seen[0]["sample_params"]["sample_steps"] == 4 and seen[0]["sample_params"]["guidance"]["txt_cfg"] == 1.0
    provider.unload()


@pytest.mark.parametrize("module, cls", [("flux2_klein", "Flux2KleinProvider"), ("rorem_mixed", "RoremMixedProvider")])
async def test_diffusion_inpainters_send_the_steps_and_guidance_set(monkeypatch, module, cls):
    import importlib

    from urakatsu.runtimes.diffusion import SdServer

    provider_module = importlib.import_module(f"urakatsu.providers.inpainting.{module}")
    seen: list[dict] = []
    original = SdServer.attach.__func__
    monkeypatch.setattr(provider_module.SdServer, "attach", classmethod(lambda c, url, key=None: original(c, url, key, fake_sd(seen))))
    provider = getattr(provider_module, cls)({"server_url": "http://gpu-box:1234", "steps": 7, "cfg_scale": 2.5}, None, "diffusion")
    await provider.load()
    mask = np.zeros((64, 96), np.uint8)
    mask[16:48, 16:80] = 255
    provider._inpaint(Image.new("RGB", (96, 64), "white"), mask)
    params = seen[0]["sample_params"]
    assert params["sample_steps"] == 7 and params["guidance"]["txt_cfg"] == 2.5
    if "custom_sigmas" in params:  # FLUX.2: the schedule follows the step count
        assert len(params["custom_sigmas"]) == 8
    provider.unload()


def test_attached_server_reports_an_unreachable_address(monkeypatch):
    from urakatsu.core.errors import ModelLoadError
    from urakatsu.runtimes import server_process

    monkeypatch.setattr(server_process, "ATTACH_TIMEOUT", 0.0)
    refuse = httpx.MockTransport(lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused")))
    with pytest.raises(ModelLoadError, match="refused"):
        server_process.AttachedServer("sd-server", "http://nowhere:1", lambda c: c.get("/").status_code == 200, transport=refuse)
    with pytest.raises(ModelLoadError, match="http"):
        server_process.AttachedServer("sd-server", "nowhere:1", lambda c: True)


async def test_a_call_longer_than_a_poll_is_waited_for_in_short_requests(worker):
    instance, _, _ = worker
    provider = remote(SlowOcr)
    await provider.load()
    started = len(instance.shared.requests)
    assert await provider.recognize([page()]) == ["slow"]
    calls = instance.shared.requests[started:]
    polls = [path for method, path in calls if method == "GET" and path.startswith("/v1/jobs/") and not path.endswith("/result")]
    assert calls[0][1].endswith("/recognize") and calls[-1][1].endswith("/result")
    assert len(polls) >= 2  # each poll returned after POLL_WAIT while the model was still working
    assert not instance.jobs  # a fetched result is gone


async def test_stopping_the_run_stops_waiting_for_the_worker(worker, monkeypatch):
    """A stopped run frees the lane at once instead of waiting out the worker's job."""
    instance, _, _ = worker
    monkeypatch.setattr(remote_client, "STOP_POLL_WAIT", 0.05)
    monkeypatch.setattr(SlowOcr, "seconds", 3.0)
    provider = remote(SlowOcr)
    await provider.load()
    token = StopToken()
    asyncio.get_running_loop().call_later(0.2, token.stop)
    started = time.monotonic()
    with stopping(token), pytest.raises(StoppedError):
        await provider.recognize([page()])
    assert time.monotonic() - started < 1.5
    assert not any(path.endswith("/result") for _, path in instance.shared.requests)  # abandoned, not fetched


def test_a_job_whose_model_was_unloaded_while_it_waited_reports_it(worker):
    instance, http, _ = worker
    http.headers.update({"Authorization": f"Bearer {TOKEN}"})
    load = http.post("/v1/models", json={"stage": "ocr", "provider": "slow-ocr", "settings": {}}).json()
    while http.get(f"/v1/models/{load['id']}", params={"wait": 1}).json()["state"] == "loading":
        pass
    crop = {"crops": ("0.png", wire.encode_image(page()), wire.PNG)}
    first = http.post(f"/v1/models/{load['id']}/recognize", files=crop)
    second = http.post(f"/v1/models/{load['id']}/recognize", files=crop)
    assert first.status_code == second.status_code == 202
    assert http.delete(f"/v1/models/{load['id']}").status_code == 204  # waits for the lane
    assert http.get(f"/v1/jobs/{first.json()['job']}", params={"wait": 1}).json()["state"] == "done"
    lost = http.get(f"/v1/jobs/{second.json()['job']}", params={"wait": 1}).json()
    assert lost["state"] == "failed" and lost["failure"]["kind"] == "gone"
    assert http.get(f"/v1/jobs/{second.json()['job']}/result").status_code == 409
    assert http.get("/v1/jobs/nope").status_code == 404


# ---- Urakatsu Cloud ----------------------------------------------------------------------------


@pytest.fixture
def cloud_account(monkeypatch):
    """A saved account key, and a cloud that hosts the echo detector and OCR."""
    monkeypatch.delenv(cloud.KEY_ENV, raising=False)
    monkeypatch.setenv(cloud.URL_ENV, "http://cloud.test/")
    config = PipelineConfig()
    config.providers[cloud.PROVIDER] = {"api_key": " uk_live_123 "}
    save_config(config)
    monkeypatch.setattr(cloud, "hosted", lambda: frozenset({"echo-detector", "echo-ocr"}))
    return "uk_live_123"


def test_cloud_needs_the_account_key(monkeypatch):
    monkeypatch.delenv(cloud.KEY_ENV, raising=False)
    availability = EchoOcr.runtime_availability(CLOUD)
    assert not availability.ok and "Urakatsu Cloud key" in availability.reason
    assert not EchoOcr.available(CLOUD).ok


def test_cloud_offers_only_the_models_it_hosts(cloud_account):
    assert EchoOcr.runtime_availability(CLOUD).ok
    hosted_not = EchoInpainter.runtime_availability(CLOUD)
    assert not hosted_not.ok and hosted_not.reason == "not running on Urakatsu Cloud right now"
    assert "remote_url" not in [k for k, v in EchoOcr.info().settings_schema["properties"].items() if CLOUD in v.get("runtimes", [])]


def test_cloud_answers_unknown_when_it_cannot_be_reached(monkeypatch):
    monkeypatch.setenv(cloud.KEY_ENV, "uk_env")
    monkeypatch.setattr(cloud, "hosted", lambda: None)  # offline: the load reports the real error
    assert EchoOcr.runtime_availability(CLOUD).ok


async def test_cloud_runtime_sends_the_account_key_to_the_cloud(worker, cloud_account, monkeypatch):
    _, http, _ = worker
    urls: list[str] = []
    real = remote_client.client_factory

    def factory(url, headers):
        urls.append(url)
        return real(url, {"Authorization": f"Bearer {TOKEN}"} if headers == {"Authorization": f"Bearer {cloud_account}"} else headers)

    monkeypatch.setattr(remote_client, "client_factory", factory)
    ocr = EchoOcr({}, None, CLOUD)
    await ocr.load()
    assert urls == ["http://cloud.test"]
    assert await ocr.recognize([page()]) == ["64x48:RGB"]


async def test_cloud_without_a_key_says_where_to_add_it(monkeypatch):
    monkeypatch.delenv(cloud.KEY_ENV, raising=False)
    provider = EchoOcr({}, None, CLOUD)
    with pytest.raises(ProviderUnavailable, match="Urakatsu Cloud key"):
        await provider._remote.load()


def test_cloud_quota_and_rejected_keys_read_as_such():
    spent = remote_client.worker_error(httpx.Response(402, json={"error": "your weekly OCR quota is used up", "kind": "unavailable"}), "recognize", True)
    assert isinstance(spent, ProviderUnavailable) and str(spent) == "Urakatsu Cloud: your weekly OCR quota is used up"
    rejected = remote_client.worker_error(httpx.Response(401, json={"error": "bad key"}), "load", True)
    assert isinstance(rejected, ProviderUnavailable) and cloud.KEYS_URL in str(rejected)


async def test_cloud_translation_uses_the_cloud_and_the_account_key(cloud_account):
    from urakatsu.providers.translation.backend import TranslationRequest
    from urakatsu.providers.translation.language import Language
    from urakatsu.providers.translation.remote.urakatsu_cloud import UrakatsuCloudTranslator

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "urakatsu/translate", "name": "Urakatsu Translate", "vision": True}]})
        content = json.dumps({"translations": [{"id": 0, "text": "Hello"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport = httpx.MockTransport(handler)
    (listed,) = UrakatsuCloudTranslator.list_models({}, transport=transport)
    assert (listed.provider, listed.model, listed.name, listed.vision) == (cloud.PROVIDER, "urakatsu/translate", "Urakatsu Translate", True)
    assert "authorization" not in seen[0].headers  # listed before the account is set up

    selection = {"model": {"provider": cloud.PROVIDER, "model": "urakatsu/translate", "vision": True}, "generation": {}}
    translator = UrakatsuCloudTranslator({"api_key": cloud_account, "translation": selection})
    translator.transport = transport
    assert await translator.translate(TranslationRequest(segments=["こんにちは"], target_language=Language.ENGLISH)) == ["Hello"]
    assert str(seen[-1].url) == "http://cloud.test/v1/chat/completions"
    assert seen[-1].headers["authorization"] == f"Bearer {cloud_account}"


def test_nano_banana_runs_on_a_gemini_key_or_urakatsu_cloud(cloud_account, monkeypatch):
    from urakatsu.providers.inpainting.nano_banana import NanoBananaProvider

    assert NanoBananaProvider.runtimes_declared() == ("gemini", CLOUD)
    info = NanoBananaProvider.info()
    assert info.prompted and info.instructed and list(info.settings_schema["properties"]) == ["api_key"]
    # Hosted once the cloud lists it; the inference methods then go to the cloud.
    monkeypatch.setattr(cloud, "hosted", lambda: frozenset({"nano-banana-2.1"}))
    assert NanoBananaProvider.runtime_availability(CLOUD).ok
    provider = NanoBananaProvider({}, None, CLOUD)
    assert provider._fill.__self__ is provider._remote and provider._inpaint.__self__ is provider._remote
    assert not NanoBananaProvider.runtime_availability(REMOTE).ok
    # The user's own Gemini key stays on this machine.
    assert "api_key" not in NanoBananaProvider({"api_key": "g-secret"}, None, CLOUD)._remote.model_settings()


class CloudOnly(InpaintingProvider):
    id = "cloud-only"
    runtimes = (CLOUD,)
    remotable = False


def test_a_worker_does_not_offer_or_load_cloud_only_models():
    from urakatsu.remote.worker import LoadRequest

    registry = Registry()
    registry._discovered = True
    registry.add(EchoInpainter)
    registry.add(CloudOnly)
    instance = Worker(PipelineConfig(device="cpu"), RuntimeManager("cpu"), registry)
    assert [p["id"] for p in instance.info()["providers"]] == ["echo-inpainter"]
    with pytest.raises(ValueError, match="only on Urakatsu Cloud"):
        asyncio.run(instance.load(LoadRequest(stage="inpainting", provider="cloud-only")))


def test_the_cloud_address_comes_from_settings_then_the_environment(monkeypatch):
    monkeypatch.setenv(cloud.URL_ENV, "http://env.test/")
    assert cloud.url({"server_url": " http://local.test:8787/ "}) == "http://local.test:8787"
    assert cloud.url({}) == "http://env.test"
    monkeypatch.delenv(cloud.URL_ENV)
    assert cloud.url({}) == cloud.URL


def test_on_the_cloud_only_the_model_choice_is_sent(cloud_account):
    provider = EchoInpainter({"remote_url": "http://x", "model": "org/weights"}, None, CLOUD)
    assert provider._remote.model_settings() == {"model": "org/weights"}
    assert EchoInpainter({}, None, CLOUD)._remote.model_settings() == {}
    assert "remote_url" not in remote(EchoInpainter)._remote.model_settings()  # a worker still gets the options


def test_the_cloud_gets_no_installed_model_for_a_provider_it_runs_only_with_defaults(cloud_account):
    # flux2-klein with the Klein 9B installed here: the cloud runs Klein's default weights only.
    provider = EchoInpainter({"model": "org/weights"}, None, CLOUD)
    provider._remote.cloud_models = frozenset()
    assert provider._remote.model_settings() == {}
    provider._remote.cloud_models = frozenset({"org/weights"})  # a provider the cloud runs catalog models for
    assert provider._remote.model_settings() == {"model": "org/weights"}


def test_only_models_a_cloud_worker_runs_are_offered(monkeypatch):
    cloud.reset()
    monkeypatch.setenv(cloud.KEY_ENV, "uk_live_test")

    def get(url, timeout):
        body = {"providers": [{"id": "echo-ocr", "online": True}, {"id": "echo-detector", "online": False}]}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(cloud.httpx, "get", get)
    assert EchoOcr.runtime_availability(CLOUD).ok
    off = EchoDetector.runtime_availability(CLOUD)
    assert not off.ok and off.reason == "not running on Urakatsu Cloud right now"
    cloud.reset()


def test_a_stale_cloud_listing_is_refreshed_without_waiting(monkeypatch):
    # The capabilities call asks from the service's event loop: only the first listing is waited for.
    import threading

    cloud.reset()
    monkeypatch.setenv(cloud.KEY_ENV, "uk_live_test")
    online = {"value": ["echo-ocr"]}
    release, asked = threading.Event(), []

    def get(url, timeout):
        asked.append(url)
        if len(asked) > 1:
            release.wait(5)
        body = {"providers": [{"id": p, "online": True} for p in online["value"]]}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(cloud.httpx, "get", get)
    assert cloud.hosted() == {"echo-ocr"} and len(asked) == 1
    stamp, address, ids = cloud._hosted
    cloud._hosted = (stamp - cloud.HOSTED_TTL - 1, address, ids)  # the listing went stale
    online["value"] = ["echo-detector"]
    assert cloud.hosted() == {"echo-ocr"}  # the old answer, at once, while the listing is asked again
    assert cloud.hosted() == {"echo-ocr"} and len(asked) == 2  # one refresh at a time
    release.set()
    for _ in range(100):
        if cloud._hosted[2] == {"echo-detector"}:
            break
        threading.Event().wait(0.02)
    assert cloud.hosted() == {"echo-detector"} and len(asked) == 2

    # A refresh that answers after a reset does not bring the old listing back.
    release.clear()
    stamp, address, ids = cloud._hosted
    cloud._hosted = (stamp - cloud.HOSTED_TTL - 1, address, ids)
    cloud.hosted()
    cloud.reset()
    release.set()
    threading.Event().wait(0.2)
    assert cloud._hosted is None
    cloud.reset()


def test_the_cloud_listing_is_asked_for_as_the_service_starts(monkeypatch):
    # The UI's first request waits for the first listing: serve() starts it early, only with a key.
    cloud.reset()
    monkeypatch.delenv(cloud.KEY_ENV, raising=False)
    monkeypatch.setattr(cloud, "_saved", lambda: {})
    asked = []

    def get(url, timeout):
        asked.append(url)
        return httpx.Response(200, json={"providers": [{"id": "echo-ocr"}]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(cloud.httpx, "get", get)
    assert cloud.warm() is None and asked == []
    monkeypatch.setenv(cloud.KEY_ENV, "uk_live_test")
    cloud.warm().join(5)
    assert len(asked) == 1 and cloud.hosted() == {"echo-ocr"} and len(asked) == 1
    cloud.reset()


def test_sd_server_takes_jobs_once_its_models_are_ready_or_configured():
    from urakatsu.runtimes.diffusion import _models_ready

    def status(state: str) -> httpx.Client:
        return httpx.Client(base_url="http://sd", transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"state": state})))

    # master-1171 on reports "configured" for models from the command line and loads them on the first job.
    assert _models_ready(status("ready"))
    assert _models_ready(status("configured"))
    assert not _models_ready(status("loading"))
