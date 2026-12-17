"""AVIF and JPEG XL pages: encode/decode round trips, import acceptance and the export routes."""

import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from urakatsu.core import codecs
from urakatsu.pipeline.imports import IMAGE_SUFFIXES, gather, is_image
from urakatsu.pipeline.projects import _normalize


def picture() -> Image.Image:
    ramp = np.linspace(0, 255, 64, dtype=np.uint8)
    return Image.fromarray(np.stack([np.tile(ramp, (48, 1))] * 3, axis=2), "RGB")


@pytest.mark.parametrize("name", list(codecs.EXPORT_FORMATS))
def test_each_export_format_round_trips(name):
    data = codecs.encode_page(picture(), name, 90)
    decoded = codecs.open_page(data)
    decoded.load()
    assert decoded.size == (64, 48)
    assert decoded.format == codecs.EXPORT_FORMATS[name][0]
    if name == "png":
        assert np.array_equal(np.asarray(decoded.convert("RGB")), np.asarray(picture()))
    else:  # lossy: close, not equal
        diff = np.abs(np.asarray(decoded.convert("RGB"), dtype=int) - np.asarray(picture(), dtype=int))
        assert diff.mean() < 8


def test_quality_trades_size_and_jxl_100_is_lossless():
    noise = Image.effect_noise((96, 96), 40).convert("RGB")
    for name in ("jpeg", "webp", "avif", "jxl"):
        assert len(codecs.encode_page(noise, name, 20)) < len(codecs.encode_page(noise, name, 95))
    lossless = codecs.open_page(codecs.encode_page(noise, "jxl", 100))
    assert np.array_equal(np.asarray(lossless.convert("RGB")), np.asarray(noise))


def test_unknown_format_and_missing_plugin_are_clear_errors(monkeypatch):
    with pytest.raises(ValueError, match="image format must be"):
        codecs.encode_page(picture(), "bmp")
    monkeypatch.setattr(codecs, "_jxl", False)
    with pytest.raises(codecs.CodecUnavailable, match="pillow-jxl-plugin"):
        codecs.encode_page(picture(), "jxl")
    with pytest.raises(codecs.CodecUnavailable, match="pillow-jxl-plugin"):
        codecs.open_page(b"\xff\x0a" + b"\0" * 20)


def test_import_accepts_avif_and_jxl_extensions():
    assert {".avif", ".jxl"} <= IMAGE_SUFFIXES
    assert is_image("Series/Ch 1/001.AVIF") and is_image("002.jxl")
    avif, jxl = codecs.encode_page(picture(), "avif"), codecs.encode_page(picture(), "jxl")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("vol/001.avif", avif)
        archive.writestr("vol/002.jxl", jxl)
    batch = gather([("vol.cbz", buffer.getvalue())])
    assert [(name, [label for label, _ in pages]) for name, pages in batch.chapters] == [("vol", ["001.avif", "002.jxl"])]


@pytest.mark.parametrize("name", ["avif", "jxl"])
def test_avif_and_jxl_pages_are_stored_as_png(name):
    data, media_type, width, height = _normalize(codecs.encode_page(picture(), name))
    assert (media_type, width, height) == ("image/png", 64, 48)
    assert Image.open(io.BytesIO(data)).format == "PNG"

