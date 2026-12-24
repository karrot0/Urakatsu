"""Images placed over a page (Photoshop's Place), and trying a font on a text without saving it."""

import base64
import io

import numpy as np
import pytest
from PIL import Image

from tests.test_service import page_png, workspace  # noqa: F401 - the fixture
from urakatsu.service import placed


def png(image: Image.Image, **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=options.pop("format", "PNG"), **options)
    return buffer.getvalue()


def sticker(size=(100, 60), colour=(255, 0, 0, 255)) -> Image.Image:
    """A block of colour whose left half is see-through and whose right edge is half clear."""
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    image.paste(colour, (size[0] // 2, 0, size[0], size[1]))
    image.paste((*colour[:3], 128), (size[0] - 10, 0, size[0], size[1]))
    return image


@pytest.fixture
def page(workspace):  # noqa: F811
    workspace._renderer = None  # the real renderer, not the fixture's stand-in
    project = workspace.create_project("placed").id
    return project, workspace.add_page(project, "p.png", page_png()).id


def shown(workspace, project, page_id, kind="render") -> Image.Image:  # noqa: F811
    return Image.open(io.BytesIO(workspace.asset(project, page_id, kind)[0])).convert("RGBA")


def corners(layer):
    return [(p.x, p.y) for p in layer.frame]


def test_a_placed_image_lies_over_the_page_and_shows_it_where_it_is_clear(workspace, page):  # noqa: F811
    before = shown(workspace, *page)
    [layer] = workspace.place_image(*page, png(sticker()), "Sticker").raster_layers
    assert (layer.name, layer.kind) == ("Sticker", "image")
    assert corners(layer) == [(150, 120), (250, 120), (250, 180), (150, 180)]  # its own size, in the middle of 400x300
    after = shown(workspace, *page)
    assert after.getpixel((160, 150)) == before.getpixel((160, 150))  # clear: the page
    assert after.getpixel((220, 150)) == (255, 0, 0, 255)
    red, *_ = after.getpixel((245, 150))
    under, *_ = before.getpixel((245, 150))
    assert abs(red - (255 * 128 + under * 127) / 255) <= 2  # half clear: half of each

    workspace.set_layer_visibility(*page, [layer.id], None, 0.5)
    faded = shown(workspace, *page).getpixel((220, 150))
    assert faded[1] == pytest.approx(before.getpixel((220, 150))[1] / 2, abs=2)


def test_a_big_image_is_placed_to_fit_and_scaling_it_loses_nothing(workspace, page):  # noqa: F811
    rng = np.random.default_rng(1)
    picture = Image.fromarray(rng.integers(0, 255, (600, 1200, 4), dtype=np.uint8), "RGBA")
    [layer] = workspace.place_image(*page, png(picture)).raster_layers
    assert corners(layer) == [(0, 50), (400, 50), (400, 250), (0, 250)]
    first = shown(workspace, *page, f"layer:{layer.id}")
    frame = [{"x": x, "y": y} for x, y in corners(layer)]
    tiny = [{"x": 0, "y": 0}, {"x": 8, "y": 0}, {"x": 8, "y": 4}, {"x": 0, "y": 4}]
    workspace.set_layer_frame(*page, layer.id, tiny)
    assert np.asarray(shown(workspace, *page, f"layer:{layer.id}"))[10:].max() == 0
    [back] = workspace.set_layer_frame(*page, layer.id, frame).raster_layers
    assert corners(back) == corners(layer)
    assert shown(workspace, *page, f"layer:{layer.id}").tobytes() == first.tobytes()
    assert workspace.asset(*page, f"original:{layer.id}")[0] == png(picture)  # kept as uploaded


def test_a_turned_image_is_drawn_in_its_corners(workspace, page):  # noqa: F811
    [layer] = workspace.place_image(*page, png(Image.new("RGB", (40, 20), (0, 0, 255)))).raster_layers
    # A quarter turn clockwise: the top left corner goes to the top right.
    turned = [{"x": 220, "y": 100}, {"x": 220, "y": 180}, {"x": 180, "y": 180}, {"x": 180, "y": 100}]
    workspace.set_layer_frame(*page, layer.id, turned)
    alpha = np.asarray(shown(workspace, *page, f"layer:{layer.id}").getchannel("A"))
    ys, xs = np.nonzero(alpha > 127)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (180, 219, 100, 179)
    assert alpha[101:179, 181:219].min() == 255

    # Partly off the page is fine, and so is wholly.
    off = [{"x": p["x"] - 200, "y": p["y"]} for p in turned]
    workspace.set_layer_frame(*page, layer.id, off)
    alpha = np.asarray(shown(workspace, *page, f"layer:{layer.id}").getchannel("A"))
    assert alpha[140, 5] == 255 and alpha[:, 25:].max() == 0
    workspace.set_layer_frame(*page, layer.id, [{"x": p["x"] - 900, "y": p["y"]} for p in turned])
    assert shown(workspace, *page, f"layer:{layer.id}").getchannel("A").getextrema() == (0, 0)


def test_frames_and_files_that_cannot_be_drawn_are_refused(workspace, page):  # noqa: F811
    with pytest.raises(ValueError, match="not an image"):
        workspace.place_image(*page, b"not an image")
    with pytest.raises(KeyError):
        workspace.place_image(*page, png(sticker()), above="missing")
    [layer] = workspace.place_image(*page, png(sticker())).raster_layers
    point = {"x": 1.0, "y": 1.0}
    for frame in ([point] * 3, [point] * 4, [{"x": float("nan"), "y": 0}, point, point, point], [{"x": 1e9, "y": 0}, point, point, point]):
        with pytest.raises(ValueError):
            workspace.set_layer_frame(*page, layer.id, frame)
    paint = workspace.add_empty_layer(*page).raster_layers[-1]
    with pytest.raises(KeyError):
        workspace.set_layer_frame(*page, paint.id, [point] * 4)


def test_transparency_survives_other_kinds_of_file():
    palette = Image.new("P", (4, 4), 0)
    palette.putpalette([10, 20, 30, 200, 100, 50])
    palette.putpixel((1, 1), 1)
    image, _, _ = placed.read_picture(png(palette, transparency=0))
    assert image.getpixel((0, 0))[3] == 0 and image.getpixel((1, 1)) == (200, 100, 50, 255)
    image, _, _ = placed.read_picture(png(Image.new("LA", (3, 3), (90, 40))))
    assert image.getpixel((0, 0)) == (90, 90, 90, 40)
    image, _, _ = placed.read_picture(png(Image.fromarray(np.full((3, 3), 0x8000, np.uint16))))
    assert image.getpixel((0, 0)) == (128, 128, 128, 255)

    # A photo with an EXIF rotation is stored upright, for browsers and the renderer to agree on it.
    exif = Image.Exif()
    exif[0x0112] = 6
    image, stored, media_type = placed.read_picture(png(Image.new("RGB", (30, 10), "red"), format="JPEG", exif=exif))
    assert image.size == (10, 30) and media_type == "image/png" and Image.open(io.BytesIO(stored)).size == (10, 30)


def test_painting_on_a_placed_image_makes_it_a_paint_layer_and_undo_brings_it_back(workspace, page):  # noqa: F811
    [layer] = workspace.place_image(*page, png(sticker())).raster_layers
    view = workspace.set_raster_layer(*page, "paint", layer.id, png(Image.new("RGBA", (5, 5), (0, 255, 0, 255))), (200, 150))
    [painted] = view.raster_layers
    assert (painted.kind, painted.frame) == ("paint", []) and f"original:{layer.id}" not in view.asset_versions
    assert shown(workspace, *page).getpixel((202, 152)) == (0, 255, 0, 255)
    with pytest.raises(KeyError):
        workspace.set_layer_frame(*page, layer.id, [{"x": 0, "y": 0}] * 4)
    workspace.session(page[0]).undo()
    [again] = workspace.page(*page).raster_layers
    assert again.kind == "image" and corners(again) == corners(layer)


def test_a_better_scan_of_the_page_takes_the_placed_image_with_it(workspace, page):  # noqa: F811
    [layer] = workspace.place_image(*page, png(sticker())).raster_layers
    workspace.store.swap_page_source(*page, png(Image.new("RGB", (800, 600), "white")))
    [layer] = workspace.page(*page).raster_layers
    assert corners(layer)[0] == (300, 240) and corners(layer)[2] == (500, 360)
    assert shown(workspace, *page).getpixel((440, 300)) == (255, 0, 0, 255)


def test_the_page_around_a_placed_image_and_the_psd_layer(workspace, page):  # noqa: F811
    from urakatsu.renderer.psd import frame_psd

    before = shown(workspace, *page)
    first = workspace.place_image(*page, png(sticker()), "First").raster_layers[0].id
    lifted = workspace.lift_image(*page, first)
    under = Image.open(io.BytesIO(base64.b64decode(lifted["under"].split(",", 1)[1]))).convert("RGBA")
    assert under.tobytes() == before.tobytes() and lifted["over"] == ""
    workspace.place_image(*page, png(sticker(colour=(0, 0, 255, 255))), "Second")
    over = Image.open(io.BytesIO(base64.b64decode(workspace.lift_image(*page, first)["over"].split(",", 1)[1])))
    assert over.convert("RGBA").getpixel((220, 150)) == (0, 0, 255, 255)

    data = frame_psd(workspace.renderer().render(workspace.session(page[0]).snapshot(), page[1]))
    assert b"First" in data and b"Second" in data


def test_a_font_is_tried_on_a_text_without_saving_it(workspace, page):  # noqa: F811
    workspace.create_text_block(*page, {"x": 40, "y": 40, "width": 200, "height": 80})
    [block] = workspace.page(*page).blocks
    workspace.update_text_block(*page, block.layer_id, {"translation": "Try me on"})
    now = workspace.lift(*page, block.layer_id)
    revision = workspace.page(*page).revision
    font = workspace.renderer().fonts.families()[0].name
    tried = workspace.lift(*page, block.layer_id, font=font, cover=True)
    assert workspace.page(*page).revision == revision  # nothing saved
    # It covers the text as it is now, so none of that shows round the new one.
    assert tried["x"] <= now["x"] and tried["y"] <= now["y"]
    assert tried["x"] + tried["width"] >= now["x"] + now["width"] and tried["y"] + tried["height"] >= now["y"] + now["height"]
    workspace.update_text_block(*page, block.layer_id, {"typography": {"preferred_font": font}})
    saved = workspace.lift(*page, block.layer_id)

    def ink(lift):
        return Image.open(io.BytesIO(base64.b64decode(lift["text"].split(",", 1)[1]))).convert("RGBA")

    box = (saved["x"] - tried["x"], saved["y"] - tried["y"])
    assert ink(tried).crop((*box, box[0] + saved["width"], box[1] + saved["height"])).tobytes() == ink(saved).tobytes()
