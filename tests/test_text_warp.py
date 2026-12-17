"""Warp text, free transform / perspective, and the manual fit to a speech bubble."""

from __future__ import annotations

import math

import pytest

from urakatsu.core.config import TypesettingConfig
from urakatsu.renderer import Renderer
from urakatsu.renderer.bubble import inset_polygon
from urakatsu.renderer.svg import layers_svg
from urakatsu.renderer.warp import Distortion, square_to_quad
from urakatsu.scene import components as c

from test_renderer import _scene, shared_fonts, system  # noqa: F401  (fixtures)


def _apply(h, u, v):
    a, b, cc, d, e, f, g, hh = h
    q = g * u + hh * v + 1
    return (a * u + b * v + cc) / q, (d * u + e * v + f) / q


@pytest.mark.parametrize(
    "corners",
    [
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(0.1, 0.0), (0.9, 0.1), (1.0, 1.0), (0.0, 0.9)],  # perspective
        [(0.2, 0.0), (1.2, 0.0), (1.0, 1.0), (0.0, 1.0)],  # skew (a parallelogram: affine)
    ],
)
def test_square_to_quad_takes_the_unit_square_to_the_corners(corners):
    h = square_to_quad(corners)
    for (u, v), expected in zip([(0, 0), (1, 0), (1, 1), (0, 1)], corners):
        assert _apply(h, u, v) == pytest.approx(expected, abs=1e-9)


def test_settings_that_leave_the_text_alone_make_no_distortion():
    assert Distortion.make(100, 40, None, 0.0, None) is None
    assert Distortion.make(100, 40, "arc", 0.0, None) is None
    assert Distortion.make(100, 40, None, 0.0, [(0, 0), (1, 0), (1, 1), (0, 1)]) is None
    # Corners folded over each other (a bow tie) would turn the text inside out: ignored.
    assert Distortion.make(100, 40, None, 0.0, [(0, 0), (1, 1), (1, 0), (0, 1)]) is None
    assert Distortion.make(0, 40, "arc", 0.5, None) is None


def test_an_upward_arc_lifts_the_middle_and_fans_the_ends_out():
    arc = Distortion.make(200, 40, "arc", 0.5, None)
    middle = arc.point(100, 20)
    assert middle == pytest.approx((100, 20))  # the centre of the box stays put
    left, right = arc.point(0, 20), arc.point(200, 20)
    assert left[1] > 20 and right[1] > 20 and left[1] == pytest.approx(right[1])  # the ends drop
    # A vertical stroke at the right end leans outward (letters fan out round the circle).
    top, bottom = arc.point(200, 0), arc.point(200, 40)
    assert top[0] > bottom[0]
    # A downward bend is the mirror image.
    frown = Distortion.make(200, 40, "arc", -0.5, None)
    assert frown.point(0, 20)[1] < 20


@pytest.mark.parametrize("style", ["arch", "bulge", "flag", "rise"])
def test_the_upright_warps_move_points_only_up_and_down(style):
    warp = Distortion.make(200, 40, style, 0.6, None)
    for x, y in [(0, 0), (37, 12), (150, 40), (200, 20)]:
        assert warp.point(x, y)[0] == pytest.approx(x)
    assert any(warp.point(x, 10)[1] != pytest.approx(10) for x in (25, 50, 150))


def test_free_transform_moves_the_box_corners():
    distortion = Distortion.make(100, 50, None, 0.0, [(0.1, 0.0), (0.9, 0.2), (1.0, 1.0), (0.0, 1.0)])
    assert distortion.point(0, 0) == pytest.approx((10, 0))
    assert distortion.point(100, 0) == pytest.approx((90, 10))
    assert distortion.point(100, 50) == pytest.approx((100, 50))


def test_inset_of_a_speech_bubble_drops_the_tail_and_keeps_the_margin():
    # A 200 x 120 ellipse with a thin tail down to (60, 190).
    ellipse = [(100 + 100 * math.cos(t / 40 * math.tau), 60 + 60 * math.sin(t / 40 * math.tau)) for t in range(40)]
    tail_at = min(range(40), key=lambda i: abs(ellipse[i][0] - 70) + (0 if ellipse[i][1] > 60 else 999))
    bubble = ellipse[: tail_at + 1] + [(60, 190)] + ellipse[tail_at + 1 :]
    inset = inset_polygon(bubble, 12)
    assert len(inset) >= 8
    ys = [p[1] for p in inset]
    xs = [p[0] for p in inset]
    assert max(ys) < 120 - 8  # the tail is gone and the bottom is a margin in
    assert min(xs) == pytest.approx(12, abs=3) and max(xs) == pytest.approx(188, abs=3)
    assert min(ys) == pytest.approx(12, abs=3)
    assert inset_polygon(bubble, 500) == []


def _render(session):
    snapshot = session.snapshot()
    frame = Renderer(TypesettingConfig()).render(snapshot, snapshot.pages()[0])
    return frame, next(layer for layer in frame.layers if layer.is_text())


def _set_layout(session, **update):
    snapshot = session.snapshot()
    layer = snapshot.text_layers(snapshot.pages()[0])[0]
    edit = snapshot.edit()
    edit.set(layer, snapshot.component(layer, c.TextLayout).model_copy(update=update))
    session.commit(edit.finish())


def test_warped_text_renders_bent_in_the_raster_and_the_svg(tmp_path, shared_fonts):
    session = _scene(tmp_path, translation="KRA-KOOM")
    _, straight = _render(session)
    _set_layout(session, warp=c.TextWarp(style=c.TextWarpStyle.ARC, bend=0.8))
    frame, warped = _render(session)
    assert warped.distortion is not None
    # The ends of the line drop below where straight text sits: the layer grows to hold them.
    assert warped.bounds.height > straight.bounds.height
    image = warped.image()
    assert image.size[1] >= math.floor(warped.bounds.height) and image.getbbox() is not None
    svg = layers_svg(frame, [warped]).decode()
    assert "<path transform=" in svg and "<use" not in svg  # outlines mapped point by point


def test_perspective_text_renders_in_the_moved_corners(tmp_path, shared_fonts):
    session = _scene(tmp_path, translation="HELLO THERE")
    _, straight = _render(session)
    # The right side pulled in to half height: a vanishing point off to the right.
    _set_layout(session, distort=[c.Point(x=0, y=0), c.Point(x=1, y=0.25), c.Point(x=1, y=0.75), c.Point(x=0, y=1)])
    frame, moved = _render(session)
    assert moved.distortion is not None and moved.distortion.homography is not None
    image = moved.image()
    left, _, right, _ = image.getbbox()
    alpha = image.getchannel("A")
    fifth = (right - left) // 5
    # The ink at the right end spans less height than at the left end.
    _, top_l, _, bottom_l = alpha.crop((left, 0, left + fifth, image.size[1])).getbbox()
    _, top_r, _, bottom_r = alpha.crop((right - fifth, 0, right, image.size[1])).getbbox()
    assert bottom_r - top_r < 0.8 * (bottom_l - top_l)
    assert straight.bounds.width == pytest.approx(moved.bounds.width, abs=4)


def test_workspace_stores_warp_and_corners_and_the_page_shows_them(isolated_home):
    from test_service import FakeRenderer  # noqa: F401
    from urakatsu.service.workspace import Workspace

    from fakes import page_png

    ws = Workspace(device="cpu")
    ws._renderer = FakeRenderer()
    project = ws.create_project("p").id
    page = ws.add_page(project, "1.png", page_png()).id
    layer = ws.create_text_block(project, page, {"x": 10, "y": 10, "width": 80, "height": 30}).blocks[0].layer_id
    corners = [{"x": 0.1, "y": 0}, {"x": 1, "y": 0}, {"x": 1, "y": 1}, {"x": 0, "y": 0.9}]
    view = ws.update_text_block(project, page, layer, {"warp": {"style": "flag", "bend": 0.4}, "distort": corners})
    block = view.blocks[0]
    assert block.warp.style == "flag" and block.warp.bend == pytest.approx(0.4)
    assert [(p.x, p.y) for p in block.distort] == [(0.1, 0), (1, 0), (1, 1), (0, 0.9)]
    # Moving the frame keeps the distortion (it is relative to the box).
    view = ws.update_text_block(project, page, layer, {"frame": [{"x": 50, "y": 50}, {"x": 130, "y": 50}, {"x": 130, "y": 80}, {"x": 50, "y": 80}]})
    assert view.blocks[0].warp is not None and len(view.blocks[0].distort) == 4
    # A zero bend and the unmoved corners remove them.
    identity = [{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 1, "y": 1}, {"x": 0, "y": 1}]
    view = ws.update_text_block(project, page, layer, {"warp": {"style": "arc", "bend": 0}, "distort": identity})
    assert view.blocks[0].warp is None and view.blocks[0].distort == []
    with pytest.raises(ValueError):
        ws.update_text_block(project, page, layer, {"distort": corners[:3]})


def test_fit_to_bubble_frames_the_text_in_the_bubble_contour(isolated_home):
    from test_service import FakeRenderer
    from urakatsu.scene import At
    from urakatsu.service.workspace import Workspace

    from fakes import page_png

    ws = Workspace(device="cpu")
    ws._renderer = FakeRenderer()
    project = ws.create_project("p").id
    page = ws.add_page(project, "1.png", page_png()).id
    # A text box the user dropped inside an elliptical bubble, not linked to it.
    layer = ws.create_text_block(project, page, {"x": 60, "y": 50, "width": 30, "height": 20}).blocks[0].layer_id
    session = ws.session(project)
    edit = session.snapshot().edit()
    ellipse = [c.Point(x=75 + 60 * math.cos(t / 48 * math.tau), y=60 + 40 * math.sin(t / 48 * math.tau)) for t in range(48)]
    bubble = edit.add_analysis_region(page, At.END, c.RegionKinds.BUBBLE, c.Geometry(points=ellipse))
    edit.set(layer, c.Typography(size=30.0, auto_fit=False, origin=c.user()))
    session.commit(edit.finish())

    view = ws.fit_text_block_to_bubble(project, page, layer, margin=6)
    snapshot = session.snapshot()
    assert snapshot.balloon_target(layer) == bubble
    assert view.blocks[0].balloon_id == bubble
    frame = [(p.x, p.y) for p in snapshot.component(layer, c.Geometry).points]
    assert len(frame) >= 8  # the contour, not a rectangle
    xs, ys = [p[0] for p in frame], [p[1] for p in frame]
    assert min(xs) == pytest.approx(21, abs=3) and max(xs) == pytest.approx(129, abs=3)
    assert min(ys) == pytest.approx(26, abs=3) and max(ys) == pytest.approx(94, abs=3)
    style = snapshot.component(layer, c.Typography)
    assert style.auto_fit and style.size is None
    # One undo puts it all back.
    ws.undo(project)
    assert ws.session(project).snapshot().balloon_target(layer) is None


def test_fit_to_bubble_needs_a_bubble(isolated_home):
    from test_service import FakeRenderer
    from urakatsu.service.workspace import Workspace

    from fakes import page_png

    ws = Workspace(device="cpu")
    ws._renderer = FakeRenderer()
    project = ws.create_project("p").id
    page = ws.add_page(project, "1.png", page_png()).id
    layer = ws.create_text_block(project, page, {"x": 10, "y": 10, "width": 30, "height": 20}).blocks[0].layer_id
    with pytest.raises(ValueError, match="speech bubble"):
        ws.fit_text_block_to_bubble(project, page, layer)
