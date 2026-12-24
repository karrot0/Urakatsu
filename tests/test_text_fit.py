"""Auto-fitted free text: its size follows the box smoothly, and lines broken by hand stay as they are."""

import pytest

from tests.test_service import page_png, workspace  # noqa: F401 - the fixture


@pytest.fixture
def fit(workspace):  # noqa: F811
    """Sizes a text in a box: ``fit(text, width, height)`` is its size and where its lines start."""
    workspace._renderer = None  # the real renderer, not the fixture's stand-in
    project = workspace.create_project("fit").id
    page = workspace.add_page(project, "p.png", page_png()).id
    workspace.create_text_block(project, page, {"x": 0, "y": 0, "width": 100, "height": 100})
    [block] = workspace.page(project, page).blocks

    def measure(text, width, height, **typography):
        frame = [{"x": x, "y": y} for x, y in ((0, 0), (width, 0), (width, height), (0, height))]
        patch = {"translation": text, "frame": frame, **({"typography": typography} if typography else {})}
        workspace.update_text_block(project, page, block.layer_id, patch)
        layout = workspace.text_layout(project, page)[block.layer_id]
        return layout["font_size"], layout["line_starts"]

    return measure


@pytest.mark.parametrize("text", ["One line here that is long\nStop", "What a wonderful morning for a walk", "BOOM"])
def test_a_box_a_little_wider_changes_the_size_a_little(fit, text):
    sizes = [fit(text, width, 120)[0] for width in range(120, 320, 8)]
    steps = [after / before for before, after in zip(sizes, sizes[1:])]
    # The fit used to miss sizes that fitted: a few pixels halved the text, a few more doubled it again.
    assert min(steps) > 0.94 and max(steps) < 1.2, sizes
    assert sizes[-1] > sizes[0]


def test_lines_stacked_by_hand_are_not_wrapped_again(fit):
    text = "Hey\nwhat is this"
    for width in (120, 160, 200, 260):
        assert fit(text, width, 150)[1] == [0, 4]
    # They are for their size: the longest line takes the box's width.
    assert fit(text, 260, 150)[0] > 1.8 * fit(text, 120, 150)[0]


def test_long_lines_and_set_sizes_still_wrap(fit):
    paragraph = "This is a long paragraph that nobody broke into lines by hand, so it wraps\nAnd another"
    assert len(fit(paragraph, 150, 150)[1]) > 2
    assert len(fit("Hey\nwhat is this thing", 100, 200, size=30, auto_fit=False)[1]) > 2
