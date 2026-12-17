"""Proofreader script round-trip tests: .docx, LabelPlus .txt, and .json export/import."""

from __future__ import annotations

import io
import json
import zipfile
from xml.etree import ElementTree as ET

import httpx
import pytest
from PIL import Image

from fakes import FakeDetector, FakeInpainter, FakeOcr, FakeTranslator, fake_config, fake_processors, page_png
from urakatsu.core.registry import registry
from urakatsu.pipeline import Pipeline, scripts
from urakatsu.runtimes import RuntimeManager
from urakatsu.scene import At
from urakatsu.scene import components as c
from urakatsu.service.app import build_app
from urakatsu.service.servicer import UrakatsuServicer
from urakatsu.service.workspace import Workspace


@pytest.fixture
def workspace(isolated_home):
    fakes = (FakeDetector, FakeOcr, FakeTranslator, FakeInpainter)
    registry.discover()
    for cls in fakes:
        registry.add(cls)
    ws = Workspace(device="cpu")
    config = fake_config()
    ws.pipeline = Pipeline(config, RuntimeManager("cpu"), registry, fake_processors())
    ws.set_config(config)
    yield ws
    for cls in fakes:
        registry.remove(cls.stage, cls.id)


def _seed_page(
    ws: Workspace,
    project_id: str,
    name: str,
    blocks: list[dict],
    *,
    chapter_id: str | None = None,
    with_mask_and_cleanup: bool = False,
) -> tuple[str, list[str]]:
    """Adds a page with styled text blocks, optional mask + cleanup layer, returning ``(page_id, layer_ids)``."""
    page = ws.add_page(project_id, name, page_png(400, 600), chapter_id=chapter_id)
    session = ws.session(project_id)
    snapshot = session.snapshot()
    edit = snapshot.edit_as(c.Generation(producer="pipeline"))
    layer_ids: list[str] = []
    user_translations: list[tuple[str, str, list[c.TextStyle]]] = []
    for spec in blocks:
        x, y, w, h = spec.get("box", (40.0, 60.0, 120.0, 80.0))
        content = edit.add_text_content(page.id, At.END)
        layer = edit.add_text_layer(page.id, At.END, content, c.TextLayout(kind=c.TextLayoutKind.PARAGRAPH, angle_degrees=spec.get("angle")))
        edit.set(layer, c.Geometry.rectangle(x, y, w, h))
        if spec.get("source") is not None:
            edit.set(content, c.SourceText(text=c.Authored.generated(spec["source"], c.Generation(producer="ocr"))))
        if spec.get("translation") is not None:
            if spec.get("origin") == "user":
                user_translations.append((content, spec["translation"], spec.get("styles", [])))
            else:
                edit.set(
                    content,
                    c.Translation(
                        text=c.Authored.generated(spec["translation"], c.Generation(producer="tl")),
                        language="en",
                        styles=spec.get("styles", []),
                    ),
                )
        if spec.get("typography"):
            edit.set(layer, spec["typography"])
        if spec.get("lettering"):
            edit.set(layer, spec["lettering"])
        if spec.get("role"):
            edit.set(content, c.TextRole(role=spec["role"]))
        if "visible" in spec:
            edit.set(layer, c.Visibility(visible=spec["visible"], opacity=spec.get("opacity", 1.0)))
        layer_ids.append(layer)

    if with_mask_and_cleanup:
        mask_buf = io.BytesIO()
        Image.new("L", (400, 600), 128).save(mask_buf, format="PNG")
        edit.set_asset(
            page.id,
            "text-mask",
            c.AssetInput(data=mask_buf.getvalue(), media_type="image/png", metadata=c.AssetMetadata(width=400, height=600)),
        )
        clean_buf = io.BytesIO()
        Image.new("RGBA", (400, 600), (10, 20, 30, 255)).save(clean_buf, format="PNG")
        raster = edit.add_entity(page.id, At.START)
        edit.set(raster, c.RasterLayer(name="Cleanup", kind=c.RasterLayerKind.CLEANUP))
        edit.set_asset(
            raster,
            "source",
            c.AssetInput(data=clean_buf.getvalue(), media_type="image/png", metadata=c.AssetMetadata(width=400, height=600)),
        )

    session.commit(edit.finish())
    if user_translations:
        u_edit = session.snapshot().edit()
        for content, text, styles in user_translations:
            u_edit.set(content, c.Translation(text=c.Authored.user(text), language="en", styles=styles))
        session.commit(u_edit.finish())
    return page.id, layer_ids


def _replace_docx_xml(docx_bytes: bytes, transform) -> bytes:
    """Rewrites ``word/document.xml`` inside a ``.docx`` archive (simulating an external editor)."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zin, zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            content = zin.read(info.filename)
            if info.filename == "word/document.xml":
                content = transform(content)
            zout.writestr(info, content)
    return out.getvalue()


def test_docx_roundtrip_preserves_styles_geometry_masks_and_undo(workspace):
    project_id = workspace.create_project("Test Manga").id
    ch_id = workspace.project_view(project_id).chapters[0].id

    typo = c.Typography(
        preferred_font="Wild Words",
        font_weight=700,
        size=24.0,
        auto_fit=False,
        color=(220, 30, 40, 255),
        stroke_color=(255, 255, 255, 255),
        stroke_width=3.5,
        writing_mode=c.WritingMode.VERTICAL,
    )
    lettering = c.LetteringStyle(style="shout", font_weight=800)
    rich_style = [c.TextStyle(start=0, end=4, bold=True)]

    p1, [b1, b2] = _seed_page(
        workspace,
        project_id,
        "001.png",
        [
            {
                "box": (40, 50, 120, 90),
                "angle": 12.5,
                "source": "こんにちは\n世界",
                "translation": "Hello\nWorld",
                "typography": typo,
                "lettering": lettering,
                "visible": True,
                "opacity": 0.9,
            },
            {
                "box": (200, 300, 100, 60),
                "source": "そのまま",
                "translation": "Keep untouched",
                "origin": "generated",
                "styles": rich_style,
            },
        ],
        chapter_id=ch_id,
        with_mask_and_cleanup=True,
    )
    p2, [b3] = _seed_page(
        workspace,
        project_id,
        "002.png",
        [
            {
                "box": (100, 100, 150, 80),
                "source": "「特殊文字」<tag> & \x07bell",
                "translation": "Line A\n\nLine B <special> & \"quoted\" 'ok'",
            }
        ],
        chapter_id=ch_id,
    )
    p3, _ = _seed_page(workspace, project_id, "003.png", [], chapter_id=ch_id)
    _ = p3

    data, filename, media = workspace.export_script(project_id, format="docx", chapter_ids=[ch_id], include_source=True)
    assert filename == "Test Manga - Chapter 1.docx"
    assert media == scripts.SCRIPT_MEDIA_TYPES["docx"]

    # Valid OOXML archive structure
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        assert {"[Content_Types].xml", "_rels/.rels", "word/document.xml", "word/styles.xml", "docProps/core.xml"} <= names

    # Unmodified round-trip produces zero changes and does not bump revision
    rev_before = workspace.project_view(project_id).revision
    noop = workspace.import_script(project_id, data, filename=filename, chapter_id=ch_id, dry_run=False)
    assert noop.format == "docx"
    assert noop.matched_blocks == 3
    assert noop.changed_blocks == 0
    assert noop.unchanged_blocks == 3
    assert noop.unmatched_entries == 0
    assert workspace.project_view(project_id).revision == rev_before

    # Edit block 1 on page 1 (using Word Track Changes <w:del> + <w:ins> and a <w:br/> line break)
    # and block 1 on page 2 (special chars + multiline)
    w = f"{{{scripts.W_NS}}}"

    def edit_doc(xml_bytes: bytes) -> bytes:
        root = ET.fromstring(xml_bytes)
        tables = root.findall(f".//{w}tbl")
        assert len(tables) == 2

        # Page 1, row 1 (index 1, after header): replace translation cell (col 2)
        p1_row1_tc = tables[0].findall(f"{w}tr")[1].findall(f"{w}tc")[2]
        for child in list(p1_row1_tc):
            p1_row1_tc.remove(child)
        p_el = ET.SubElement(p1_row1_tc, f"{w}p")
        del_el = ET.SubElement(p_el, f"{w}del")
        r_del = ET.SubElement(del_el, f"{w}r")
        ET.SubElement(r_del, f"{w}delText").text = "OLD DELETED TEXT"
        ins_el = ET.SubElement(p_el, f"{w}ins")
        r_ins = ET.SubElement(ins_el, f"{w}r")
        ET.SubElement(r_ins, f"{w}t").text = "Proofread line 1"
        ET.SubElement(r_ins, f"{w}br")
        ET.SubElement(r_ins, f"{w}t").text = "Proofread line 2 & <fire> 🔥"

        # Page 2, row 1: change translation
        p2_row1_tc = tables[1].findall(f"{w}tr")[1].findall(f"{w}tc")[2]
        for child in list(p2_row1_tc):
            p2_row1_tc.remove(child)
        for line in ("Updated A", "", "Updated B"):
            p_el = ET.SubElement(p2_row1_tc, f"{w}p")
            r_el = ET.SubElement(p_el, f"{w}r")
            ET.SubElement(r_el, f"{w}t").text = line

        return ET.tostring(root, encoding="utf-8", xml_declaration=True)

    edited_docx = _replace_docx_xml(data, edit_doc)

    # Dry-run preview
    preview = workspace.import_script(project_id, edited_docx, filename="edited.docx", chapter_id=ch_id, dry_run=True)
    assert not preview.applied
    assert preview.matched_blocks == 3
    assert preview.changed_blocks == 2
    assert preview.unchanged_blocks == 1
    assert preview.pages_changed == 2
    assert preview.changes[0].before == "Hello\nWorld"
    assert preview.changes[0].after == "Proofread line 1\nProofread line 2 & <fire> 🔥"
    assert preview.changes[1].after == "Updated A\n\nUpdated B"
    assert workspace.page(project_id, p1).blocks[0].translation == "Hello\nWorld"

    # Apply in one commit
    render_ver_before = workspace.page(project_id, p1).asset_versions["render"]
    applied = workspace.import_script(project_id, edited_docx, filename="edited.docx", chapter_id=ch_id, dry_run=False)
    assert applied.applied
    assert applied.changed_blocks == 2
    assert applied.revision > rev_before

    # Verify page 1 updated block & preserved everything else
    pv1 = workspace.page(project_id, p1)
    assert pv1.asset_versions["render"] != render_ver_before
    blk1, blk2 = pv1.blocks
    assert blk1.layer_id == b1
    assert blk1.translation == "Proofread line 1\nProofread line 2 & <fire> 🔥"
    assert blk1.translation_origin == "user"
    assert blk1.source_text == "こんにちは\n世界"
    assert (blk1.bounds.x, blk1.bounds.y, blk1.bounds.width, blk1.bounds.height) == (40, 50, 120, 90)
    assert blk1.angle == 12.5
    assert blk1.typography.preferred_font == "Wild Words"
    assert blk1.typography.color == "#dc1e28ff"
    assert blk1.typography.stroke_width == 3.5
    assert blk1.typography.writing_mode == "Vertical"
    assert blk1.lettering_style == "shout"
    assert (blk1.visible, blk1.opacity) == (True, 0.9)

    # Unchanged block was NOT touched at all (keeps generated origin and rich styles)
    assert blk2.layer_id == b2
    assert blk2.translation == "Keep untouched"
    assert blk2.translation_origin == "generated"
    assert len(blk2.translation_styles) == 1

    # Mask and cleanup layer preserved untouched
    snap = workspace.session(project_id).snapshot()
    assert snap.asset(p1, "text-mask") is not None
    assert len(pv1.raster_layers) == 1 and pv1.raster_layers[0].kind == "cleanup"

    # Page 2 updated
    pv2 = workspace.page(project_id, p2)
    assert pv2.blocks[0].layer_id == b3
    assert pv2.blocks[0].translation == "Updated A\n\nUpdated B"

    # Single Undo reverts BOTH pages at once
    undone = workspace.undo(project_id)
    assert undone.pages[0].blocks[0].translation == "Hello\nWorld"
    assert undone.pages[1].blocks[0].translation == "Line A\n\nLine B <special> & \"quoted\" 'ok'"
    assert undone.can_redo

    # Redo restores both pages
    redone = workspace.redo(project_id)
    assert redone.pages[0].blocks[0].translation == "Proofread line 1\nProofread line 2 & <fire> 🔥"
    assert redone.pages[1].blocks[0].translation == "Updated A\n\nUpdated B"


def test_docx_without_source_column_roundtrips(workspace):
    project_id = workspace.create_project("No Source").id
    p1, _ = _seed_page(workspace, project_id, "001.png", [{"source": "原文", "translation": "Original TL"}])

    data, _, _ = workspace.export_script(project_id, format="docx", include_source=False)
    w = f"{{{scripts.W_NS}}}"

    def edit_two_col(xml_bytes: bytes) -> bytes:
        root = ET.fromstring(xml_bytes)
        rows = root.findall(f".//{w}tbl/{w}tr")
        header_cells = ["".join(t.text or "" for t in tc.findall(f".//{w}t")) for tc in rows[0].findall(f"{w}tc")]
        assert header_cells == ["#", "Translation"]
        tc = rows[1].findall(f"{w}tc")[1]
        for t in tc.findall(f".//{w}t"):
            t.text = "Edited without source"
        return ET.tostring(root, encoding="utf-8", xml_declaration=True)

    edited = _replace_docx_xml(data, edit_two_col)
    report = workspace.import_script(project_id, edited, filename="no_source.docx")
    assert report.changed_blocks == 1
    assert workspace.page(project_id, p1).blocks[0].translation == "Edited without source"
    assert workspace.page(project_id, p1).blocks[0].source_text == "原文"


def test_labelplus_roundtrip_multiline_bom_and_exported_prefix_matching(workspace):
    project_id = workspace.create_project("Scanlation").id
    p1, _ = _seed_page(
        workspace,
        project_id,
        "001.jpg",
        [
            {"box": (100, 150, 200, 100), "source": "セリフ", "translation": "First line\nSecond line"},
            {"box": (20, 500, 80, 60), "source": "ドーン", "translation": "BOOM!", "role": "sfx"},
        ],
    )
    p2, _ = _seed_page(
        workspace,
        project_id,
        "002.jpg",
        [{"box": (50, 50, 100, 50), "source": "空", "translation": ""}],
    )

    data, filename, media = workspace.export_script(project_id, format="labelplus")
    assert filename == "Scanlation.txt"
    assert media.startswith("text/plain")
    text = data.decode("utf-8")
    assert text.startswith("1,0\n-\n框内\n框外\n-")
    assert ">>>>>>>>[001.jpg]<<<<<<<<" in text
    assert "----------------[1]----------------[0.500,0.333,1]" in text
    assert "----------------[2]----------------[0.150,0.883,2]" in text
    assert ">>>>>>>>[002.jpg]<<<<<<<<" in text

    # Unmodified round-trip -> 0 changes
    noop = workspace.import_script(project_id, data, filename="script.txt")
    assert noop.matched_blocks == 3 and noop.changed_blocks == 0 and noop.unmatched_entries == 0

    # Simulate external LabelPlus/BallonsTranslator edit with UTF-8 BOM, CRLF, internal blank line,
    # and exported prefix filename ("0001_001.png" matching "001.jpg")
    edited_lp = (
        "\ufeff1,0\r\n-\r\n框内\r\n框外\r\n-\r\nEdited\r\n\r\n"
        ">>>>>>>>[0001_001.png]<<<<<<<<\r\n"
        "----------------[1]----------------[0.500,0.333,1]\r\n"
        "Line one!\r\n\r\nLine after blank!\r\n\r\n"
        "----------------[2]----------------[0.150,0.883,2]\r\n"
        "KABOOM — «sfx»!\r\n\r\n"
        ">>>>>>>>[002.PNG]<<<<<<<<\r\n"
        "----------------[1]----------------[0.250,0.125,1]\r\n"
        "Filled in!\r\n"
    ).encode("utf-8")

    report = workspace.import_script(project_id, edited_lp, filename="lp.txt")
    assert report.format == "labelplus"
    assert report.matched_blocks == 3
    assert report.changed_blocks == 3
    assert report.unmatched_entries == 0
    assert workspace.page(project_id, p1).blocks[0].translation == "Line one!\n\nLine after blank!"
    assert workspace.page(project_id, p1).blocks[1].translation == "KABOOM — «sfx»!"
    assert workspace.page(project_id, p2).blocks[0].translation == "Filled in!"


def test_json_roundtrip_matches_by_id_across_reorders_and_protects_missing_blocks(workspace):
    project_id = workspace.create_project("JSON Roundtrip").id
    p1, [b1, b2] = _seed_page(
        workspace,
        project_id,
        "001.png",
        [
            {"box": (10, 10, 100, 40), "source": "一", "translation": "One"},
            {"box": (10, 80, 100, 40), "source": "二", "translation": "Two"},
        ],
    )

    data, filename, media = workspace.export_script(project_id, format="json", page_ids=[p1])
    assert filename == "JSON Roundtrip - 001.json"
    assert media.startswith("application/json")
    payload = json.loads(data.decode("utf-8"))
    assert payload["format"] == "urakatsu-script"
    assert payload["version"] == 1
    assert len(payload["pages"]) == 1
    assert [b["layer_id"] for b in payload["pages"][0]["blocks"]] == [b1, b2]

    # Reorder blocks on the page BEFORE importing back; JSON must still match by layer_id!
    workspace.move_layer(project_id, p1, b1, 1)
    assert [b.layer_id for b in workspace.page(project_id, p1).blocks] == [b2, b1]

    # Edit block b1, set block b2 to null (must skip, not blank), and add a nonexistent block ID
    payload["pages"][0]["blocks"][0]["translation"] = "One (edited by ID)"
    payload["pages"][0]["blocks"][1]["translation"] = None
    payload["pages"][0]["blocks"].append({"index": 3, "layer_id": "deleted-layer-id", "translation": "Ghost"})
    edited = json.dumps(payload).encode("utf-8")

    report = workspace.import_script(project_id, edited, filename="script.json")
    assert report.format == "json"
    assert report.matched_blocks == 1
    assert report.changed_blocks == 1
    assert report.unmatched_entries == 2
    assert any("deleted-layer-id" in u.reason for u in report.unmatched)

    blocks_by_id = {b.layer_id: b for b in workspace.page(project_id, p1).blocks}
    assert blocks_by_id[b1].translation == "One (edited by ID)"
    assert blocks_by_id[b2].translation == "Two"  # untouched!


def test_unmatched_entries_and_multi_chapter_duplicate_page_names(workspace):
    project_id = workspace.create_project("Multi Chapter").id
    ch1 = workspace.project_view(project_id).chapters[0].id
    ch2 = workspace.create_chapter(project_id, "Chapter 2").chapters[1].id

    p1, _ = _seed_page(workspace, project_id, "001.png", [{"source": "一", "translation": "Ch1 P1"}], chapter_id=ch1)
    p2, _ = _seed_page(
        workspace,
        project_id,
        "001.png",
        [
            {"source": "二", "translation": "Ch2 P1 B1"},
            {"source": "三", "translation": "Ch2 P1 B2 (keep me)"},
        ],
        chapter_id=ch2,
    )

    # Import a LabelPlus script scoped to Chapter 2 with a missing page, out-of-range block, and duplicate block
    lp = (
        ">>>>>>>>[001.png]<<<<<<<<\n"
        "----------------[1]----------------[0.5,0.5,1]\n"
        "Ch2 P1 B1 Updated\n\n"
        "----------------[1]----------------[0.5,0.5,1]\n"
        "Duplicate should not clobber\n\n"
        "----------------[5]----------------[0.5,0.5,1]\n"
        "Out of range block\n\n"
        ">>>>>>>>[999.png]<<<<<<<<\n"
        "----------------[1]----------------[0.5,0.5,1]\n"
        "Missing page text\n"
    ).encode("utf-8")

    report = workspace.import_script(project_id, lp, filename="ch2.txt", chapter_id=ch2)
    assert report.matched_blocks == 1
    assert report.changed_blocks == 1
    assert report.unmatched_entries == 3
    assert workspace.page(project_id, p1).blocks[0].translation == "Ch1 P1"  # Chapter 1 untouched
    assert workspace.page(project_id, p2).blocks[0].translation == "Ch2 P1 B1 Updated"
    assert workspace.page(project_id, p2).blocks[1].translation == "Ch2 P1 B2 (keep me)"  # Unmentioned block untouched

    # Project-wide export of both chapters (both have 001.png) disambiguates cleanly on import
    full_lp, _, _ = workspace.export_script(project_id, format="labelplus")
    modified = full_lp.decode("utf-8").replace("Ch1 P1", "Ch1 Updated").replace("Ch2 P1 B1 Updated", "Ch2 Again")
    full_report = workspace.import_script(project_id, modified.encode("utf-8"), filename="all.txt")
    assert full_report.changed_blocks == 2
    assert full_report.unmatched_entries == 0
    assert workspace.page(project_id, p1).blocks[0].translation == "Ch1 Updated"
    assert workspace.page(project_id, p2).blocks[0].translation == "Ch2 Again"


@pytest.mark.asyncio
async def test_http_script_export_and_import_routes(workspace):
    project_id = workspace.create_project("HTTP Scripts").id
    ch_id = workspace.project_view(project_id).chapters[0].id
    p1, _ = _seed_page(workspace, project_id, "001.png", [{"source": "テスト", "translation": "Initial"}], chapter_id=ch_id)

    app = build_app(workspace, UrakatsuServicer(workspace), serve_ui=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for fmt, ext in (("docx", ".docx"), ("labelplus", ".txt"), ("json", ".json")):
            res = await client.get(f"/api/v1/projects/{project_id}/script/export", params={"format": fmt, "chapter": ch_id})
            assert res.status_code == 200, res.text
            assert ext in res.headers["content-disposition"]

        # Export JSON, edit, dry-run preview, then apply (with generic filename to verify content format detection)
        exported = (await client.get(f"/api/v1/projects/{project_id}/script/export", params={"format": "json"})).json()
        exported["pages"][0]["blocks"][0]["translation"] = "Via HTTP"
        raw = json.dumps(exported).encode("utf-8")

        preview = await client.post(
            f"/api/v1/projects/{project_id}/script/import",
            data={"dry_run": "true", "chapter_id": ch_id},
            files={"file": ("upload.dat", raw, "application/octet-stream")},
        )
        assert preview.status_code == 200, preview.text
        pbody = preview.json()
        assert pbody["format"] == "json" and pbody["applied"] is False and pbody["changed_blocks"] == 1
        assert workspace.page(project_id, p1).blocks[0].translation == "Initial"

        applied = await client.post(
            f"/api/v1/projects/{project_id}/script/import",
            data={"dry_run": "false", "chapter_id": ch_id},
            files={"file": ("script.json", raw, "application/json")},
        )
        assert applied.status_code == 200, applied.text
        abody = applied.json()
        assert abody["applied"] is True and abody["changed_blocks"] == 1
        assert workspace.page(project_id, p1).blocks[0].translation == "Via HTTP"

        # Invalid format / corrupt file returns 400
        bad_fmt = await client.get(f"/api/v1/projects/{project_id}/script/export", params={"format": "pdf"})
        assert bad_fmt.status_code == 400
        bad_docx = await client.post(
            f"/api/v1/projects/{project_id}/script/import",
            files={"file": ("broken.docx", b"not a zip", "application/octet-stream")},
        )
        assert bad_docx.status_code == 400
        missing_proj = await client.get("/api/v1/projects/nope/script/export")
        assert missing_proj.status_code == 404


def test_docx_headerless_table_and_paragraph_fallbacks(workspace):
    project_id = workspace.create_project("Fallbacks").id
    p1, _ = _seed_page(
        workspace,
        project_id,
        "001.png",
        [
            {"source": "一", "translation": "Old 1"},
            {"source": "二", "translation": "Old 2"},
        ],
    )

    # 1) Headerless 3-column table (proofreader accidentally deleted header row)
    data, _, _ = workspace.export_script(project_id, format="docx", include_source=True)
    w = f"{{{scripts.W_NS}}}"

    def drop_header_and_edit(xml_bytes: bytes) -> bytes:
        root = ET.fromstring(xml_bytes)
        tbl = root.find(f".//{w}tbl")
        rows = tbl.findall(f"{w}tr")
        tbl.remove(rows[0])  # drop header row
        rows[1].findall(f"{w}tc")[2].find(f".//{w}t").text = "Headerless edit 1"
        return ET.tostring(root, encoding="utf-8", xml_declaration=True)

    report = workspace.import_script(project_id, _replace_docx_xml(data, drop_header_and_edit), filename="headerless.docx")
    assert report.matched_blocks == 2 and report.changed_blocks == 1
    assert workspace.page(project_id, p1).blocks[0].translation == "Headerless edit 1"
    assert workspace.page(project_id, p1).blocks[1].translation == "Old 2"

    # 2) Plain numbered paragraphs inside .docx (no table at all)
    doc = ET.Element(f"{w}document")
    body = ET.SubElement(doc, f"{w}body")
    for line in ("Page 1 — 001.png", "[1] Para edit 1", "2. Para edit 2"):
        p_el = ET.SubElement(body, f"{w}p")
        r_el = ET.SubElement(p_el, f"{w}r")
        ET.SubElement(r_el, f"{w}t").text = line
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zout:
        zout.writestr("word/document.xml", ET.tostring(doc, encoding="utf-8", xml_declaration=True))
    para_report = workspace.import_script(project_id, buf.getvalue(), filename="plain.docx")
    assert para_report.matched_blocks == 2 and para_report.changed_blocks == 2
    assert [b.translation for b in workspace.page(project_id, p1).blocks] == ["Para edit 1", "Para edit 2"]


def test_json_scope_guard_and_clearing_translation(workspace):
    project_id = workspace.create_project("Scope Guard").id
    ch1 = workspace.project_view(project_id).chapters[0].id
    ch2 = workspace.create_chapter(project_id, "Chapter 2").chapters[1].id
    p1, _ = _seed_page(workspace, project_id, "001.png", [{"source": "一", "translation": "Ch1 text"}], chapter_id=ch1)
    p2, _ = _seed_page(workspace, project_id, "001.png", [{"source": "二", "translation": "Ch2 text"}], chapter_id=ch2)

    # Export Chapter 1 JSON, then try importing it against Chapter 2: page ID belongs to Ch1 so Ch2 is NOT overwritten!
    ch1_json, _, _ = workspace.export_script(project_id, format="json", chapter_ids=[ch1])
    payload = json.loads(ch1_json.decode("utf-8"))
    payload["pages"][0]["blocks"][0]["translation"] = "Wrong chapter!"
    guard_report = workspace.import_script(project_id, json.dumps(payload).encode("utf-8"), filename="ch1.json", chapter_id=ch2)
    assert guard_report.matched_blocks == 0 and guard_report.unmatched_entries == 1
    assert workspace.page(project_id, p2).blocks[0].translation == "Ch2 text"

    # Explicit empty string clears translation on matching chapter
    payload["pages"][0]["blocks"][0]["translation"] = ""
    clear_report = workspace.import_script(project_id, json.dumps(payload).encode("utf-8"), filename="ch1.json", chapter_id=ch1)
    assert clear_report.changed_blocks == 1
    assert workspace.page(project_id, p1).blocks[0].translation == ""

