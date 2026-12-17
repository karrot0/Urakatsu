import assert from "node:assert/strict";
import test from "node:test";

import {
  MIN_SLICE_HEIGHT,
  buildRestitchPrompt,
  cutsChanged,
  hasRenderableWork,
  initialCutsFromItems,
  insertCut,
  moveCut,
  removeCut,
  slicesFromCuts,
  visibleSliceWindow,
} from "./webtoonCuts.ts";

test("hasRenderableWork recognizes pipeline stages, manual layers, and manual translations", () => {
  assert.equal(hasRenderableWork({ stages: [], rasterLayers: [], blocks: [] }), false);
  assert.equal(hasRenderableWork({ stages: [{ done: false }], rasterLayers: [], blocks: [{ translation: "   " }] }), false);
  assert.equal(hasRenderableWork({ stages: [{ done: true }], rasterLayers: [], blocks: [] }), true);
  assert.equal(hasRenderableWork({ stages: [], rasterLayers: [{ id: "layer-1" }], blocks: [] }), true);
  assert.equal(hasRenderableWork({ stages: [], rasterLayers: [], blocks: [{ translation: "Hello!" }] }), true);
});

test("visibleSliceWindow virtualizes slices to the visible viewport plus buffer", () => {
  const items = Array.from({ length: 20 }, (_, i) => ({
    top: i * 1000,
    page: { id: `p${i}`, width: 800, height: 1000 },
  }));
  // Viewport around y=10000..11000 at zoom=1 with padY=100 -> buffer=1000 -> 9000..12000 -> slices 8..12.
  const [start, end] = visibleSliceWindow(items, 10100, 1000, 100, 1);
  assert.equal(start, 8);
  assert.equal(end, 12);
  // Top of strip clamps cleanly to index 0.
  const [topStart, topEnd] = visibleSliceWindow(items, 0, 800, 100, 1);
  assert.equal(topStart, 0);
  assert.ok(topEnd >= 1 && topEnd < 5);
});

test("visual cut-line operations clamp, insert, move, and remove slices cleanly", () => {
  const items = [
    { top: 0, page: { id: "a", width: 800, height: 1000 } },
    { top: 1000, page: { id: "b", width: 800, height: 1000 } },
    { top: 2000, page: { id: "c", width: 800, height: 1000 } },
  ];
  const base = initialCutsFromItems(items);
  assert.deepEqual(base, [1000, 2000]);

  // Moving cut 0 respects MIN_SLICE_HEIGHT from top (0) and next cut (2000).
  assert.deepEqual(moveCut(base, 0, 10, 3000), [MIN_SLICE_HEIGHT, 2000]);
  assert.deepEqual(moveCut(base, 0, 1995, 3000), [2000 - MIN_SLICE_HEIGHT, 2000]);
  assert.deepEqual(moveCut(base, 0, 1240, 3000), [1240, 2000]);

  // Inserting a cut keeps cuts sorted and rejects slices too small to split.
  const inserted = insertCut(base, 1500, 3000);
  assert.deepEqual(inserted, [1000, 1500, 2000]);
  assert.equal(insertCut([100], 50, 200), null);

  // Removing a cut merges adjacent slices.
  const removed = removeCut(inserted!, 1);
  assert.deepEqual(removed, [1000, 2000]);
  assert.equal(cutsChanged(base, removed), false);
  assert.equal(cutsChanged(base, inserted!), true);

  assert.deepEqual(slicesFromCuts([800, 2100], 3000), [
    { top: 0, bottom: 800, height: 800 },
    { top: 800, bottom: 2100, height: 1300 },
    { top: 2100, bottom: 3000, height: 900 },
  ]);
});

test("buildRestitchPrompt handles empty chapters, Manga->Webtoon switch, and worked-page warnings", () => {
  // No pages -> no prompt.
  assert.equal(
    buildRestitchPrompt({ chapters: [{ id: "c1", name: "Ch 1", pageIds: [] }], pages: [] }, "format"),
    null,
  );

  // Unworked chapters on Manga -> Webtoon switch -> non-dangerous confirmation prompt.
  const unworked = buildRestitchPrompt(
    {
      chapters: [
        { id: "c1", name: "Episode 1", pageIds: ["p1", "p2"] },
        { id: "c2", name: "Episode 2", pageIds: ["p3"] },
      ],
      pages: [
        { id: "p1", stages: [] },
        { id: "p2", stages: [] },
        { id: "p3", stages: [] },
      ],
    },
    "format",
  );
  assert.ok(unworked);
  assert.deepEqual(unworked.chapterIds, ["c1", "c2"]);
  assert.equal(unworked.title, "Restitch 2 existing chapters for Webtoon?");
  assert.equal(unworked.action, "Restitch now");
  assert.equal(unworked.cancel, "Keep as is");
  assert.equal(unworked.danger, false);

  // Worked pages -> warns about discarded work and marks danger=true.
  const worked = buildRestitchPrompt(
    {
      chapters: [{ id: "c1", name: "Episode 1", pageIds: ["p1", "p2"] }],
      pages: [
        { id: "p1", stages: [{ stage: "detection", done: true }] },
        { id: "p2", stages: [] },
      ],
    },
    "settings",
  );
  assert.ok(worked);
  assert.equal(worked.title, "Apply new stitch settings to Episode 1?");
  assert.match(worked.description, /Work on 1 page/);
  assert.equal(worked.danger, true);
});
