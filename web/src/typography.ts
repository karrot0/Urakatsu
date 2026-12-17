// Typography values shared by the type bar (RightPanel) and the type keys on the canvas.

import type { Typography } from "./gen/urakatsu/v1/urakatsu_pb";

/** Leading is a multiple of the size; unset is Photoshop's automatic 120%. */
export const AUTO_LEADING = 1.2;
export const MIN_LEADING = 0.5;
export const MAX_LEADING = 5;
/** Photoshop's Alt+Up and Alt+Down step leading by 2 points, as many pixels of it. */
export const LEADING_STEP_PX = 2;
/** Tracking is in thousandths of an em after each character, Photoshop's range; Alt+Left and Alt+Right step it by 20. */
export const MIN_TRACKING = -1000;
export const MAX_TRACKING = 10000;
export const TRACKING_STEP = 20;
export const MIN_SIZE = 0.5;
export const MAX_SIZE = 300;

export const DEFAULT_TYPOGRAPHY = {
  $typeName: "urakatsu.v1.Typography",
  preferredFont: "",
  fontStyle: "",
  autoFit: true,
  alignment: "",
  writingMode: "",
} as Typography;

export const clampTo = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

/** The proto names of `patch`'s properties, which the service merges into the layer's style. */
export const typographyFields = (patch: Partial<Typography>): string[] => Object.keys(patch).map((key) => key.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`));
