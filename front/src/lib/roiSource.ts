/** Where a shown ROI view came from, read from its `logic_version` (Feature 208).
 *
 * - sealed slot: a judgment record of a time slot (10時 / 発走N分前), `jrdb-stable-slot-v1;…`
 * - morning8: the saved stable forecast priced at the saved 08:00 quote, `jrdb-stable-morning8-v1;…`
 *   (display only, never a judgment record)
 * Both use the JRDB stable forecast, which takes no market price as input. */
const SLOT = "jrdb-stable-slot-v1;";
const MORNING8 = "jrdb-stable-morning8-v1;";

export function isSealedSlot(logicVersion: string | undefined | null): boolean {
  return !!logicVersion?.startsWith(SLOT);
}

export function isMorning8(logicVersion: string | undefined | null): boolean {
  return !!logicVersion?.startsWith(MORNING8);
}

/** The JRDB stable forecast (no market input): a sealed slot or the eight-o'clock view. */
export function isStableForecast(logicVersion: string | undefined | null): boolean {
  return isSealedSlot(logicVersion) || isMorning8(logicVersion);
}

/** When the published body weights were read, if the shown forecast includes them (specs/235), or null for the morning forecast. */
export function bodyWeightReadAt(logicVersion: string | undefined | null): string | null {
  return isSealedSlot(logicVersion) ? /;bodyweight=([^;]+)/.exec(logicVersion!)?.[1] ?? null : null;
}
