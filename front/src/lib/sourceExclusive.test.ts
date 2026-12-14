import { describe, expect, it } from "vitest";

import { native180PlaceHeads, TOP2_ORDER_WITHHELD, TOP2_USER_AUTHORIZED } from "./sourceExclusive";

describe("native independent head qualification", () => {
  it("retains the exact top3 value when top2 did not qualify", () => {
    expect(native180PlaceHeads(.2, null, .712345, "top2_quality_not_pass"))
      .toEqual({ top2: null, top3: .712345 });
    expect(native180PlaceHeads(.2, .1, .7, "top2_quality_not_pass"))
      .toEqual({ top2: null, top3: .7 });
  });

  it("allows either independently known head without inventing the other", () => {
    expect(native180PlaceHeads(.2, null, .2, null)).toEqual({ top2: null, top3: .2 });
    expect(native180PlaceHeads(.2, .4, null, "top3_quality_not_pass"))
      .toEqual({ top2: .4, top3: null });
  });

  it.each([
    [.2, null, .1], [.2, .1, .7], [.2, .8, .7],
    [.2, null, 1.1], [.2, NaN, .7], [null, .4, .7],
  ] as const)("hides both heads for an invalid known pair %s/%s/%s", (win, top2, top3) => {
    expect(native180PlaceHeads(win, top2, top3, null)).toEqual({ top2: null, top3: null });
  });

  it("shows a user-authorized top2 beside top3 and still applies the order rule", () => {
    expect(native180PlaceHeads(.2, .4, .7, TOP2_USER_AUTHORIZED)).toEqual({ top2: .4, top3: .7 });
    expect(native180PlaceHeads(.2, .2, .2, TOP2_USER_AUTHORIZED)).toEqual({ top2: .2, top3: .2 });
    expect(native180PlaceHeads(.2, .1, .7, TOP2_USER_AUTHORIZED)).toEqual({ top2: null, top3: null });
    expect(native180PlaceHeads(.2, .8, .7, TOP2_USER_AUTHORIZED)).toEqual({ top2: null, top3: null });
    expect(native180PlaceHeads(.2, null, null, TOP2_USER_AUTHORIZED)).toEqual({ top2: null, top3: null });
  });

  it("keeps top3 when the authorized top2 alone was withheld for the race", () => {
    expect(native180PlaceHeads(.2, null, .7, TOP2_ORDER_WITHHELD)).toEqual({ top2: null, top3: .7 });
    expect(native180PlaceHeads(.2, .4, .7, TOP2_ORDER_WITHHELD)).toEqual({ top2: null, top3: .7 });
    expect(native180PlaceHeads(.2, null, .1, TOP2_ORDER_WITHHELD)).toEqual({ top2: null, top3: null });
  });

  it("keeps hiding both heads for a reason it does not know", () => {
    expect(native180PlaceHeads(.2, .4, .7, "top2_quality_fail_someone_else_authorized"))
      .toEqual({ top2: null, top3: null });
    expect(native180PlaceHeads(.2, .4, .7, "native_heads_unavailable"))
      .toEqual({ top2: null, top3: null });
  });

  it("does not ignore a reason rejecting the whole saved probability input", () => {
    expect(native180PlaceHeads(.2, null, .7, "inconsistent_probabilities"))
      .toEqual({ top2: null, top3: null });
  });
});
