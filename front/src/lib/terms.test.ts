import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { expect, it } from "vitest";

import { displayText } from "./terms";

it("no screen source carries the retired term 期待回収率", () => {
  const files = ["src", "../admin/src"].flatMap((dir) =>
    (readdirSync(dir, { recursive: true }) as string[])
      .filter((path) => /\.(tsx?|css)$/.test(path))
      .filter((path) => !/\.test\.tsx?$|(^|\/)tests\/|schema\.d\.ts$|(^|\/)terms\.ts$/.test(path))
      .map((path) => join(dir, path)));
  expect(files.length).toBeGreaterThan(80);
  expect(files.filter((path) => readFileSync(path, "utf8").includes("期待回収率"))).toEqual([]);
});

it("rewords the term in texts that come from the API", () => {
  expect(displayText("15 seed 平均の期待回収率が 120% 超")).toBe("15 seed 平均の勝率×オッズが 120% 超");
});
