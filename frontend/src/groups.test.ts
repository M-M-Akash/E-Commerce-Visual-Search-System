import { expect, test } from "vitest";
import { groupItems } from "./groups";
import type { Match } from "./types";
import type { Item } from "./useSearch";

const match = (id: string, score: number): Match => ({
  product_id: id,
  image_id: id,
  score,
  category: "shoes",
  image_url: `/${id}`,
  width: null,
  height: null,
});
const item = (category: string, score: number, matches: Match[] | null): Item => ({
  category,
  score,
  matches,
  box: { x1: 0, y1: 0, x2: 1, y2: 1 },
});

test("puts both shoes in one row, listing each product once with its best score", () => {
  const groups = groupItems([
    item("shoes", 0.7, [match("a", 0.84), match("b", 0.4)]),
    item("hat", 0.9, []),
    item("shoes", 0.8, [match("b", 0.5), match("c", 0.6), match("a", 0.82)]),
  ]);

  expect(groups.map((g) => [g.category, g.indices])).toEqual([["shoes", [0, 2]], ["hat", [1]]]);
  expect(groups[0].score).toBe(0.8);
  expect(groups[0].matches?.map((m) => [m.image_id, m.score])).toEqual([["a", 0.84], ["c", 0.6], ["b", 0.5]]);
});

test("lists a product once when each shoe matched a different photo of it", () => {
  const photo = (imageId: string, score: number) => ({ ...match("a", score), image_id: imageId });
  const [group] = groupItems([
    item("shoes", 0.7, [photo("front", 0.6)]),
    item("shoes", 0.6, [photo("side", 0.8)]),
  ]);
  expect(group.matches?.map((m) => m.image_id)).toEqual(["side"]);
});

test("shows the first shoe's products while the second is still searching", () => {
  const [group] = groupItems([item("shoes", 0.7, [match("a", 0.8)]), item("shoes", 0.6, null)]);
  expect(group.matches?.map((m) => m.image_id)).toEqual(["a"]);
});

test("is still loading until one of the pair has answered", () => {
  expect(groupItems([item("shoes", 0.7, null), item("shoes", 0.6, null)])[0].matches).toBeNull();
});

test("keeps other repeated categories apart, since two bags can be different things", () => {
  expect(groupItems([item("bag", 0.7, []), item("bag", 0.6, [])])).toHaveLength(2);
});
