import { TOP_K } from "./api";
import type { Match } from "./types";
import type { Item } from "./useSearch";

// Detected separately but almost always one product: a pair. Two bags or tops may differ.
const PAIRED = new Set(["shoes"]);

/** One product row: a detected item, or all the items of a paired category. */
export interface Group {
  category: string;
  score: number; // the most confident detection in it
  indices: number[]; // which detected items (boxes) belong to it
  matches: Match[] | null; // null until at least one of its items has results
}

export function groupItems(items: Item[]): Group[] {
  const groups: Group[] = [];
  items.forEach((item, index) => {
    const pair = PAIRED.has(item.category) ? groups.find((g) => g.category === item.category) : undefined;
    if (!pair) {
      groups.push({ category: item.category, score: item.score, indices: [index], matches: item.matches });
      return;
    }
    pair.indices.push(index);
    pair.score = Math.max(pair.score, item.score);
    if (item.matches) pair.matches = combine(pair.matches ?? [], item.matches);
  });
  return groups;
}

/** Each product once, with its higher score, best first. */
function combine(a: Match[], b: Match[]): Match[] {
  const best = new Map<string, Match>();
  for (const match of [...a, ...b]) {
    const seen = best.get(match.product_id);
    if (!seen || match.score > seen.score) best.set(match.product_id, match);
  }
  return [...best.values()].sort((x, y) => y.score - x.score).slice(0, TOP_K);
}
