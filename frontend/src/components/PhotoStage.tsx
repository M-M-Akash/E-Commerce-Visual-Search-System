import type { CSSProperties } from "react";
import { colorFor } from "../colors";
import type { Group } from "../groups";
import type { SearchState } from "../useSearch";

interface Props {
  state: SearchState;
  groups: Group[]; // boxes in the same group share a colour and a row
  active: number | null;
  onActive: (index: number | null) => void;
}

/** The uploaded photo with a box over every detected item. */
export function PhotoStage({ state, groups, active, onActive }: Props) {
  const { photoUrl, size, items, phase } = state;
  if (!photoUrl) return null;

  const area = (i: number) => (items[i].box.x2 - items[i].box.x1) * (items[i].box.y2 - items[i].box.y1);
  // Draw large boxes first so small ones (a hat inside a coat box) stay clickable on top.
  const order = items.map((_, i) => i).sort((a, b) => area(b) - area(a));

  return (
    <div className={`stage ${phase === "detecting" ? "scanning" : ""}`}>
      <img src={photoUrl} alt="Your photo" />
      {size &&
        order.map((i) => {
          const { box, category } = items[i];
          const row = groups.findIndex((group) => group.indices.includes(i));
          // Percentages of the original size keep boxes aligned at any screen width.
          const style = {
            "--item": colorFor(row),
            left: `${(box.x1 / size.width) * 100}%`,
            top: `${(box.y1 / size.height) * 100}%`,
            width: `${((box.x2 - box.x1) / size.width) * 100}%`,
            height: `${((box.y2 - box.y1) / size.height) * 100}%`,
          } as CSSProperties;
          return (
            <button
              key={i}
              type="button"
              className={`box ${active === row ? "active" : ""}`}
              style={style}
              onMouseEnter={() => onActive(row)}
              onMouseLeave={() => onActive(null)}
              onFocus={() => onActive(row)}
              onBlur={() => onActive(null)}
              onClick={() =>
                document.getElementById(`item-${row}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" })
              }
              aria-label={`Show matches for ${category}`}
            >
              <span>{category}</span>
            </button>
          );
        })}
    </div>
  );
}
