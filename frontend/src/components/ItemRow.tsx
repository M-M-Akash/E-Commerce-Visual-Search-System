import type { CSSProperties } from "react";
import { colorFor } from "../colors";
import type { Group } from "../groups";

interface Props {
  group: Group;
  index: number;
  active: boolean;
  stopped: boolean;
  onActive: (index: number | null) => void;
}

/** One detected item (or pair) and the closest products in the gallery. */
export function ItemRow({ group, index, active, stopped, onActive }: Props) {
  return (
    <section
      id={`item-${index}`}
      className={`item ${active ? "active" : ""}`}
      style={{ "--item": colorFor(index) } as CSSProperties}
      onMouseEnter={() => onActive(index)}
      onMouseLeave={() => onActive(null)}
    >
      <header>
        <h2>{group.category}</h2>
        <p>{Math.round(group.score * 100)}% sure</p>
      </header>

      {group.matches === null ? (
        stopped ? (
          <p className="note">Matches didn't load.</p>
        ) : (
          <ul className="products" aria-label={`Searching for ${group.category}`}>
            {[0, 1, 2, 3].map((n) => (
              <li key={n} className="placeholder" />
            ))}
          </ul>
        )
      ) : group.matches.length === 0 ? (
        <p className="note">No close match in the gallery.</p>
      ) : (
        <ul className="products">
          {group.matches.map((match) => (
            <li key={match.image_id}>
              <a href={match.image_url} target="_blank" rel="noreferrer">
                <img src={match.image_url} alt={`Matching ${match.category}`} />
              </a>
              <p>Similarity {match.score.toFixed(2)}</p>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
