import { useState, type ChangeEvent, type DragEvent } from "react";
import { ItemRow } from "./components/ItemRow";
import { PhotoStage } from "./components/PhotoStage";
import { groupItems } from "./groups";
import { useSearch } from "./useSearch";

export function App() {
  const { state, search } = useSearch();
  const [active, setActive] = useState<number | null>(null);
  const [dragging, setDragging] = useState(false);
  const { phase, items, error, photoUrl } = state;

  const start = (file: File | undefined) => {
    if (!file) return;
    setActive(null);
    void search(file);
  };
  const onPick = (event: ChangeEvent<HTMLInputElement>) => {
    start(event.target.files?.[0]);
    event.target.value = ""; // so choosing the same photo again searches again
  };
  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    start(event.dataTransfer.files[0]);
  };

  const groups = groupItems(items); // a pair of shoes is one row
  const found = groups.filter((group) => group.matches !== null).length;
  const status = {
    idle: "",
    detecting: "Looking for items in your photo",
    matching: `Found ${groups.length} items. Matched ${found}`,
    done: groups.length ? `Found ${groups.length} items` : "",
    error: "",
  }[phase];

  const picker = (label: string) => (
    <label className="pick">
      {label}
      <input type="file" accept="image/jpeg,image/png,image/webp" onChange={onPick} />
    </label>
  );

  return (
    <main
      className={dragging ? "dragging" : ""}
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(event) => !event.currentTarget.contains(event.relatedTarget as Node) && setDragging(false)}
      onDrop={onDrop}
    >
      <div className="top">
        <h1>Find the look</h1>
        {photoUrl && picker("Choose another photo")}
      </div>
      <p className="status" role="status">{status}</p>
      {error && <p className="error" role="alert">{error}</p>}

      {!photoUrl ? (
        <div className="drop">
          <p>Drop a photo of someone wearing the clothes you like.</p>
          {picker("Choose a photo")}
          <p className="note">JPEG, PNG or WebP, up to 10 MB.</p>
        </div>
      ) : (
        <div className="results">
          <PhotoStage state={state} groups={groups} active={active} onActive={setActive} />
          <div className="items">
            {groups.map((group, i) => (
              <ItemRow
                key={group.indices[0]}
                group={group}
                index={i}
                active={active === i}
                stopped={phase === "error"}
                onActive={setActive}
              />
            ))}
            {phase === "done" && items.length === 0 && (
              <p className="note">No clothing or accessories found. Try a photo that shows more of the outfit.</p>
            )}
          </div>
        </div>
      )}
    </main>
  );
}
