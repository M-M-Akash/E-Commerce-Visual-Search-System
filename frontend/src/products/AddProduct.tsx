import { useState, type FormEvent } from "react";
import { createProduct, type Kind, type Product } from "./api";
import { ACCEPTED } from "./upload";

interface Props {
  categories: string[];
  onAdded: (product: Product, files: Record<Kind, File[]>) => void;
}

const NOTHING: Record<Kind, File[]> = { positives: [], anchors: [] };

export function AddProduct({ categories, onAdded }: Props) {
  const [name, setName] = useState("");
  const [category, setCategory] = useState("");
  const [files, setFiles] = useState(NOTHING);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!files.positives.length) return setError("Choose at least one product photo.");
    setSaving(true);
    setError(null);
    try {
      onAdded(await createProduct(name, category), files);
      setName("");
      setFiles(NOTHING); // the category stays: products often come in batches of one kind
    } catch (failure) {
      setError((failure as Error).message);
    }
    setSaving(false);
  };

  const photos = (kind: Kind, title: string, hint: string) => (
    <div className="photos-field">
      <h3>{title}</h3>
      <p className="note">{hint}</p>
      <label className="pick quiet">
        {files[kind].length ? `${files[kind].length} chosen. Change` : "Choose photos"}
        <input
          type="file"
          multiple
          accept={ACCEPTED.join()}
          aria-label={title}
          onChange={(event) => {
            const chosen = [...(event.target.files ?? [])];
            event.target.value = ""; // so the same files can be chosen again
            if (chosen.length) setFiles((previous) => ({ ...previous, [kind]: chosen }));
          }}
        />
      </label>
      {files[kind].length > 0 && <p className="names">{files[kind].map((file) => file.name).join(", ")}</p>}
    </div>
  );

  return (
    <form className="add" onSubmit={submit}>
      <label className="field">
        Product name
        <input value={name} onChange={(e) => setName(e.target.value)} required maxLength={200}
          placeholder="Canvas tote, cream" />
      </label>
      <label className="field">
        Category
        <select value={category} onChange={(e) => setCategory(e.target.value)} required>
          <option value="" disabled>Choose one</option>
          {categories.map((name) => <option key={name}>{name}</option>)}
        </select>
      </label>
      {photos("positives", "Positive images", "Clean product photos of one colour. Shown in search.")}
      {photos("anchors", "Anchor images", "Someone wearing or carrying it. Optional, never shown in search.")}
      <div className="submit">
        <button className="pick" disabled={saving}>{saving ? "Adding" : "Add product"}</button>
        {error && <p className="error" role="alert">{error}</p>}
      </div>
    </form>
  );
}
