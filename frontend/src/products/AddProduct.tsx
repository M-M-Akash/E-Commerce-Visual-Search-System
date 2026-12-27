import { useState, type FormEvent } from "react";
import { createProduct, type Kind, type Product } from "./api";
import { ACCEPTED } from "./upload";

interface Props {
  categories: string[];
  onAdded: (product: Product, files: Record<Kind, File>) => void;
}

const NOTHING: Record<Kind, File | null> = { positive: null, anchor: null };

export function AddProduct({ categories, onAdded }: Props) {
  const [name, setName] = useState("");
  const [category, setCategory] = useState("");
  const [files, setFiles] = useState(NOTHING);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const { positive, anchor } = files;
    if (!positive || !anchor) return setError("Choose both a positive and an anchor image.");
    setSaving(true);
    setError(null);
    try {
      onAdded(await createProduct(name, category), { positive, anchor });
      setName("");
      setFiles(NOTHING); // the category stays: products often come in batches of one kind
    } catch (failure) {
      setError((failure as Error).message);
    }
    setSaving(false);
  };

  const photo = (kind: Kind, title: string, hint: string) => (
    <div className="photos-field">
      <h3>{title}</h3>
      <p className="note">{hint}</p>
      <label className="pick quiet">
        {files[kind] ? "Change photo" : "Choose photo"}
        <input
          type="file"
          accept={ACCEPTED.join()}
          aria-label={title}
          onChange={(event) => {
            const chosen = event.target.files?.[0];
            event.target.value = ""; // so the same file can be chosen again
            if (chosen) setFiles((previous) => ({ ...previous, [kind]: chosen }));
          }}
        />
      </label>
      {files[kind] && <p className="names">{files[kind].name}</p>}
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
      {photo("positive", "Positive image", "A clean product photo. Shown in search.")}
      {photo("anchor", "Anchor image", "The same item being worn, already cropped to the item. Only used for training.")}
      <div className="submit">
        <button className="pick" disabled={saving}>{saving ? "Adding" : "Add product"}</button>
        {error && <p className="error" role="alert">{error}</p>}
      </div>
    </form>
  );
}
