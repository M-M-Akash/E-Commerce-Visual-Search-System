import { useState, type FormEvent } from "react";
import {
  completePhoto, deletePhoto, deleteProduct, KINDS, updateProduct,
  type Kind, type Positive, type Product,
} from "./api";
import { ACCEPTED, type Upload } from "./upload";

interface Props {
  product: Product;
  categories: string[];
  uploads: Upload[];
  onChanged: () => void; // something on the server changed; reload the list
  onAddPhoto: (kind: Kind, file: File) => void;
  onRetryUpload: (upload: Upload) => void;
  onDismissUpload: (upload: Upload) => void;
}

const TITLE: Record<Kind, string> = { positive: "Positive image", anchor: "Anchor image" };
const STATUS: Record<Positive["status"], string> = {
  pending: "Waiting for the worker",
  processing: "Processing",
  indexed: "Searchable",
  failed: "Failed",
};

export function ProductCard(props: Props) {
  const { product, categories, uploads, onChanged } = props;
  const [editing, setEditing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  /** Runs a change and reloads, or shows why it was refused. */
  const change = async (action: () => Promise<unknown>) => {
    setError(null);
    try {
      await action();
      onChanged();
      return true;
    } catch (failure) {
      setError((failure as Error).message);
      return false;
    }
  };

  const save = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const changes = { name: String(form.get("name")), category: String(form.get("category")) };
    if (await change(() => updateProduct(product.id, changes))) setEditing(false);
  };

  /** The uploaded photo, its upload, or a button to add it. */
  const photo = (kind: Kind) => {
    const upload = uploads.find((candidate) => candidate.kind === kind);
    if (upload)
      return (
        <div className="upload">
          <span>{upload.file.name}</span>
          {upload.state === "failed" ? (
            <>
              <span className="bad" role="alert">{upload.error}</span>
              <button className="text" onClick={() => props.onRetryUpload(upload)}>Try again</button>
              <button className="text" onClick={() => props.onDismissUpload(upload)}>Dismiss</button>
            </>
          ) : (
            <progress value={upload.progress} aria-label={`Uploading ${upload.file.name}`} />
          )}
        </div>
      );

    const stored = product[kind];
    if (!stored?.image_url)
      return (
        <>
          <p className="bad">{kind === "positive" ? "Positive missing" : "Anchor missing"}</p>
          <label className="pick quiet">
            Choose photo
            <input
              type="file" accept={ACCEPTED.join()} aria-label={`Add ${kind} to ${product.name}`}
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.target.value = "";
                if (file) props.onAddPhoto(kind, file);
              }}
            />
          </label>
        </>
      );

    const positive = kind === "positive" ? product.positive : null;
    const failed = positive?.status === "failed";
    return (
      <>
        <div className="frame"><img src={stored.image_url} alt="" loading="lazy" /></div>
        <p className={failed ? "bad" : ""}>{positive ? (positive.error ?? STATUS[positive.status]) : "Stored for training"}</p>
        {failed && (
          <button className="text" onClick={() => change(() => completePhoto(product.id, kind))}>Try again</button>
        )}
        <button
          className="text bad"
          aria-label={`Delete ${kind} of ${product.name}`}
          onClick={() =>
            confirm("Delete this photo? This can't be undone.") &&
            change(() => deletePhoto(product.id, kind))
          }
        >
          Delete
        </button>
      </>
    );
  };

  return (
    <li className="product">
      <header>
        {editing ? (
          <form className="edit" onSubmit={save}>
            <input name="name" aria-label="Product name" defaultValue={product.name} required maxLength={200} />
            <select name="category" aria-label="Category" defaultValue={product.category}>
              {categories.map((name) => <option key={name}>{name}</option>)}
            </select>
            <button className="pick">Save</button>
            <button type="button" className="text" onClick={() => setEditing(false)}>Cancel</button>
          </form>
        ) : (
          <div className="about">
            <h2>{product.name}</h2>
            <p>
              <span className="category">{product.category}</span>
              {`, product ${product.id}`}
            </p>
          </div>
        )}
        <div className="actions">
          {!editing && <button className="text" onClick={() => setEditing(true)}>Edit</button>}
          <button
            className="text bad"
            onClick={() =>
              confirm(`Delete "${product.name}" and its photos? This can't be undone.`) &&
              change(() => deleteProduct(product.id))
            }
          >
            Delete product
          </button>
        </div>
      </header>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="pair">
        {KINDS.map((kind) => (
          <section key={kind}>
            <h3>{TITLE[kind]}</h3>
            {photo(kind)}
          </section>
        ))}
      </div>
    </li>
  );
}
