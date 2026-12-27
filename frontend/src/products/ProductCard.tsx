import { useEffect, useState, type FormEvent } from "react";
import {
  completePhoto, deletePhoto, deleteProduct, getProduct, updateProduct,
  type Kind, type Photo, type ProductDetail, type ProductSummary,
} from "./api";
import { ACCEPTED, type Upload } from "./upload";

interface Props {
  product: ProductSummary;
  categories: string[];
  uploads: Upload[];
  open: boolean;
  onToggle: () => void;
  onChanged: () => void; // something on the server changed; reload the list
  onAddPhotos: (kind: Kind, files: File[]) => void;
  onRetryUpload: (upload: Upload) => void;
  onDismissUpload: (upload: Upload) => void;
}

const STATUS: Record<Photo["status"], string> = {
  pending: "Waiting for the worker",
  processing: "Processing",
  indexed: "Searchable",
  ready: "Item found",
  failed: "Failed",
};

export function ProductCard(props: Props) {
  const { product, categories, uploads, open, onToggle, onChanged } = props;
  const [detail, setDetail] = useState<ProductDetail | null>(null);
  const [editing, setEditing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // The list is reloaded while photos are being processed; follow it with the open card.
  useEffect(() => {
    if (!open) return;
    let current = true;
    getProduct(product.id).then(
      (loaded) => current && setDetail(loaded),
      (failure: Error) => current && setError(failure.message),
    );
    return () => void (current = false);
  }, [open, product]);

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

  const count = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

  return (
    <li className="product">
      <header>
        {product.cover_url ? <img className="cover" src={product.cover_url} alt="" /> : <div className="cover" />}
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
              {`, ${count(product.positives, "positive")}, ${count(product.anchors, "anchor")}`}
              {product.waiting > 0 && `, ${product.waiting} waiting`}
              {product.failed > 0 && <strong className="bad">{`, ${product.failed} failed`}</strong>}
            </p>
          </div>
        )}
        <div className="actions">
          <button className="text" aria-expanded={open} onClick={onToggle}>{open ? "Hide photos" : "Show photos"}</button>
          {!editing && <button className="text" onClick={() => setEditing(true)}>Edit</button>}
          <button
            className="text bad"
            onClick={() =>
              confirm(`Delete "${product.name}" and all its photos? This can't be undone.`) &&
              change(() => deleteProduct(product.id))
            }
          >
            Delete
          </button>
        </div>
      </header>
      {error && <p className="error" role="alert">{error}</p>}

      {open && detail && (
        <div className="kinds">
          {(["positives", "anchors"] as const).map((kind) => (
            <section key={kind}>
              <h3>{kind === "positives" ? "Positive images" : "Anchor images"}</h3>
              <ul className="photos">
                {detail[kind].filter((photo) => photo.size_bytes !== null).map((photo) => (
                  <li key={photo.id}>
                    <PhotoView photo={photo} category={detail.category} />
                    <p className={photo.status === "failed" ? "bad" : ""}>{photo.error ?? STATUS[photo.status]}</p>
                    {photo.status === "failed" && (
                      <button className="text" onClick={() => change(() => completePhoto(product.id, kind, photo.id))}>
                        Try again
                      </button>
                    )}
                    <button
                      className="text bad"
                      onClick={() =>
                        confirm("Delete this photo? This can't be undone.") &&
                        change(() => deletePhoto(product.id, kind, photo.id))
                      }
                    >
                      Delete
                    </button>
                  </li>
                ))}
              </ul>
              {uploads.filter((upload) => upload.kind === kind).map((upload) => (
                <div className="upload" key={upload.id}>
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
              ))}
              <label className="pick quiet">
                Add photos
                <input
                  type="file" multiple accept={ACCEPTED.join()} aria-label={`Add ${kind}`}
                  onChange={(event) => {
                    const files = [...(event.target.files ?? [])];
                    event.target.value = "";
                    if (files.length) props.onAddPhotos(kind, files);
                  }}
                />
              </label>
            </section>
          ))}
        </div>
      )}
    </li>
  );
}

/** A positive as it is. An anchor with its item boxed, next to the part used for training. */
function PhotoView({ photo, category }: { photo: Photo; category: string }) {
  const { box, width, height, image_url } = photo;
  if (!image_url) return <div className="frame" />;
  if (!box || !width || !height) return <div className="frame"><img src={image_url} alt="" loading="lazy" /></div>;

  const [w, h] = [box.x2 - box.x1, box.y2 - box.y1];
  const percent = (part: number, whole: number) => `${(part / whole) * 100}%`;
  return (
    <div className="anchor">
      <div className="boxed">
        <img src={image_url} alt="Whole photo" loading="lazy" />
        <span style={{ left: percent(box.x1, width), top: percent(box.y1, height), width: percent(w, width), height: percent(h, height) }} />
      </div>
      <div className="crop" style={{ aspectRatio: `${w} / ${h}` }}>
        <img
          src={image_url} alt={`The ${category} found in it`} loading="lazy"
          style={{ width: percent(width, w), left: percent(-box.x1, w), top: percent(-box.y1, h) }}
        />
      </div>
    </div>
  );
}
