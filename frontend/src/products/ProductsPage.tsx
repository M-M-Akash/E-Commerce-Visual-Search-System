import { useCallback, useEffect, useRef, useState } from "react";
import { AddProduct } from "./AddProduct";
import { getCategories, listProducts, PAGE_SIZE, type Kind, type Product, type ProductSummary } from "./api";
import { ProductCard } from "./ProductCard";
import { uploadAll, type Upload } from "./upload";

const POLL_MS = 2000;
const STALLED_MS = 60_000;

export function ProductsPage() {
  const [categories, setCategories] = useState<string[]>([]);
  const [products, setProducts] = useState<ProductSummary[] | null>(null);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [open, setOpen] = useState<Set<string>>(new Set());
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [stalled, setStalled] = useState(false);
  const nextId = useRef(0);

  const load = useCallback(async () => {
    try {
      const page = await listProducts(offset);
      setProducts(page.items);
      setTotal(page.total);
      setError(null);
    } catch (failure) {
      setError((failure as Error).message);
    }
  }, [offset]);

  useEffect(() => void load(), [load]);
  useEffect(() => {
    getCategories().then(setCategories, (failure: Error) => setError(failure.message));
  }, []);

  // Watch the worker while it has something to do.
  const waiting = products?.reduce((sum, product) => sum + product.waiting, 0) ?? 0;
  useEffect(() => {
    if (!waiting) return;
    const timer = setInterval(load, POLL_MS);
    const warning = setTimeout(() => setStalled(true), STALLED_MS); // restarts with each change
    return () => {
      clearInterval(timer);
      clearTimeout(warning);
      setStalled(false);
    };
  }, [waiting, load]);

  const uploading = uploads.some((upload) => upload.state === "waiting" || upload.state === "uploading");
  useEffect(() => {
    if (!uploading) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault(); // unsent files would be lost
    addEventListener("beforeunload", warn);
    return () => removeEventListener("beforeunload", warn);
  }, [uploading]);

  const start = async (batch: Upload[]) => {
    await uploadAll(batch, (id, change) => {
      // A finished upload becomes a photo from the server.
      setUploads((all) =>
        change.state === "done"
          ? all.filter((upload) => upload.id !== id)
          : all.map((upload) => (upload.id === id ? { ...upload, ...change } : upload)),
      );
      if (change.state === "done") void load();
    });
  };

  const addPhotos = (productId: string, files: [Kind, File][]) => {
    const batch = files.map(([kind, file]): Upload => ({
      id: nextId.current++, productId, kind, file, state: "waiting", progress: 0, error: null,
    }));
    setUploads((all) => [...all, ...batch]);
    void start(batch);
  };

  const onAdded = async (product: Product, files: Record<Kind, File[]>) => {
    setOpen((ids) => new Set(ids).add(product.id));
    addPhotos(product.id, [
      ...files.positives.map((file): [Kind, File] => ["positives", file]),
      ...files.anchors.map((file): [Kind, File] => ["anchors", file]),
    ]);
    if (offset) setOffset(0); // new products are on the first page
    else await load();
  };

  const toggle = (id: string) =>
    setOpen((ids) => {
      const next = new Set(ids);
      if (!next.delete(id)) next.add(id);
      return next;
    });

  return (
    <main>
      <h1>Products</h1>
      <p className="status">Add a product once per colour. Its positive and anchor images are paired automatically.</p>
      {error && <p className="error" role="alert">{error}</p>}
      <AddProduct categories={categories} onAdded={onAdded} />

      {stalled && (
        <p className="error" role="alert">No photo has been processed for a minute. Is the worker running?</p>
      )}
      {products?.length === 0 && <p className="note">No products yet. Add the first one above.</p>}
      <ul className="product-list">
        {products?.map((product) => (
          <ProductCard
            key={product.id}
            product={product}
            categories={categories}
            uploads={uploads.filter((upload) => upload.productId === product.id)}
            open={open.has(product.id)}
            onToggle={() => toggle(product.id)}
            onChanged={load}
            onAddPhotos={(kind, files) => addPhotos(product.id, files.map((file) => [kind, file]))}
            onRetryUpload={(upload) => void start([upload])}
            onDismissUpload={(upload) => setUploads((all) => all.filter((u) => u.id !== upload.id))}
          />
        ))}
      </ul>
      {total > PAGE_SIZE && (
        <nav className="pages" aria-label="Pages">
          <button className="text" disabled={offset === 0} onClick={() => setOffset(offset - PAGE_SIZE)}>Newer</button>
          <span>{`${offset + 1} to ${Math.min(offset + PAGE_SIZE, total)} of ${total}`}</span>
          <button className="text" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>Older</button>
        </nav>
      )}
    </main>
  );
}
