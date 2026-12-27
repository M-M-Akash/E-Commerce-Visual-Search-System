import type { Box } from "../types";

// Mirrors src/catalog/schemas.py. Keep the two in step.

export type Kind = "positives" | "anchors";

export interface Product {
  id: string;
  name: string;
  category: string;
}

export interface ProductSummary extends Product {
  positives: number;
  anchors: number;
  waiting: number;
  failed: number;
  cover_url: string | null;
}

export interface Photo {
  id: string;
  product_id: string;
  status: "pending" | "processing" | "indexed" | "ready" | "failed";
  size_bytes: number | null; // null until its upload has finished
  width: number | null;
  height: number | null;
  error: string | null;
  box: Box | null; // anchors: the item, in pixels of the photo
  image_url: string | null;
}

export interface ProductDetail extends Product {
  positives: Photo[];
  anchors: Photo[];
}

export interface UploadTarget {
  url: string;
  fields: Record<string, string>;
}

export const PAGE_SIZE = 50;

async function request<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (response.ok) return (response.status === 204 ? undefined : await response.json()) as T;
  const detail = (await response.json().catch(() => null))?.detail;
  throw new Error(
    typeof detail === "string" ? detail : `The server answered ${response.status}. Is the API running?`,
  );
}

export const getCategories = async () =>
  (await request<{ categories: string[] }>("/search/categories")).categories;

export const listProducts = (offset: number) =>
  request<{ items: ProductSummary[]; total: number }>(`/products?limit=${PAGE_SIZE}&offset=${offset}`);

export const getProduct = (id: string) => request<ProductDetail>(`/products/${id}`);

export const createProduct = (name: string, category: string) =>
  request<Product>("/products", "POST", { name, category });

export const updateProduct = (id: string, changes: { name?: string; category?: string }) =>
  request<Product>(`/products/${id}`, "PATCH", changes);

export const deleteProduct = (id: string) => request<void>(`/products/${id}`, "DELETE");

export const createPhoto = (
  productId: string,
  kind: Kind,
  file: { content_type: string; size_bytes: number; sha256: string },
) => request<{ photo: Photo; upload: UploadTarget }>(`/products/${productId}/${kind}`, "POST", file);

/** Queues the photo's job. Also retries a failed photo. */
export const completePhoto = (productId: string, kind: Kind, photoId: string) =>
  request<Photo>(`/products/${productId}/${kind}/${photoId}/complete`, "POST");

export const deletePhoto = (productId: string, kind: Kind, photoId: string) =>
  request<void>(`/products/${productId}/${kind}/${photoId}`, "DELETE");

/** Sends the file straight to S3. XMLHttpRequest, because fetch can't report upload progress. */
export function sendToStorage(upload: UploadTarget, file: File, onProgress: (done: number) => void) {
  const form = new FormData();
  for (const [name, value] of Object.entries(upload.fields)) form.append(name, value);
  form.append("file", file); // must be the last field
  return new Promise<void>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.upload.onprogress = (event) => event.lengthComputable && onProgress(event.loaded / event.total);
    xhr.onload = () =>
      xhr.status < 300 ? resolve() : reject(new Error(`Storage refused the file (${xhr.status}).`));
    xhr.onerror = () =>
      reject(new Error(`Couldn't reach storage. Does the bucket's CORS rule allow ${location.origin}?`));
    xhr.open("POST", upload.url);
    xhr.send(form);
  });
}
