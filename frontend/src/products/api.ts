import { endSession, getToken, setToken } from "./session";

// Mirrors src/catalog/schemas.py and src/vendors/schemas.py. Keep them in step.

export interface Vendor {
  id: number;
  name: string;
  email: string;
}

export type Kind = "positive" | "anchor";
export const KINDS: Kind[] = ["positive", "anchor"];

export interface Photo {
  id: number;
  product_id: number;
  size_bytes: number | null; // null until its upload has finished
  image_url: string | null;
}

export interface Positive extends Photo {
  status: "pending" | "processing" | "indexed" | "failed";
  error: string | null;
}

export interface Product {
  id: number;
  name: string;
  category: string;
  positive: Positive | null;
  anchor: Photo | null; // finished once uploaded: nothing processes it
}

export interface UploadTarget {
  url: string;
  fields: Record<string, string>;
}

export const PAGE_SIZE = 50;

/** `body` is sent as JSON, or as a form if it is URLSearchParams. */
async function request<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const token = getToken();
  const headers = new Headers();
  if (token) headers.set("authorization", `Bearer ${token}`);
  const isForm = body instanceof URLSearchParams;
  if (body !== undefined && !isForm) headers.set("content-type", "application/json");
  const response = await fetch(path, {
    method,
    headers,
    body: body === undefined || isForm ? body : JSON.stringify(body),
  });
  if (response.status === 401 && token) endSession(token);
  if (response.ok) return (response.status === 204 ? undefined : await response.json()) as T;
  const detail = (await response.json().catch(() => null))?.detail;
  throw new Error(
    typeof detail === "string" ? detail : `The server answered ${response.status}. Is the API running?`,
  );
}

export const signUp = (name: string, email: string, password: string) =>
  request<Vendor>("/vendors", "POST", { name, email, password });

export async function logIn(email: string, password: string): Promise<void> {
  const form = new URLSearchParams({ username: email, password });
  setToken((await request<{ access_token: string }>("/vendors/token", "POST", form)).access_token);
}

export const getMe = () => request<Vendor>("/vendors/me");

export const getCategories = async () =>
  (await request<{ categories: string[] }>("/search/categories")).categories;

export const listProducts = (offset: number) =>
  request<{ items: Product[]; total: number }>(`/products?limit=${PAGE_SIZE}&offset=${offset}`);

export const createProduct = (name: string, category: string) =>
  request<Product>("/products", "POST", { name, category });

export const updateProduct = (id: number, changes: { name?: string; category?: string }) =>
  request<Product>(`/products/${id}`, "PATCH", changes);

export const deleteProduct = (id: number) => request<void>(`/products/${id}`, "DELETE");

export const createPhoto = (
  productId: number,
  kind: Kind,
  file: { content_type: string; size_bytes: number; sha256: string },
) => request<{ photo: Photo; upload: UploadTarget }>(`/products/${productId}/${kind}`, "POST", file);

/** Confirms an upload. For a positive, also queues it, or retries a failed one. */
export const completePhoto = (productId: number, kind: Kind) =>
  request<Photo>(`/products/${productId}/${kind}/complete`, "POST");

export const deletePhoto = (productId: number, kind: Kind) =>
  request<void>(`/products/${productId}/${kind}`, "DELETE");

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
