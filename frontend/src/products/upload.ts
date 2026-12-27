import { completePhoto, createPhoto, sendToStorage, type Kind } from "./api";

export const ACCEPTED = ["image/jpeg", "image/png", "image/webp"];
const MAX_BYTES = 20 * 1024 * 1024; // CATALOG_MAX_UPLOAD_BYTES on the server, which enforces it
const PARALLEL = 4; // browsers allow about 6 connections per host

export interface Upload {
  id: number;
  productId: number;
  kind: Kind;
  file: File;
  state: "waiting" | "uploading" | "done" | "failed";
  progress: number; // 0 to 1
  error: string | null;
}

export async function sha256(file: Blob): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** Nothing on the server opens an anchor, so a broken file has to be caught here. */
async function checkReadable(file: Blob): Promise<void> {
  const image = await createImageBitmap(file).catch(() => {
    throw new Error("This file can't be opened as an image.");
  });
  image.close();
}

/** What needs a browser or a server, replaceable in tests. */
export const steps = { checkReadable, createPhoto, sendToStorage, completePhoto };

/** Uploads a few files at a time, reporting every change. A failed file doesn't stop the rest. */
export async function uploadAll(
  uploads: Upload[],
  onChange: (id: number, change: Partial<Upload>) => void,
  { checkReadable, createPhoto, sendToStorage, completePhoto } = steps,
): Promise<void> {
  const inBatch = new Set<string>();

  async function uploadOne({ id, productId, kind, file }: Upload) {
    try {
      if (!ACCEPTED.includes(file.type)) throw new Error("Only JPEG, PNG or WebP photos work.");
      if (file.size > MAX_BYTES) throw new Error("This photo is over 20 MB.");
      onChange(id, { state: "uploading", progress: 0, error: null });
      await checkReadable(file);

      const hash = await sha256(file);
      if (inBatch.has(hash)) throw new Error("The positive and the anchor are the same photo.");
      inBatch.add(hash);

      const { upload } = await createPhoto(productId, kind, {
        content_type: file.type,
        size_bytes: file.size,
        sha256: hash,
      });
      await sendToStorage(upload, file, (progress) => onChange(id, { progress }));
      await completePhoto(productId, kind); // only now is there a file to process
      onChange(id, { state: "done", progress: 1 });
    } catch (error) {
      onChange(id, { state: "failed", error: (error as Error).message });
    }
  }

  const queue = [...uploads];
  const next = async () => {
    for (let upload = queue.shift(); upload; upload = queue.shift()) await uploadOne(upload);
  };
  await Promise.all(Array.from({ length: PARALLEL }, next));
}
