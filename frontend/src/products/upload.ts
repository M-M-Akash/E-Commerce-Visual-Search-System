import { completePhoto, createPhoto, sendToStorage, type Kind } from "./api";

export const ACCEPTED = ["image/jpeg", "image/png", "image/webp"];
const MAX_BYTES = 20 * 1024 * 1024; // CATALOG_MAX_UPLOAD_BYTES on the server, which enforces it
const PARALLEL = 4; // browsers allow about 6 connections per host

export interface Upload {
  id: number;
  productId: string;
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

/** The three server calls, replaceable in tests. */
export const server = { createPhoto, sendToStorage, completePhoto };

/** Uploads a few files at a time, reporting every change. A failed file doesn't stop the rest. */
export async function uploadAll(
  uploads: Upload[],
  onChange: (id: number, change: Partial<Upload>) => void,
  { createPhoto, sendToStorage, completePhoto } = server,
): Promise<void> {
  const inProgress = new Set<string>();

  async function uploadOne({ id, productId, kind, file }: Upload) {
    try {
      if (!ACCEPTED.includes(file.type)) throw new Error("Only JPEG, PNG or WebP photos work.");
      if (file.size > MAX_BYTES) throw new Error("This photo is over 20 MB.");
      onChange(id, { state: "uploading", progress: 0, error: null });

      const hash = await sha256(file);
      // The server only knows a photo is a duplicate once the first copy has arrived.
      if (inProgress.has(`${kind}/${hash}`)) throw new Error("You chose this photo twice.");
      inProgress.add(`${kind}/${hash}`);

      const { photo, upload } = await createPhoto(productId, kind, {
        content_type: file.type,
        size_bytes: file.size,
        sha256: hash,
      });
      await sendToStorage(upload, file, (progress) => onChange(id, { progress }));
      await completePhoto(productId, kind, photo.id); // only now is there a file to process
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
