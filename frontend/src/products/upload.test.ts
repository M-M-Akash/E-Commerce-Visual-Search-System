import { expect, test, vi } from "vitest";
import type { Photo } from "./api";
import { sha256, uploadAll, type Upload } from "./upload";

const photo = (text: string, type = "image/jpeg") => new File([text], "IMG_001.jpg", { type });
const upload = (id: number, file: File): Upload => ({
  id, productId: 1, kind: "positive", file, state: "waiting", progress: 0, error: null,
});

function run(uploads: Upload[], refuse?: string) {
  const calls: string[] = [];
  const result = new Map(uploads.map((u) => [u.id, u]));
  const steps = {
    checkReadable: vi.fn(async (file: Blob) => {
      if ((await file.text()) === "broken") throw new Error("This file can't be opened as an image.");
    }),
    createPhoto: vi.fn(async (_: number, __: string, file: { sha256: string; size_bytes: number }) => {
      if (file.sha256 === refuse) throw new Error("This photo is already in 'Tote'");
      calls.push("create");
      return { photo: {} as Photo, upload: { url: "s3", fields: {} } };
    }),
    sendToStorage: vi.fn(async () => void calls.push("send")),
    completePhoto: vi.fn(async () => (calls.push("complete"), {} as Photo)),
  };
  const done = uploadAll(uploads, (id, change) => result.set(id, { ...result.get(id)!, ...change }), steps);
  return done.then(() => ({ calls, steps, states: [...result.values()].map((u) => u.state), result }));
}

test("hashes the content, not the name", async () => {
  expect(await sha256(photo("abc"))).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
});

test("queues a photo only after its file has arrived", async () => {
  const { calls, states } = await run([upload(1, photo("a"))]);
  expect(calls).toEqual(["create", "send", "complete"]);
  expect(states).toEqual(["done"]);
});

test("one refused photo doesn't stop the others", async () => {
  const uploads = [upload(1, photo("a")), upload(2, photo("b")), upload(3, photo("c"))];
  const { states, result, steps } = await run(uploads, await sha256(photo("b")));
  expect(states).toEqual(["done", "failed", "done"]);
  expect(result.get(2)!.error).toBe("This photo is already in 'Tote'");
  expect(steps.completePhoto).toHaveBeenCalledTimes(2);
});

test("refuses unusable files, and one photo as both positive and anchor, without uploading", async () => {
  const { states, steps } = await run([
    upload(1, photo("a")), { ...upload(2, photo("a")), kind: "anchor" },
    upload(3, photo("x", "image/gif")), upload(4, photo("broken")),
  ]);
  expect(states.slice(0, 2).sort()).toEqual(["done", "failed"]); // either copy may be first
  expect(states.slice(2)).toEqual(["failed", "failed"]);
  expect(steps.sendToStorage).toHaveBeenCalledTimes(1);
});
