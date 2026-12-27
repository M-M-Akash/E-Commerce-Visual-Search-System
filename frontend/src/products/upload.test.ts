import { expect, test, vi } from "vitest";
import type { Photo } from "./api";
import { sha256, uploadAll, type Upload } from "./upload";

const photo = (text: string, type = "image/jpeg") => new File([text], "IMG_001.jpg", { type });
const upload = (id: number, file: File): Upload => ({
  id, productId: "p", kind: "positives", file, state: "waiting", progress: 0, error: null,
});

function run(uploads: Upload[], refuse?: string) {
  const calls: string[] = [];
  const result = new Map(uploads.map((u) => [u.id, u]));
  const server = {
    createPhoto: vi.fn(async (_: string, __: string, file: { sha256: string; size_bytes: number }) => {
      if (file.sha256 === refuse) throw new Error("This photo is already in 'Tote'");
      calls.push("create");
      return { photo: { id: file.sha256 } as Photo, upload: { url: "s3", fields: {} } };
    }),
    sendToStorage: vi.fn(async () => void calls.push("send")),
    completePhoto: vi.fn(async () => (calls.push("complete"), {} as Photo)),
  };
  const done = uploadAll(uploads, (id, change) => result.set(id, { ...result.get(id)!, ...change }), server);
  return done.then(() => ({ calls, server, states: [...result.values()].map((u) => u.state), result }));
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
  const { states, result, server } = await run(uploads, await sha256(photo("b")));
  expect(states).toEqual(["done", "failed", "done"]);
  expect(result.get(2)!.error).toBe("This photo is already in 'Tote'");
  expect(server.completePhoto).toHaveBeenCalledTimes(2);
});

test("refuses wrong types and the same photo chosen twice without uploading them", async () => {
  const { states, server } = await run([
    upload(1, photo("a")), upload(2, photo("a")), upload(3, photo("x", "image/gif")),
  ]);
  expect(states.slice(0, 2).sort()).toEqual(["done", "failed"]); // either copy may be first
  expect(states[2]).toBe("failed");
  expect(server.sendToStorage).toHaveBeenCalledTimes(1);
});
