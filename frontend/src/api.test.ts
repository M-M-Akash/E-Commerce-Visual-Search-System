import { afterEach, expect, test, vi } from "vitest";
import { streamSearch } from "./api";

const photo = new File(["x"], "a.png", { type: "image/png" });

function respond(chunks: string[], status = 200) {
  const body = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(new TextEncoder().encode(chunk));
      controller.close();
    },
  });
  vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status })));
}

async function collect() {
  const events = [];
  for await (const event of streamSearch(photo, new AbortController().signal)) events.push(event);
  return events;
}

afterEach(() => vi.unstubAllGlobals());

test("yields one event per line, however the network splits them", async () => {
  respond(['{"type":"matches","ind', 'ex":0,"matches":[]}\n{"type":', '"done"}\n']);
  expect(await collect()).toEqual([{ type: "matches", index: 0, matches: [] }, { type: "done" }]);
});

test("shows the API's message when the photo is refused", async () => {
  respond(['{"detail":"The uploaded file could not be decoded as an image"}'], 422);
  await expect(collect()).rejects.toThrow("could not be decoded");
});

test("treats a stream that stops before done as a failure", async () => {
  respond(['{"type":"matches","index":0,"matches":[]}\n']);
  await expect(collect()).rejects.toThrow("stopped before it finished");
});

test("explains an unreachable server", async () => {
  respond([""], 502);
  await expect(collect()).rejects.toThrow("Is it running?");
});
