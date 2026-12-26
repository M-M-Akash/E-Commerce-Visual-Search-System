import type { SearchEvent } from "./types";

export const TOP_K = 8;

/** Sends the photo to POST /search/stream and yields each result as soon as it arrives. */
export async function* streamSearch(photo: File, signal: AbortSignal): AsyncGenerator<SearchEvent> {
  const form = new FormData();
  form.append("image", photo);
  const response = await fetch(`/search/stream?top_k=${TOP_K}`, { method: "POST", body: form, signal });
  if (!response.ok || !response.body) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : null;
    throw new Error(detail ?? `The search server answered ${response.status}. Is it running?`);
  }

  // The response is one JSON object per line. A network chunk can end mid-line.
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop()!;
    for (const line of lines) {
      const event = JSON.parse(line) as SearchEvent;
      yield event;
      if (event.type === "done") return;
    }
  }
  throw new Error("The search stopped before it finished. Try the photo again.");
}
