import { useCallback, useEffect, useRef, useState } from "react";
import { streamSearch } from "./api";
import type { DetectedBox, Match } from "./types";

const ACCEPTED = ["image/jpeg", "image/png", "image/webp"];
const MAX_BYTES = 10 * 1024 * 1024; // SEARCH_MAX_UPLOAD_BYTES on the server, which enforces it

export interface Item extends DetectedBox {
  matches: Match[] | null; // null while still searching
}

export interface SearchState {
  phase: "idle" | "detecting" | "matching" | "done" | "error";
  photoUrl: string | null;
  size: { width: number; height: number } | null;
  items: Item[];
  error: string | null;
}

const EMPTY: SearchState = { phase: "idle", photoUrl: null, size: null, items: [], error: null };

export function useSearch() {
  const [state, setState] = useState<SearchState>(EMPTY);
  const request = useRef<AbortController | null>(null);

  // Free the previous photo's memory when a new one replaces it.
  useEffect(() => () => void (state.photoUrl && URL.revokeObjectURL(state.photoUrl)), [state.photoUrl]);

  const search = useCallback(async (photo: File) => {
    request.current?.abort(); // a new photo cancels the one in progress
    const controller = new AbortController();
    request.current = controller;

    const problem = !ACCEPTED.includes(photo.type)
      ? "Choose a JPEG, PNG or WebP photo."
      : photo.size > MAX_BYTES
        ? "That photo is over 10 MB. Choose a smaller one."
        : null;
    if (problem) return setState({ ...EMPTY, phase: "error", error: problem });

    setState({ ...EMPTY, phase: "detecting", photoUrl: URL.createObjectURL(photo) });
    try {
      for await (const event of streamSearch(photo, controller.signal)) {
        if (controller.signal.aborted) return;
        setState((previous) => {
          switch (event.type) {
            case "detections":
              return {
                ...previous,
                phase: "matching",
                size: { width: event.image_width, height: event.image_height },
                items: event.items.map((item) => ({ ...item, matches: null })),
              };
            case "matches":
              return {
                ...previous,
                items: previous.items.map((item, i) =>
                  i === event.index ? { ...item, matches: event.matches } : item,
                ),
              };
            case "done":
              return { ...previous, phase: "done" };
          }
        });
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      setState((previous) => ({ ...previous, phase: "error", error: (error as Error).message }));
    }
  }, []);

  return { state, search };
}
