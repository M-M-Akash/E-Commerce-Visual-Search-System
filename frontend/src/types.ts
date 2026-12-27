// Mirrors src/search/schemas.py. Keep the two in step.

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface DetectedBox {
  category: string;
  score: number;
  box: Box; // pixels of the uploaded photo
}

export interface Match {
  product_id: number;
  image_id: number; // the product's positive image
  score: number; // cosine similarity, higher is closer
  category: string;
  image_url: string;
  width: number | null;
  height: number | null;
}

export type SearchEvent =
  | { type: "detections"; image_width: number; image_height: number; items: DetectedBox[] }
  | { type: "matches"; index: number; matches: Match[] }
  | { type: "done" };
