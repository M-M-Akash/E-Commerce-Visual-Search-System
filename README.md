# E-Commerce Visual Search System

Photo in → detect fashion items → embed each crop → nearest gallery images per category.

![Searching with a photo: the items are boxed, then similar products appear row by row](media/demo.gif)

## Architecture

![Indexing pipeline, prediction pipeline and the planned training pipeline](media/architecture.svg)

- **Indexing.** A new image goes straight to S3. A worker embeds it, writes the vector to Qdrant and
  marks the row in PostgreSQL `indexed`.
- **Prediction.** The query photo is searched item by item: detect, crop, embed, then nearest
  neighbours within the same category. There is no separate re-ranking model; results are only
  filtered (indexed rows, score above `SEARCH_MIN_SCORE`).
- **Training (planned).** Keep newly added images as training data, fine-tune the encoder, and
  re-index the gallery with the new model. None of this is implemented yet.

## The models

Both are pretrained models by [yainage90](https://huggingface.co/yainage90). This project uses them
as published; it did not train them. The details and figures below come from the author's model
description.

A general image-similarity model does reasonably well in many domains, but fashion needs
fine-tuning, and the hard part is the data: collecting, cleaning and labelling it was over 90% of
the author's work.

### Object detection

[fashion-object-detection](https://huggingface.co/yainage90/fashion-object-detection) is
[Conditional DETR (ResNet-50)](https://huggingface.co/microsoft/conditional-detr-resnet-50)
fine-tuned on [ModaNet](https://github.com/eBay/modanet) and
[Fashionpedia](https://fashionpedia.github.io/home/), with their labels merged into seven classes:
bag, bottom, dress, hat, outer, shoes and top.

### Image encoder

[fashion-image-feature-extractor](https://huggingface.co/yainage90/fashion-image-feature-extractor)
is [Swin-Base](https://huggingface.co/microsoft/swin-base-patch4-window7-224) with one extra fully
connected layer that shrinks its 1024 features to a 128-number embedding.

![A cropped item passes through Swin-Base to a 1024-value output, then to a 128-value embedding](media/image_encoder.png)

<img src="media/swin_transformer.png" alt="Swin Transformer: shifted-window attention and its four stages" width="800">

*Swin Transformer architecture, from Liu et al., 2021.*

**Training data.** About 290,000 pairs of the same item: a crop detected in a user's post
([onthelook](https://onthelook.co.kr/), [KREAM](https://kream.co.kr)) and the product's thumbnail.
They cover six categories: top, bottom, outer, shoes, bag and hat. Dresses are not among them, so
expect weaker matches there. Datasets:
[onthelook](https://huggingface.co/datasets/yainage90/onthelook-fashion-anchor-positive-images),
[KREAM](https://huggingface.co/datasets/yainage90/kream-fashion-anchor-positive-images).

**Contrastive learning.** Within a batch, each crop is pulled towards its own product and pushed
away from every other product in the batch, the method CLIP uses. The author first tried triplet
loss, and this worked much better because each crop learns from many more negatives.

<img src="media/contrastive_learning.png" alt="Similarity matrix: each crop matches only its own product" width="600">

**Gallery advice.** Use clean product images in the gallery. If your thumbnails show models or busy
backgrounds, keep a separate clean image of each product for embedding.

## Run with Docker

Needs Docker with Compose, and an S3 bucket.

```shell
cp .env.example .env                       # fill in the STORAGE_* values
docker compose --profile app up -d --build
```

Open the search page at <http://localhost:3000> (change the port with `WEB_PORT`). API docs are at
<http://localhost:8000/docs>. The first start downloads the models and converts them to ONNX, which
takes a few minutes and about 1 GB of disk. Later starts reuse them.

| Service | Job |
|---|---|
| `web` | nginx: the React page, forwarding only `/search` to the API |
| `api` | FastAPI: detection, embedding and search |
| `worker` | Arq: indexes new gallery images |
| `models`, `migrate` | run once and exit: ONNX export, database migrations |
| `qdrant`, `postgres`, `redis` | data |

The search page limits each visitor to 10 searches a minute (bursts of 6) and 2 at a time, with 8
in progress overall; extra requests get HTTP 429. Change the numbers in
[frontend/nginx.conf](frontend/nginx.conf). 

<!-- All ports listen on `127.0.0.1` only. Before putting this on a server, add HTTPS in front of `web`
and change the database password. To add images, set `GALLERY_API_ENABLED=true` in `.env`, run
`docker compose --profile app up -d` and open <http://localhost:8000/ui/>. Stop everything with
`docker compose --profile app down` (data is kept; `-v` deletes it). -->

The image runs the models on the CPU. A GPU image is not set up yet.

## Run from source

```shell
uv sync                                        # Python 3.12, API + dev + notebook deps
cp .env.example .env
docker compose up -d                           # Qdrant :6333, Postgres :5434, Redis :6379
uv run alembic upgrade head                    # create/upgrade the schema
uv run python -m src.ml.export                 # once: ONNX models for CPU serving, into models/
uv run uvicorn src.main:app --reload           # API, http://localhost:8000/docs
uv run arq src.indexing.worker.WorkerSettings  # indexing worker (separate process)
```

<!-- Stop the Docker `api` and `worker` first if they are running (`docker compose --profile app stop`),
since they use the same ports and job queue. -->

<!-- The gallery starts empty. S3 needs a bucket, access keys allowed to get, put and delete its
objects, and, for uploads from the browser, a CORS rule allowing `POST` from your page's origin.

Only search is exposed by default. `GALLERY_API_ENABLED=true` in `.env` turns on `/gallery` and the
`/ui` test page; they have no login yet, so use it only on your own machine. -->

**CPU or GPU:** `ML_DEVICE` decides how the models run. `cpu` (default) serves ONNX models, so
run `uv run python -m src.ml.export` once before the first start. `cuda` serves them with PyTorch
and needs GPU builds of `torch` (the project pins CPU builds); that path is not yet tested.

### Adding a gallery image

1. `POST /gallery/images {"category": "bag", "content_type": "image/jpeg", "size_bytes": 58231}` → a `pending` row plus
   a presigned upload (`url`, `fields`).
2. The client POSTs a multipart form to `url`: all `fields`, then the file as `file`. Storage
   enforces the key, content type and size limit; the API never touches the bytes.
3. `POST /gallery/images/{id}/complete` → checks the object exists and queues an indexing job.
4. The worker downloads, embeds (encoder only), upserts the Qdrant point, marks the row `indexed`.
   Poll `GET /gallery/images/{id}`. A `failed` image can be re-queued by calling `complete` again.

`DELETE /gallery/images/{id}` removes the point, the row, then the file.

```shell
curl -N -F "image=@media/query_image1.png;type=image/png" "localhost:8000/search/stream?top_k=5"
```

Tests need `docker compose up -d`, internet access and the S3 settings in `.env`. They upload to
that bucket and delete what they upload; an interrupted run can leave a few files behind. Other
state is isolated: database `visual_search_test`, Qdrant collection `products_test`, Redis DB 1.

```shell
uv run pytest           # main suite (uses your bucket)
uv run pytest -m s3 -v  # opt-in: upload check against the real bucket in .env
```

New migration: change a model, then `uv run alembic revision --autogenerate -m "what changed"`,
read the generated file, and `uv run alembic upgrade head`. `uv run alembic check` shows drift.
Lint: `uv run ruff check --fix src tests && uv run ruff format src tests`.

## Search page (React)

The page shows the detected boxes first, then fills in matches item by item, using
`POST /search/stream` (one JSON object per line: boxes, then matches per item, then `done`).
Only matches scoring above `SEARCH_MIN_SCORE` (default 0.3) are returned.

```shell
cd frontend
npm install            # first time only; needs Node 22 or newer
npm run dev            # http://localhost:5173, with the API running on :8000
npm test
npm run build          # static files in frontend/dist, for nginx to serve
```

## Layout

| Path | Responsibility |
|---|---|
| `src/ml/` | Model loading (once, in lifespan) and blocking inference; `InferenceRunner` = bounded thread pool |
| `src/vector_store/` | Async Qdrant client, collection + payload index setup, batched filtered search |
| `src/search/` | `POST /search/stream`, upload validation, response shaping |
| `src/storage/` | S3 client: presigned upload/GET, head, download, delete (AWS S3 or any S3-compatible) |
| `src/indexing/` | Arq queue, `index_image` job, `sweep` cron, worker settings |
| `src/gallery/` | `gallery_image` table (source of truth), `GET /gallery/images`, `/gallery/stats` |
| `src/database.py` | Async engine/session, naming conventions |
| `migrations/` | Alembic (async template), files named `YYYY-MM-DD_slug.py` |

## Design notes

- **Inference concurrency.** Models run on a dedicated pool of `ML_INFERENCE_WORKERS` threads,
  not Starlette's 40-thread default pool. Torch already uses every core for one forward pass,
  so more concurrent passes only add contention. Scale with more processes/replicas.
- **Qdrant point = gallery image.** Point id is the gallery image UUID; payload holds only
  filter/display fields (`category`, `storage_key`). Never image bytes or full URLs.
- **Postgres is the source of truth, Qdrant is a derived index.** Search asks Qdrant for
  `top_k + 5` neighbours, then keeps only ids whose row is `indexed`, in one query. Hiding an
  image is a status change; Qdrant can be rebuilt from the table.
- **Indexing is a state machine** (`pending → processing → indexed | failed`). Each transition
  is one conditional `UPDATE`, so the API, workers and sweeper can't race a row into a bad state.
  Bad files fail at once; storage/Qdrant hiccups retry `INDEXING_MAX_TRIES` times with backoff.
  The `sweep` cron (every 5 min) re-queues jobs whose worker died and deletes uploads that were
  never completed. Job outcomes live in Postgres, not Redis.
- **Object storage**: AWS S3. On AWS hosting, leave the keys unset and use an IAM role; set
  `STORAGE_CDN_BASE_URL` to serve images through a CDN instead of presigned URLs. Browser uploads
  need a bucket CORS rule allowing `POST` from your web origin.
- **Categories** are a `StrEnum` stored as VARCHAR + CHECK. The app refuses to start if the
  detector's labels and `Category` differ.
- **One transform for the gallery.** Uploads are embedded by the same encoder and transform as
  query crops. If you change the model or transform, every gallery image must be re-indexed.
