# E-Commerce Visual Search System

This system lets shoppers search a store with a photo instead of words. Clothes are hard to describe:
someone who sees a jacket they like rarely knows the right words for its cut, pattern or style, so a
text search misses products that the store does have. Here they upload a photo, for example of a whole
outfit. The system finds each fashion item in it, compares it with the photos of the store's products,
and shows the most similar ones for every item. Vendors add their own products, and the model can be
fine-tuned on the store's own photos.

**Not only for fashion.** The parts around the two models (uploads, indexing, vector search, measuring,
fine-tuning and switching models without downtime) don't depend on clothes. The same design can search
furniture, spare parts, tiles or artwork. For another field you would replace:

- the **detector**, with one that finds your kind of objects;
- the **encoder**, with one that places similar objects close together. The closer it is to the current
  one (Swin-Base, 128 numbers per photo), the less you have to change in `src/ml/`;
- the **categories** in `src/catalog/constants.py`, plus a migration for their database rule and
  vector indexes. They must match the detector's labels.

Then index the products again.

![Searching with a photo: the items are boxed, then similar products appear row by row](media/demo.gif)

## Architecture

![Shoppers search with a photo, vendors add products, and the encoder is fine-tuned on the stored photo pairs](media/architecture.svg)

- **Indexing.** Vendors log in and add their products. A product has a name, a category and exactly two photos, which go straight to S3.
  The **positive** (a clean product photo) is embedded, its vector stored in Postgres (pgvector), and shown in search. The
  **anchor** (the same item being worn, already cropped to it) is only stored, for training.
- **Prediction.** The query photo is searched item by item: detect, crop, embed, then nearest
  neighbours within the same category. There is no separate re-ranking model; results are only
  filtered (indexed rows, score above `SEARCH_MIN_SCORE`).
- **Training.** The anchor and the positive of a product are a training pair. The pairs
  are stored, the encoder's quality on them can be [measured](#measuring-the-encoder), and its last
  layer [fine-tuned](#fine-tuning-the-encoder). You decide whether the result is [put live](#putting-a-model-live),
  and a [nightly check](#nightly-check-and-alerts) tells you when a new training is worth considering.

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
The author names six categories: top, bottom, outer, shoes, bag and hat. The KREAM data does contain
dresses, but very few (53 of the first 36,470 rows), so matches may be weaker there. Datasets:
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
cp .env.example .env                       # fill in STORAGE_* and AUTH_JWT_SECRET
docker compose --profile app up -d --build
```

Add products at <http://localhost:3001> and search at <http://localhost:3000>. API docs are at
<http://localhost:8000/docs>. The first start downloads the models and converts them to ONNX, which
takes a few minutes and about 1 GB of disk. Later starts reuse them.

| Service | Job |
|---|---|
| `web` | nginx: the public search page (:3000) and the vendors' products page (:3001) |
| `api` | FastAPI: detection, embedding and search |
| `worker` | Arq: embeds positives (needs no detector) |
| `models`, `migrate` | run once and exit: ONNX export, database migrations |
| `postgres`, `redis` | data (vectors are in Postgres, with the pgvector extension) |

The search page limits each visitor to 10 searches a minute (bursts of 6) and 2 at a time, with 8
in progress overall; extra requests get HTTP 429. Change the numbers in
[frontend/nginx.conf](frontend/nginx.conf).

> **Before vendors use this over the internet, put HTTPS in front of port 3001.** Otherwise passwords
> travel in plain text, and browsers refuse to hash the photos (they allow it only on HTTPS and
> localhost). Add the page's real address to the bucket's CORS rule too. Until then every port listens
> on `127.0.0.1` only, and `ssh -L 3001:localhost:3001 your-server` reaches the page. Port 8000 always
> stays private: it bypasses nginx's limits.

<!-- All ports listen on `127.0.0.1` only. Before putting this on a server, add HTTPS in front of `web`
and change the database password. Stop everything with
`docker compose --profile app down` (data is kept; `-v` deletes it). -->

The image runs the models on the CPU. A GPU image is not set up yet.

## Run from source

```shell
uv sync                                        # Python 3.12, all dependency groups
cp .env.example .env                           # then set AUTH_JWT_SECRET and STORAGE_*
docker compose up -d                           # Postgres :5434, Redis :6379
uv run alembic upgrade head                    # create/upgrade the schema
uv run python -m src.ml.export                 # once: ONNX models for CPU serving, into models/
uv run uvicorn src.main:app --reload           # API, http://localhost:8000/docs
uv run arq src.indexing.worker.WorkerSettings  # indexing worker (separate process)
```

<!-- Stop the Docker `api` and `worker` first if they are running (`docker compose --profile app stop`),
since they use the same ports and job queue. -->

S3 needs a bucket, access keys allowed to list it and to get, put and delete its objects, and this
CORS rule (bucket → Permissions → CORS), because the browser uploads straight to S3:

```json
[
  {
    "AllowedOrigins": ["http://localhost:3001", "http://localhost:5173"],
    "AllowedMethods": ["POST"],
    "AllowedHeaders": ["*"]
  }
]
```

**CPU or GPU:** `ML_DEVICE` decides how the models run. `cpu` (default) serves ONNX models, so
run `uv run python -m src.ml.export` once before the first start. `cuda` serves them with PyTorch
and needs GPU builds of `torch` (the project pins CPU builds); that path is not yet tested.

### Vendors

Buyers search without logging in. Everything under `/products` needs a vendor's login, and a vendor
only ever reaches their own products; anyone else's answer 404.

- `POST /vendors {"name", "email", "password"}` signs up. Anyone can.
- `POST /vendors/token` (form fields `username` = the email, and `password`) returns a JWT for the
  `Authorization: Bearer` header. It lasts `AUTH_ACCESS_TOKEN_EXPIRE_MINUTES` (8 hours). In `/docs`, use
  **Authorize**.
- `AUTH_JWT_SECRET` signs the tokens and is required: `openssl rand -hex 32`. Changing it logs
  everyone out.
- To remove a vendor and all their products, vectors and photos (it lists them and asks first):

```shell
docker compose exec api python -m src.vendors.remove shop@example.com
```

There is no email verification and no password reset yet.

### Adding a product

The products page does all of this. `{kind}` is `positive` or `anchor`.

1. `POST /products {"name": "Canvas tote, cream", "category": "bag"}` → the product. Use one product per
   colour. `GET /products` lists them, `GET /products/{id}` returns one. Both include the photos.
2. `POST /products/{id}/{kind} {"content_type", "size_bytes", "sha256"}` → a photo row plus a
   presigned upload (`url`, `fields`). It answers 409 if the product already has that photo, or if
   another of your products uses the same file.
3. The client POSTs a multipart form to `url`: all `fields`, then the file as `file`. S3 enforces the
   key, type and size; the API never touches the bytes. Files are stored as
   `positive/<category>/<vendor id>/<sha256>.jpg` and the same under `anchor/`.
4. `POST /products/{id}/{kind}/complete` → confirms the upload. That finishes an anchor. A positive is
   queued and becomes `indexed`, or `failed` with the reason in `error`; calling it again retries it.

Upload anchors **already cropped to the item**: search embeds the crop of each detected item, so
training should see crops too.

`PATCH /products/{id}` changes the name or category. `DELETE /products/{id}` removes the vector, the
photos, the product and the files; `DELETE /products/{id}/{kind}` removes one photo, to replace it.

```shell
curl -N -F "image=@media/query_image1.png;type=image/png" "localhost:8000/search/stream?top_k=5"
```

Tests need `docker compose up -d`, internet access and the S3 settings in `.env`. They upload to
that bucket and delete what they upload; an interrupted run can leave a few files behind. Other
state is isolated: database `visual_search_test`, Redis DB 1.

```shell
uv run pytest           # main suite (uses your bucket)
uv run pytest -m s3 -v  # opt-in: upload check against the real bucket in .env
```

New migration: change a model, then `uv run alembic revision --autogenerate -m "what changed"`,
read the generated file, and `uv run alembic upgrade head`. `uv run alembic check` shows drift.
Lint: `uv run ruff check --fix src tests && uv run ruff format src tests`.

## Measuring the encoder

```shell
docker compose --profile training up -d mlflow   # charts at http://localhost:5000
uv run python -m src.training.evaluate
```

For every product with both photos, this searches with the anchor and looks at which position the
product itself comes back, among all products of its category. It only reads the store. The score is
nDCG@10: 1.0 if the right product is first, 0.63 if second, 0.5 if third, 0 after the tenth.

- A product alone in its category is left out: it always comes first, whatever the encoder does.
- nDCG falls as a category grows, because there is more to confuse. The `of 100` score imagines at most
  100 products per category, so it falls only if the encoder does worse on the products themselves.
- Below 100 measured pairs the score is mostly chance.
- Detection and `SEARCH_MIN_SCORE` are not part of it: anchors are already cropped to the item.

Each run adds a point to the charts in MLflow: experiment `encoder-quality`, run `store`, tab "Model
metrics" (choose "Model training" at the top left to find it). `ndcg/all` is the main one; `ndcg/<category>` shows a category that gets worse unnoticed in the
average, `ndcg_fixed_catalogue/all` is the `of 100` score, and `pairs/all` says how far to trust them.
`docker compose --profile training stop mlflow` stops it and keeps the history.

## Fine-tuning the encoder

```shell
docker compose --profile app stop api worker     # if running: training needs over 1 GB of memory
docker compose --profile training up -d mlflow
uv run python -m src.training.train
```

Trains the encoder's last layer (1024 → 128) on all products with both photos, always starting from
the published model. The Swin part stays frozen, so it takes seconds once every photo has passed
through it. It changes nothing in search until you [put the result live](#putting-a-model-live).

The new model is compared with the live one, only on pairs the new one was not trained on. A live
model that was fine-tuned before has seen the earlier pairs, so it looks better on those than it is;
the report says how many of the tested pairs that affects.


- **Below 500 pairs** the result is a `trial`: it trains and tests in up to 5 rounds that together test
  every pair, then trains the saved layer on all of them. It says little about
  other products.
- **From 500 pairs** a fixed 20% is never trained on. The result is `better` if the gain is larger than
  chance and no category gets clearly worse, otherwise `not better`.

Each training is a run in MLflow's experiment `encoder-training`, with its scores, settings, label, the
trained layer, the product ids it used, and `learning_curve` (from 100 training pairs): the score after
training on 25, 50, 75 and 100% of the pairs. If it is still rising at 100, more pairs will help.
"System metrics" shows the whole computer; `peak_memory_mb` is the training alone.

Settings and limits are `TRAINING_*` variables, listed in `src/training/config.py`.

## Putting a model live

```shell
uv run python -m src.encoders.deploy approve     # the newest training, or: approve <MLflow run id>
uv run python -m src.encoders.deploy status      # which version is live, how far a new one is
uv run python -m src.encoders.deploy rollback    # back to the previous version; again returns to the newer
uv run python -m src.encoders.deploy cancel      # stop a version that is still being prepared
```

`approve` shows the training's result and asks you to type `yes`. The worker then embeds every product
with the new version in small batches, while search keeps using the live one. When no product is
missing, search switches by itself, without a restart. Expect about 40 minutes per 10,000 products,
plus downloading the photos.

- **Going back is instant:** the previous version's vectors are kept, also for new uploads, until you
  approve the next model.
- **An unreadable photo holds up the switch.** `status` names the product, and it is tried again every
  few minutes. Delete the product or `cancel`.
- **Minimum score:** a version uses `SEARCH_MIN_SCORE` unless you give it its own, for example
  `approve --min-score 0.25`. `approve` warns you if right products would score below it.

## Nightly check and alerts

Every night after 01:00 UTC the worker measures the live encoder and saves the score in Postgres. If
the worker was off, it does so within minutes of starting. It never trains and changes nothing in
search. It alerts when:

- **Quality dropped:** the score is 0.03 or more below the first reliable score of this version.
- **There are enough new pairs:** 20% more than the live version was trained on.

The same alert comes again only after another 0.03 or another 20%. Below 100 pairs there are no
alerts, because chance moves the score too much. The score is the `of 100` one, without the pairs the
version was trained on: it looks better on those than it is.

Alerts appear in the worker's log, and in Slack if you want:

1. In Slack, create an app with an [incoming webhook](https://api.slack.com/messaging/webhooks) and
   put its address in `.env` as `ALERTS_SLACK_WEBHOOK_URL`. Keep it secret.
2. `uv run python -m src.alerts.send_test` sends a test message.
3. Restart the worker (in Docker: `docker compose --profile app up -d --force-recreate worker`).

If Slack doesn't answer, the alert is sent again later. `src.training.evaluate` copies the nightly
scores into the MLflow charts. The other `ALERTS_*` settings are listed in `src/alerts/config.py`.
Nothing can alert you if the worker itself is not running.

## Web pages (React)

The search page shows the detected boxes first, then fills in matches item by item, using
`POST /search/stream` (one JSON object per line: boxes, then matches per item, then `done`).
Only matches scoring above `SEARCH_MIN_SCORE` (default 0.3) are returned.

```shell
cd frontend
npm install            # first time only; needs Node 22 or newer
npm run dev            # http://localhost:5173 (search) and /products.html, with the API on :8000
npm test
npm run build          # static files in frontend/dist, for nginx to serve
```

## Layout

| Path | Responsibility |
|---|---|
| `src/ml/` | Model loading (once, in lifespan) and blocking inference; `InferenceRunner` = bounded thread pool |
| `src/search/` | `POST /search/stream`, upload validation, response shaping |
| `src/storage/` | S3 client: presigned upload/GET, head, download, delete (AWS S3 or any S3-compatible) |
| `src/indexing/` | Arq queue, jobs (`index_positive`, `prepare_version`, `check_quality`), `sweep` cron, worker settings |
| `src/vendors/` | `vendor` table, sign-up, login (JWT), `CurrentVendor` dependency, `remove` command |
| `src/catalog/` | `product`, `positive_image`, `anchor_image` tables (with the vectors), similarity query, `/products` endpoints |
| `src/encoders/` | `encoder_version` table, `deploy` command: put a fine-tuned model live, go back |
| `src/alerts/` | Nightly quality check: `quality_measurement` and `alert` tables, the rules, Slack |
| `src/training/` | `evaluate` command (nDCG on the store's pairs) and `train` command (fine-tunes the last layer); both record in MLflow |
| `frontend/` | Search page (`index.html`), products page (`products.html`), nginx config |
| `src/database.py` | Async engine/session, naming conventions |
| `migrations/` | Alembic (async template), files named `YYYY-MM-DD_slug.py` |

## Design notes

- **Inference concurrency.** Models run on a dedicated pool of `ML_INFERENCE_WORKERS` threads,
  not Starlette's 40-thread default pool. Torch already uses every core for one forward pass,
  so more concurrent passes only add contention. Scale with more processes/replicas.
- **Vectors are columns of `positive_image`**, saved in the same update that marks the row
  `indexed`, and deleted with it. There is no second store to keep in step.
- **There are two vector columns, one per encoder version in use** (live, and the previous or next
  one). One row says which version is live; each search reads it, then uses that version's layer,
  column and minimum score together, so it never compares vectors of two versions.
- **Versions differ only in the last layer.** They share the Swin part, so a second version costs
  almost no memory and one pass of a photo gives the vectors of both.
- **Search is one query**: indexed rows of the category, ordered by cosine distance. Each category
  has its own HNSW index per vector column, so a search never walks other categories' vectors; a new category needs
  its indexes in a migration. The query turns on `hnsw.iterative_scan`, because one scan otherwise
  returns at most 40 rows.
- **A positive is a state machine** (`pending → processing → indexed | failed`). Each transition
  is one conditional `UPDATE`, so the API, workers and sweeper can't race a row into a bad state.
  Bad files fail at once; storage hiccups retry `INDEXING_MAX_TRIES` times with backoff.
  The `sweep` cron (every 5 min) re-queues jobs whose worker died and deletes uploads that were
  never completed. Job outcomes live in Postgres, not Redis.
- **Object storage**: AWS S3. On AWS hosting, leave the keys unset and use an IAM role; set
  `STORAGE_CDN_BASE_URL` to serve images through a CDN instead of presigned URLs. Browser uploads
  need a bucket CORS rule allowing `POST` from your web origin.
- **Duplicates** are found by the SHA-256 of the file, so renaming doesn't hide them. They are
  looked for per vendor: two shops may use the same photo, and neither is told about the other.
- **File names are content hashes**, so the same photo always gets the same name. A file is deleted
  before its row's deletion is committed; a late delete could hit a copy that was just added again.
- **Changing a category** moves both files to the new folder in the database. Nothing
  is embedded again, because the vector doesn't depend on the category.
- **Categories** are a `StrEnum` stored as VARCHAR + CHECK. The app refuses to start if the
  detector's labels and `Category` differ.
- **One transform for everything.** Uploads are embedded by the same encoder and transform as
  query crops. If you change the Swin part or the transform, every positive must be
  re-indexed and fine-tuned versions discarded. Both published models are pinned to exact revisions,
  so an update by their author can't cause that.
