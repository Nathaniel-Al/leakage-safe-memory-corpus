# corpus-service

Deterministic JSONL corpus builder: validates a batch of GCS-style objects
containing JSONL training rows, canonicalizes and deduplicates them,
applies a time window, buckets rows into train/validation/test by a
SHA-256-derived hash of the entity, screens validation/test rows for
train-set contamination, and returns the split rows plus full rejection
lineage and content-addressed digests. Pure function of the request body
-- no wall clock, no randomness.

## API

`POST /build-corpus` — see the original spec for the full request/response
shape. `GET /` — health check.

Only two conditions produce an HTTP error, both `400 {"error":"INVALID_INPUT"}`:
a missing/non-object `policy`, or a non-array `objects`. Everything else
(bad URIs, bad CRCs, malformed JSONL, policy field errors, contamination,
etc.) is reported inside a normal `200` response via `rejectedObjects` /
`rejectedRows`.

## Implementation notes

- `crc32c` (PyPI package) provides the actual CRC-32C/Castagnoli checksum,
  verified against the standard `"123456789"` → `e3069283` test vector.
- Timestamps are parsed with a hand-written grammar matching the spec
  exactly (1–3 digit fractional seconds, `Z` or `±HH:mm` offset, `±14:00`
  max magnitude with `14:00` disallowing non-zero minutes), then
  normalized to `YYYY-MM-DDTHH:mm:ss.sssZ`.
- Canonicalization is NFKC → lowercase → Unicode-whitespace collapse →
  trim, applied to `entity` and `text` before dedup, windowing, bucketing,
  and contamination checks.
- Row bucketing: `SHA-256(UTF-8(canonical entity))[0] % 10` → 0–5 train,
  6–7 validation, 8–9 test.
- Contamination: lowercase Unicode letter/number word-sets (`[^\W_]+`
  tokens) compared by Jaccard similarity against every train row's
  word-set; empty vs. empty is defined as similarity 1.
- Every "object accepted?" and "row accepted?" check computes **all**
  independently-applicable reason codes rather than short-circuiting on
  the first failure, per the spec's "emit every independently applicable
  object code."
- Output ordering and content digests both follow the same UTF-8-byte-of-
  id sort (compact JSON as tie-break), so the SHA-256 in `digests` is
  reproducible from `splits` alone.

## Local development

```bash
pip install -r requirements.txt
python app.py            # dev server on :5000
```

Tests (44 cases covering identity/integrity, canonicalization/dedup,
split/contamination, and deterministic artifacts/lineage):
```bash
pip install pytest
python -m pytest tests/ -v
```

## Docker

```bash
docker build -t corpus-service .
docker run -e PORT=10000 -p 10000:10000 corpus-service
```

## Deploying to Render (free tier)

1. Push this repo to GitHub.
2. Render dashboard → **New +** → **Web Service** → connect the repo.
3. **Runtime**: **Docker** (auto-detected from the `Dockerfile`).
4. **Instance type**: Free.
5. **Environment variables**: none required — Render injects `PORT`.
6. **Health Check Path**: `/`.
7. Deploy.

Free-tier notes: spins down after ~15 min idle (cold start on next
request, no config to avoid it on free). Gunicorn runs 2 workers to stay
inside the 512MB free-tier memory budget — drop to `-w 1` if you see OOM
restarts in the logs. No database or persistent disk needed.

## Repo layout

```
app.py              # validation, canonicalization, dedup, split, digest logic + Flask routes
requirements.txt
Dockerfile
.dockerignore
tests/test_app.py   # 44 tests across all four mark-split areas
```
