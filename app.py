"""
Deterministic JSONL corpus service.

POST /build-corpus takes a policy + a list of GCS-style objects containing
JSONL training data, validates and canonicalizes everything, deduplicates,
applies a time window and train/validation/test split with a train-
contamination check, and returns the split rows plus full rejection
lineage -- all purely as a function of the request body (no wall clock,
no randomness).
"""

import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timedelta

import crc32c
from flask import Flask, jsonify, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Regexes / constants
# ---------------------------------------------------------------------------

URI_RE = re.compile(r'^gs://[^/\s]+/[\s\S]+$')
DECIMAL_RE = re.compile(r'^[0-9]+$')
CRC_RE = re.compile(r'^[0-9a-f]{8}$')

TS_RE = re.compile(
    r'^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})'
    r'(?:\.(\d{1,3}))?'
    r'(Z|([+-])(\d{2}):(\d{2}))$'
)

REQUIRED_ROW_KEYS = {"id", "entity", "eventTime", "revision", "text"}
MAX_SAFE_INTEGER = 2**53 - 1

OBJECT_CODES_ORDER = None  # codes are just sorted lexicographically; no fixed order needed


# ---------------------------------------------------------------------------
# Timestamp parsing (request-supplied only)
# ---------------------------------------------------------------------------

def parse_timestamp(value):
    """Parse a request timestamp per the grammar in the spec. Returns a
    naive datetime representing the UTC instant, or None if invalid."""
    if not isinstance(value, str):
        return None
    m = TS_RE.match(value)
    if not m:
        return None
    year, month, day, hour, minute, second = (int(x) for x in m.group(1, 2, 3, 4, 5, 6))
    frac = m.group(7)
    offset_token = m.group(8)

    try:
        base = datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None

    ms = int(frac.ljust(3, "0")) if frac else 0

    if offset_token == "Z":
        offset_minutes = 0
    else:
        sign = m.group(9)
        oh = int(m.group(10))
        om = int(m.group(11))
        if oh > 14 or om > 59:
            return None
        if oh == 14 and om != 0:
            return None
        offset_minutes = oh * 60 + om
        if sign == "-":
            offset_minutes = -offset_minutes

    local_dt = base + timedelta(milliseconds=ms)
    utc_dt = local_dt - timedelta(minutes=offset_minutes)
    return utc_dt


def format_utc(dt):
    ms = dt.microsecond // 1000
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{ms:03d}Z"


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+", re.UNICODE)


def canonicalize_text(s):
    s = unicodedata.normalize("NFKC", s)
    s = s.lower()
    s = _WS_RE.sub(" ", s).strip()
    return s


_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def word_set(s):
    return set(_WORD_RE.findall(s))


def jaccard(a, b):
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


# ---------------------------------------------------------------------------
# Compact JSON helper
# ---------------------------------------------------------------------------

def compact_json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def compact_json_bytes(obj):
    return compact_json(obj).encode("utf-8")


# ---------------------------------------------------------------------------
# Row shape validation
# ---------------------------------------------------------------------------

def validate_row_shape(obj):
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) != REQUIRED_ROW_KEYS:
        return False
    for k in ("id", "entity", "eventTime", "text"):
        if not isinstance(obj[k], str):
            return False
    rev = obj["revision"]
    if isinstance(rev, bool) or not isinstance(rev, int):
        return False
    if rev < 0 or rev > MAX_SAFE_INTEGER:
        return False
    if parse_timestamp(obj["eventTime"]) is None:
        return False
    return True


# ---------------------------------------------------------------------------
# Object validation (rule 1)
# ---------------------------------------------------------------------------

def compute_crc32c_hex(text):
    return format(crc32c.crc32c(text.encode("utf-8")), "08x")


def validate_object(obj):
    """Returns (codes: set[str], rows: list[dict] | None).

    rows is the list of parsed (but not yet canonicalized) JSON row dicts,
    only meaningful when codes is empty.
    """
    codes = set()
    is_dict = isinstance(obj, dict)

    uri_raw = obj.get("uri") if is_dict else None
    generation = obj.get("generation") if is_dict else None
    fetched = obj.get("fetchedGeneration") if is_dict else None
    crc = obj.get("crc32c") if is_dict else None
    schema_id = obj.get("schemaId") if is_dict else None
    content = obj.get("content") if is_dict else None

    # --- URI ---
    if not isinstance(uri_raw, str) or not URI_RE.match(uri_raw):
        codes.add("URI_INVALID")

    # --- Generations ---
    gen_valid = isinstance(generation, str) and bool(DECIMAL_RE.match(generation))
    fetched_valid = isinstance(fetched, str) and bool(DECIMAL_RE.match(fetched))
    if not gen_valid or not fetched_valid:
        codes.add("GENERATION_INVALID")
    if generation != fetched:
        codes.add("GENERATION_MISMATCH")

    # --- CRC32C ---
    crc_valid = isinstance(crc, str) and bool(CRC_RE.match(crc))
    if not crc_valid:
        codes.add("CRC32C_INVALID")
    if isinstance(content, str) and crc_valid:
        if compute_crc32c_hex(content) != crc:
            codes.add("CRC32C_MISMATCH")

    # --- schemaId ---
    if not isinstance(schema_id, str) or schema_id != "training-v1":
        codes.add("SCHEMA_INVALID")

    # --- content / JSONL rows ---
    rows = None
    if not isinstance(content, str):
        codes.add("SCHEMA_INVALID")
    else:
        lines = content.split("\n")
        any_row = False
        json_invalid = False
        shape_invalid = False
        parsed_rows = []
        for line in lines:
            if line.strip() == "":
                continue
            any_row = True
            try:
                val = json.loads(line)
            except Exception:
                json_invalid = True
                continue
            if validate_row_shape(val):
                parsed_rows.append(val)
            else:
                shape_invalid = True

        if not any_row:
            codes.add("SCHEMA_INVALID")
        if json_invalid:
            codes.add("JSONL_INVALID")
        if shape_invalid:
            codes.add("SCHEMA_INVALID")

        if any_row and not json_invalid and not shape_invalid:
            rows = parsed_rows

    return codes, rows


# ---------------------------------------------------------------------------
# Policy validation
# ---------------------------------------------------------------------------

def validate_policy(policy):
    min_raw = policy.get("minTime")
    max_raw = policy.get("maxTime")
    thr = policy.get("contaminationThreshold")

    min_dt = parse_timestamp(min_raw)
    max_dt = parse_timestamp(max_raw)

    thr_valid = (
        isinstance(thr, (int, float))
        and not isinstance(thr, bool)
        and math.isfinite(thr)
        and 0 <= thr <= 1
    )

    valid = (min_dt is not None) and (max_dt is not None) and thr_valid
    return valid, min_dt, max_dt, (float(thr) if thr_valid else None)


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def bucket_for_entity(canon_entity):
    digest = hashlib.sha256(canon_entity.encode("utf-8")).digest()
    b = digest[0] % 10
    if b <= 5:
        return "train"
    if b <= 7:
        return "validation"
    return "test"


def build_corpus(body):
    policy = body["policy"]
    objects = body["objects"]

    rejected_objects = []
    lineage = []
    candidate_rows = []  # dicts: id, entity(canon), eventTime(canon str), eventTime_dt, revision, text(canon), orig_id

    for obj in objects:
        codes, rows = validate_object(obj)
        uri_raw = obj.get("uri") if isinstance(obj, dict) else None
        uri_out = uri_raw if isinstance(uri_raw, str) else None

        if codes:
            rejected_objects.append({"uri": uri_out, "reasonCodes": sorted(codes)})
            continue

        lineage.append(
            {
                "uri": obj.get("uri"),
                "generation": obj.get("generation"),
                "crc32c": obj.get("crc32c"),
                "schemaId": obj.get("schemaId"),
            }
        )

        for row in rows:
            canon_entity = canonicalize_text(row["entity"])
            canon_text = canonicalize_text(row["text"])
            event_dt = parse_timestamp(row["eventTime"])  # already validated non-None
            canon_event_str = format_utc(event_dt)
            candidate_rows.append(
                {
                    "id": row["id"],
                    "entity": canon_entity,
                    "eventTime": canon_event_str,
                    "eventTime_dt": event_dt,
                    "revision": row["revision"],
                    "text": canon_text,
                }
            )

    # --- Step 3: dedup by [entity, eventTime, text] ---
    groups = {}
    for r in candidate_rows:
        key = (r["entity"], r["eventTime"], r["text"])
        groups.setdefault(key, []).append(r)

    rejected_rows = []
    post_dedup_rows = []
    for key, group in groups.items():
        if len(group) == 1:
            post_dedup_rows.append(group[0])
            continue
        # winner: highest revision, then UTF-8-byte-smallest id
        winner = _pick_winner(group)
        post_dedup_rows.append(winner)
        for r in group:
            if r is not winner:
                rejected_rows.append({"id": r["id"], "reasonCodes": ["DUPLICATE"]})

    # --- Step 4: policy validity + window ---
    policy_valid, min_dt, max_dt, threshold = validate_policy(policy)

    windowed_rows = []
    if not policy_valid:
        for r in post_dedup_rows:
            rejected_rows.append({"id": r["id"], "reasonCodes": ["POLICY_INVALID"]})
    else:
        for r in post_dedup_rows:
            if min_dt <= r["eventTime_dt"] <= max_dt:
                windowed_rows.append(r)
            else:
                rejected_rows.append({"id": r["id"], "reasonCodes": ["OUT_OF_WINDOW"]})

    # --- Step 5: bucket into splits ---
    train_rows = []
    val_candidates = []
    test_candidates = []
    for r in windowed_rows:
        split = bucket_for_entity(r["entity"])
        if split == "train":
            train_rows.append(r)
        elif split == "validation":
            val_candidates.append(r)
        else:
            test_candidates.append(r)

    # --- Step 6: train contamination check ---
    train_word_sets = [word_set(r["text"]) for r in train_rows]

    def filter_contamination(candidates):
        kept = []
        for r in candidates:
            ws = word_set(r["text"])
            contaminated = False
            if policy_valid:  # threshold only meaningful if policy valid; if invalid, no rows reach here anyway
                for tws in train_word_sets:
                    if jaccard(ws, tws) >= threshold:
                        contaminated = True
                        break
            if contaminated:
                rejected_rows.append({"id": r["id"], "reasonCodes": ["TRAIN_CONTAMINATION"]})
            else:
                kept.append(r)
        return kept

    validation_rows = filter_contamination(val_candidates)
    test_rows = filter_contamination(test_candidates)

    # --- Step 7: sort + serialize + digest ---
    def finalize(rows):
        def sort_key(r):
            row_obj = {
                "id": r["id"],
                "entity": r["entity"],
                "eventTime": r["eventTime"],
                "revision": r["revision"],
                "text": r["text"],
            }
            return (r["id"].encode("utf-8"), compact_json_bytes(row_obj))

        ordered = sorted(rows, key=sort_key)
        out_objs = []
        lines_bytes = []
        for r in ordered:
            row_obj = {
                "id": r["id"],
                "entity": r["entity"],
                "eventTime": r["eventTime"],
                "revision": r["revision"],
                "text": r["text"],
            }
            out_objs.append(row_obj)
            lines_bytes.append(compact_json_bytes(row_obj) + b"\n")
        digest = hashlib.sha256(b"".join(lines_bytes)).hexdigest()
        return out_objs, digest

    train_out, train_digest = finalize(train_rows)
    val_out, val_digest = finalize(validation_rows)
    test_out, test_digest = finalize(test_rows)

    # --- Sort rejectedObjects / rejectedRows / lineage ---
    def obj_sort_key(entry):
        uri = entry["uri"]
        uri_bytes = uri.encode("utf-8") if isinstance(uri, str) else b""
        return (uri_bytes, compact_json_bytes(entry))

    def row_sort_key(entry):
        return (entry["id"].encode("utf-8"), compact_json_bytes(entry))

    def lineage_sort_key(entry):
        uri = entry["uri"]
        uri_bytes = uri.encode("utf-8") if isinstance(uri, str) else b""
        return (uri_bytes, compact_json_bytes(entry))

    # dedup + sort reasonCodes already done at creation (sorted(codes)/single-element lists);
    # ensure sorted+deduped generically:
    for entry in rejected_objects:
        entry["reasonCodes"] = sorted(set(entry["reasonCodes"]))
    for entry in rejected_rows:
        entry["reasonCodes"] = sorted(set(entry["reasonCodes"]))

    rejected_objects.sort(key=obj_sort_key)
    rejected_rows.sort(key=row_sort_key)
    lineage.sort(key=lineage_sort_key)

    return {
        "splits": {"train": train_out, "validation": val_out, "test": test_out},
        "rejectedObjects": rejected_objects,
        "rejectedRows": rejected_rows,
        "digests": {"train": train_digest, "validation": val_digest, "test": test_digest},
        "lineage": lineage,
    }


def _pick_winner(group):
    best = None
    for r in group:
        if best is None:
            best = r
            continue
        if r["revision"] > best["revision"]:
            best = r
        elif r["revision"] == best["revision"]:
            if r["id"].encode("utf-8") < best["id"].encode("utf-8"):
                best = r
    return best


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

@app.route("/build-corpus", methods=["POST"], strict_slashes=False)
def build_corpus_endpoint():
    try:
        body = request.get_json(silent=True, force=True)
    except Exception:
        body = None

    if not isinstance(body, dict) or not isinstance(body.get("policy"), dict) or not isinstance(
        body.get("objects"), list
    ):
        return jsonify({"error": "INVALID_INPUT"}), 400

    try:
        result = build_corpus(body)
    except Exception:
        # Should not happen; last-resort safety net so we never 500.
        return jsonify({"error": "INVALID_INPUT"}), 400

    return jsonify(result), 200


@app.route("/", methods=["GET", "HEAD"], strict_slashes=False)
def health():
    return jsonify({"status": "ok"}), 200


@app.errorhandler(404)
def not_found(_err):
    return jsonify({"error": "INVALID_INPUT"}), 404


@app.errorhandler(405)
def method_not_allowed(_err):
    return jsonify({"error": "INVALID_INPUT"}), 405


@app.errorhandler(500)
def server_error(_err):
    return jsonify({"error": "INVALID_INPUT"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
