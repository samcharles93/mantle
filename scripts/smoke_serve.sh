#!/usr/bin/env bash
set -euo pipefail

# End-to-end smoke test for `mantle serve` against a real built binary and
# a directory of .mcf model containers.
#
# Usage:
#   scripts/smoke_serve.sh [MODELS_DIR]
#   MANTLE_MODELS_DIR=/path/to/mcf scripts/smoke_serve.sh
#
# Optional overrides:
#   MANTLE_BIN           Path to mantle binary (default: ./target/release/mantle)
#   SMOKE_MODEL_A        Initial main-slot model stem
#   SMOKE_MODEL_B        Second model stem for dynamic switch check
#   SMOKE_DECIDE_MODEL   Pinned decide-slot model stem
#   SMOKE_MAX_CONTEXT    Main-slot context limit (default: 2048)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${MANTLE_BIN:-$ROOT/target/release/mantle}"
MODELS_DIR="${1:-${MANTLE_MODELS_DIR:-}}"

if [[ -z "$MODELS_DIR" || ! -d "$MODELS_DIR" ]]; then
  echo "usage: $0 <models-dir>  (or set MANTLE_MODELS_DIR)" >&2
  exit 2
fi
if [[ ! -x "$BIN" ]]; then
  echo "error: mantle binary not found or not executable: $BIN" >&2
  exit 2
fi

WORK="$(mktemp -d)"
LOG="$WORK/server.log"
SRV=""
PASS=0
FAIL=0

cleanup() {
  if [[ -n "${SRV:-}" ]]; then
    kill "$SRV" 2>/dev/null || true
    wait "$SRV" 2>/dev/null || true
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT

pass() {
  echo "✓ $1"
  PASS=$((PASS + 1))
}

fail() {
  echo "✗ $1" >&2
  FAIL=$((FAIL + 1))
}

PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
BASE="http://127.0.0.1:$PORT"

# Select models deterministically from MODELS_DIR without hardcoding host paths.
readarray -t PICKED < <(python3 - "$MODELS_DIR" "${SMOKE_MODEL_A:-}" "${SMOKE_MODEL_B:-}" "${SMOKE_DECIDE_MODEL:-}" <<'PY'
import os, sys

models_dir, want_a, want_b, want_d = sys.argv[1:5]
files = []
for entry in os.scandir(models_dir):
    if entry.is_file() and entry.name.endswith(".mcf"):
        stem = entry.name[:-4]
        files.append((entry.stat().st_size, stem))
files.sort(key=lambda pair: (pair[0], pair[1].lower()))
stems = [s for _, s in files]
by_lower = {s.lower(): s for s in stems}

if not stems:
    sys.exit(1)

def pick(want, preferred, exclude=None):
    if want:
        return want
    for cand in preferred:
        if cand.lower() in by_lower and by_lower[cand.lower()] != exclude:
            return by_lower[cand.lower()]
    for s in stems:
        if s != exclude:
            return s
    return ""

model_a = pick(want_a, ["gemma-3-270m-it.k4", "gemma-3-270m-it"])
decide_m = pick(want_d, [model_a, "gemma-3-270m-it.k4"])
model_b = pick(want_b, ["granite-4.2-3b.k4", "Qwen3-0.6B.k4", "LFM2.5-1.2B-Instruct.k4"], exclude=model_a)

print(model_a)
print(model_b)
print(decide_m)
PY
)

if [[ "${#PICKED[@]}" -lt 3 || -z "${PICKED[0]}" ]]; then
  echo "error: no .mcf models found in $MODELS_DIR" >&2
  exit 2
fi

MODEL_A="${PICKED[0]}"
MODEL_B="${PICKED[1]}"
DECIDE_MODEL="${PICKED[2]}"

echo "smoke_serve: bin=$BIN port=$PORT model_a=$MODEL_A model_b=${MODEL_B:-none} decide=$DECIDE_MODEL"

"$BIN" serve \
  --host 127.0.0.1 \
  --port "$PORT" \
  --models-path "$MODELS_DIR" \
  --model "$MODEL_A" \
  --decide-model "$DECIDE_MODEL" \
  --max-context "${SMOKE_MAX_CONTEXT:-2048}" \
  >"$LOG" 2>&1 &
SRV=$!

# Poll /healthz with bounded timeout; fail fast if the process exits early.
READY=0
for _ in $(seq 1 480); do
  if ! kill -0 "$SRV" 2>/dev/null; then
    echo "server exited during startup; log:" >&2
    sed -n '1,80p' "$LOG" >&2
    exit 1
  fi
  if curl -sf --connect-timeout 1 --max-time 2 -o /dev/null "$BASE/healthz"; then
    READY=1
    break
  fi
  sleep 0.25
done

if [[ "$READY" != 1 ]]; then
  echo "server never became ready on $BASE/healthz; log:" >&2
  sed -n '1,80p' "$LOG" >&2
  exit 1
fi

http_call() {
  local method="$1"
  local path="$2"
  local out_body="$3"
  local data="${4:-}"
  local max_time="${5:-120}"
  if [[ -n "$data" ]]; then
    curl -sS --connect-timeout 2 --max-time "$max_time" \
      -X "$method" \
      -H "Content-Type: application/json" \
      -d "$data" \
      -o "$out_body" \
      -w "%{http_code}" \
      "$BASE$path"
  else
    curl -sS --connect-timeout 2 --max-time "$max_time" \
      -X "$method" \
      -o "$out_body" \
      -w "%{http_code}" \
      "$BASE$path"
  fi
}

# 1. GET /healthz
STATUS="$(http_call GET /healthz "$WORK/healthz.json" "" 10)"
if [[ "$STATUS" == "200" ]] && python3 - "$WORK/healthz.json" "$MODEL_A" "$DECIDE_MODEL" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("status") == "ok", d
assert d["slots"]["main"]["model"] == sys.argv[2], d
assert d["slots"]["decide"]["model"] == sys.argv[3], d
PY
then
  pass "GET /healthz (200, main=$MODEL_A, decide=$DECIDE_MODEL)"
else
  fail "GET /healthz (status=$STATUS, body=$(cat "$WORK/healthz.json"))"
fi

# 2. GET /v1/models
STATUS="$(http_call GET /v1/models "$WORK/models.json" "" 10)"
if [[ "$STATUS" == "200" ]] && MODELS_SUMMARY="$(python3 - "$WORK/models.json" "$MODEL_A" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("object") == "list", d
data = d.get("data", [])
assert len(data) >= 1, "empty model list"
ids = [m["id"] for m in data]
assert sys.argv[2] in ids, f"{sys.argv[2]} not in {ids}"
for m in data:
    mods = m.get("architecture", {}).get("output_modalities", [])
    assert "decisions" in mods, f"missing decisions modality in {m}"
print(f"count={len(data)}")
PY
)"; then
  pass "GET /v1/models (200, $MODELS_SUMMARY, output_modalities includes decisions)"
else
  fail "GET /v1/models (status=$STATUS)"
fi

# 3. POST /v1/responses turn 1 + GET + turn 2 (previous_response_id, cached_tokens > 0) + DELETE
RESP1_REQ="$(python3 -c 'import json,sys; print(json.dumps({
  "model": sys.argv[1],
  "instructions": "You are a concise assistant. Answer in one short sentence.",
  "input": "What is the capital of Australia?",
  "max_output_tokens": 24,
  "temperature": 0.0,
  "store": True
}))' "$MODEL_A")"
STATUS="$(http_call POST /v1/responses "$WORK/resp1.json" "$RESP1_REQ" 120)"
RESP1_ID=""
if [[ "$STATUS" == "200" ]] && RESP1_ID="$(python3 - "$WORK/resp1.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("object") == "response", d
assert d.get("status") == "completed", d
rid = d.get("id", "")
assert rid.startswith("resp_"), rid
assert len(d.get("output", [])) >= 1, d
print(rid)
PY
)"; then
  pass "POST /v1/responses turn 1 (200, id=$RESP1_ID)"
else
  fail "POST /v1/responses turn 1 (status=$STATUS, body=$(cat "$WORK/resp1.json"))"
fi

if [[ -n "$RESP1_ID" ]]; then
  STATUS="$(http_call GET "/v1/responses/$RESP1_ID" "$WORK/resp1_get.json" "" 10)"
  if [[ "$STATUS" == "200" ]] && python3 - "$WORK/resp1_get.json" "$RESP1_ID" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("id") == sys.argv[2], d
PY
  then
    pass "GET /v1/responses/$RESP1_ID (200)"
  else
    fail "GET /v1/responses/$RESP1_ID (status=$STATUS)"
  fi

  RESP2_REQ="$(python3 -c 'import json,sys; print(json.dumps({
    "model": sys.argv[1],
    "previous_response_id": sys.argv[2],
    "input": "Which state or territory is it in?",
    "max_output_tokens": 24,
    "temperature": 0.0
  }))' "$MODEL_A" "$RESP1_ID")"
  STATUS="$(http_call POST /v1/responses "$WORK/resp2.json" "$RESP2_REQ" 120)"
  if [[ "$STATUS" == "200" ]] && CACHED_INFO="$(python3 - "$WORK/resp2.json" "$RESP1_ID" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("previous_response_id") == sys.argv[2], d
cached = d.get("usage", {}).get("input_tokens_details", {}).get("cached_tokens", 0)
assert cached > 0, f"expected cached_tokens > 0, got {cached} in {d}"
print(f"cached_tokens={cached}")
PY
)"; then
    pass "POST /v1/responses turn 2 chained (200, $CACHED_INFO)"
  else
    fail "POST /v1/responses turn 2 chained (status=$STATUS, body=$(cat "$WORK/resp2.json"))"
  fi

  STATUS="$(http_call DELETE "/v1/responses/$RESP1_ID" "$WORK/resp1_del.json" "" 10)"
  STATUS_AFTER="$(http_call GET "/v1/responses/$RESP1_ID" "$WORK/resp1_after.json" "" 10)"
  if [[ "$STATUS" == "200" && "$STATUS_AFTER" == "404" ]] && python3 - "$WORK/resp1_del.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("deleted") is True, d
PY
  then
    pass "DELETE /v1/responses/$RESP1_ID (200 deleted=true, follow-up GET 404)"
  else
    fail "DELETE /v1/responses/$RESP1_ID (delete=$STATUS, follow_up_get=$STATUS_AFTER)"
  fi
fi

# 4. POST /v1/responses streaming
RESP_SSE_REQ="$(python3 -c 'import json,sys; print(json.dumps({
  "model": sys.argv[1],
  "input": "Count from 1 to 5.",
  "max_output_tokens": 24,
  "temperature": 0.0,
  "reasoning": {"effort": "none"},
  "stream": True,
  "store": False
}))' "$MODEL_A")"
STATUS="$(http_call POST /v1/responses "$WORK/resp_stream.sse" "$RESP_SSE_REQ" 120)"
if [[ "$STATUS" == "200" ]] && SSE_INFO="$(python3 - "$WORK/resp_stream.sse" <<'PY'
import json, sys
raw = open(sys.argv[1]).read()
events = []
for block in raw.split("\n\n"):
    ev = None
    data_lines = []
    for line in block.splitlines():
        if line.startswith("event:"):
            ev = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].strip())
    if data_lines:
        events.append((ev, "\n".join(data_lines)))
names = [e for e, _ in events]
deltas = [json.loads(d).get("delta", "") for e, d in events if e == "response.output_text.delta"]
assert "response.output_text.delta" in names, f"missing delta event in {names}"
assert "response.completed" in names, f"missing completed event in {names}"
assert any(deltas), "empty output_text deltas"
print(f"deltas={len(deltas)} chars={len(''.join(deltas))}")
PY
)"; then
  pass "POST /v1/responses stream=true (200, $SSE_INFO, response.completed)"
else
  fail "POST /v1/responses stream=true (status=$STATUS)"
fi

# 5. POST /v1/chat/completions non-streaming
CHAT_REQ="$(python3 -c 'import json,sys; print(json.dumps({
  "model": sys.argv[1],
  "messages": [{"role": "user", "content": "Say hello in three words."}],
  "max_tokens": 24,
  "temperature": 0.0
}))' "$MODEL_A")"
STATUS="$(http_call POST /v1/chat/completions "$WORK/chat.json" "$CHAT_REQ" 120)"
if [[ "$STATUS" == "200" ]] && CHAT_INFO="$(python3 - "$WORK/chat.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("object") == "chat.completion", d
content = d["choices"][0]["message"]["content"]
assert isinstance(content, str) and len(content.strip()) > 0, d
total = d["usage"]["total_tokens"]
assert total > 0, d
print(f"total_tokens={total}")
PY
)"; then
  pass "POST /v1/chat/completions non-streaming (200, $CHAT_INFO)"
else
  fail "POST /v1/chat/completions non-streaming (status=$STATUS, body=$(cat "$WORK/chat.json"))"
fi

# 6. POST /v1/chat/completions streaming with stream_options.include_usage=true
CHAT_SSE_REQ="$(python3 -c 'import json,sys; print(json.dumps({
  "model": sys.argv[1],
  "messages": [{"role": "user", "content": "Say hello in three words."}],
  "max_tokens": 24,
  "temperature": 0.0,
  "stream": True,
  "stream_options": {"include_usage": True}
}))' "$MODEL_A")"
STATUS="$(http_call POST /v1/chat/completions "$WORK/chat_stream.sse" "$CHAT_SSE_REQ" 120)"
if [[ "$STATUS" == "200" ]] && CHAT_SSE_INFO="$(python3 - "$WORK/chat_stream.sse" <<'PY'
import json, sys
raw = open(sys.argv[1]).read()
data_frames = []
for line in raw.splitlines():
    if line.startswith("data:"):
        data_frames.append(line[len("data:"):].strip())
assert "[DONE]" in data_frames, f"missing [DONE] in {data_frames[-3:]}"
chunks = [json.loads(f) for f in data_frames if f and f != "[DONE]"]
assert chunks and all(c.get("object") == "chat.completion.chunk" for c in chunks), chunks[:2]
usage_chunks = [c for c in chunks if c.get("usage") is not None]
assert len(usage_chunks) >= 1, "missing usage chunk"
total = usage_chunks[-1]["usage"]["total_tokens"]
assert total > 0, usage_chunks[-1]
print(f"chunks={len(chunks)} total_tokens={total}")
PY
)"; then
  pass "POST /v1/chat/completions stream=true + include_usage (200, $CHAT_SSE_INFO, [DONE])"
else
  fail "POST /v1/chat/completions stream=true + include_usage (status=$STATUS)"
fi

# 7. POST /v1/decisions (predicate, choice, score)
DECIDE_REQ="$(python3 -c 'import json,sys; print(json.dumps({
  "model": sys.argv[1],
  "input": "Order #4812 arrived two days early and the packaging was completely intact. Customer wrote: Thank you, works great!",
  "questions": [
    {
      "name": "is_positive",
      "type": "predicate",
      "instructions": "Is the customer satisfied with the delivery?"
    },
    {
      "name": "sentiment",
      "type": "choice",
      "instructions": "Classify the sentiment of the feedback.",
      "choices": [
        {"value": "positive", "description": "Favourable feedback"},
        {"value": "neutral", "description": "Factual or mixed"},
        {"value": "negative", "description": "Complaint or dissatisfaction"}
      ]
    },
    {
      "name": "satisfaction",
      "type": "score",
      "instructions": "Rate overall customer satisfaction from low to high.",
      "levels": [
        {"label": "poor", "description": "Unhappy"},
        {"label": "fair", "description": "Mixed"},
        {"label": "good", "description": "Satisfied"},
        {"label": "excellent", "description": "Delighted"}
      ]
    }
  ]
}))' "$DECIDE_MODEL")"
STATUS="$(http_call POST /v1/decisions "$WORK/decide.json" "$DECIDE_REQ" 120)"
if [[ "$STATUS" == "200" ]] && DECIDE_INFO="$(python3 - "$WORK/decide.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
usage = d["usage"]
assert usage["output_tokens"] == 0, f"expected output_tokens == 0, got {usage}"
cached = usage["input_tokens_details"]["cached_tokens"]
assert cached > 0, f"expected cached_tokens > 0, got {usage}"
answers = {a["name"]: a for a in d["answers"]}
assert set(answers.keys()) == {"is_positive", "sentiment", "satisfaction"}, answers

pred = answers["is_positive"]
assert 0.0 <= pred["probability"] <= 1.0, pred

choice = answers["sentiment"]
choice_sum = sum(p["probability"] for p in choice["probabilities"])
assert abs(choice_sum - 1.0) < 1e-4, f"choice prob sum={choice_sum}"

score = answers["satisfaction"]
score_sum = sum(p["probability"] for p in score["probabilities"])
assert abs(score_sum - 1.0) < 1e-4, f"score prob sum={score_sum}"
assert 0.0 <= score["score"] <= 1.0, score

slot = d.get("mantle", {}).get("slot")
assert slot == "decide", f"expected decide slot, got {d.get('mantle')}"
print(f"slot={slot} cached_tokens={cached} pred={pred['probability']:.3f} choice={choice['choice']} score={score['score']:.3f}")
PY
)"; then
  pass "POST /v1/decisions 3 questions (200, output_tokens=0, probs~1.0, $DECIDE_INFO)"
else
  fail "POST /v1/decisions 3 questions (status=$STATUS, body=$(cat "$WORK/decide.json"))"
fi

# 8. Dynamic model switch (MODEL_A -> MODEL_B) while Decide Slot remains pinned
if [[ -n "$MODEL_B" ]]; then
  SWITCH_REQ="$(python3 -c 'import json,sys; print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": "Reply with one word: ok."}],
    "max_tokens": 16,
    "temperature": 0.0
  }))' "$MODEL_B")"
  STATUS="$(http_call POST /v1/chat/completions "$WORK/switch.json" "$SWITCH_REQ" 180)"
  HEALTH_STATUS="$(http_call GET /healthz "$WORK/healthz_after_switch.json" "" 10)"
  DECIDE2_STATUS="$(http_call POST /v1/decisions "$WORK/decide_after_switch.json" "$DECIDE_REQ" 60)"
  HEALTH_FINAL_STATUS="$(http_call GET /healthz "$WORK/healthz_final.json" "" 10)"
  if [[ "$STATUS" == "200" && "$HEALTH_STATUS" == "200" && "$DECIDE2_STATUS" == "200" && "$HEALTH_FINAL_STATUS" == "200" ]] && \
     python3 - "$WORK/switch.json" "$WORK/healthz_after_switch.json" "$WORK/decide_after_switch.json" "$WORK/healthz_final.json" "$MODEL_B" "$DECIDE_MODEL" <<'PY'
import json, sys
sw = json.load(open(sys.argv[1]))
h1 = json.load(open(sys.argv[2]))
d2 = json.load(open(sys.argv[3]))
h2 = json.load(open(sys.argv[4]))
model_b, decide_m = sys.argv[5], sys.argv[6]
assert sw.get("model") == model_b, sw
assert h1["slots"]["main"]["model"] == model_b, h1
assert h1["slots"]["decide"]["model"] == decide_m, h1
assert d2.get("mantle", {}).get("slot") == "decide", d2
assert h2["slots"]["main"]["model"] == model_b, h2
assert h2["slots"]["decide"]["model"] == decide_m, h2
PY
  then
    pass "dynamic model switch $MODEL_A -> $MODEL_B (200, decide slot stayed pinned on $DECIDE_MODEL)"
  else
    fail "dynamic model switch $MODEL_A -> $MODEL_B (switch=$STATUS health=$HEALTH_STATUS decide=$DECIDE2_STATUS)"
  fi
else
  echo "note: only one .mcf in $MODELS_DIR; skipping dynamic model switch check"
fi

# 9. Server log check for panics
if grep -qiE "panicked at|fatal runtime error" "$LOG"; then
  fail "server log contains panic/fatal error"
  sed -n '1,80p' "$LOG" >&2
else
  pass "server log clean (no panics)"
fi

echo ""
echo "smoke_serve summary: $PASS passed, $FAIL failed"
if [[ "$FAIL" -gt 0 ]]; then
  echo "--- server log ---" >&2
  cat "$LOG" >&2
  exit 1
fi
