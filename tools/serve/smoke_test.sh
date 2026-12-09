#!/usr/bin/env bash
# OpenAI /v1/chat/completions compatibility smoke test for zinferlm-serve.
#
#   BASE_URL=http://127.0.0.1:8080 ./tools/serve/smoke_test.sh
#
# Requires: curl, python3.

set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8080}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

pass() { printf '  ok   %s\n' "$*"; }
fail() { printf '  FAIL %s\n' "$*" >&2; exit 1; }

post() { # post <json> <outfile> -> prints status code
  curl -sS -o "$2" -w '%{http_code}' \
    -H 'Content-Type: application/json' \
    --data "$1" \
    "$BASE_URL/v1/chat/completions"
}

echo "== health =="
code="$(curl -sS -o "$WORK/health.json" -w '%{http_code}' "$BASE_URL/health")"
[ "$code" = "200" ] || fail "health returned $code"
pass "GET /health -> 200"

echo "== model listing =="
code="$(curl -sS -o "$WORK/models.json" -w '%{http_code}' "$BASE_URL/v1/models")"
[ "$code" = "200" ] || { cat "$WORK/models.json"; fail "GET /v1/models returned $code"; }
python3 - "$WORK/models.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["object"] == "list", d
assert isinstance(d["data"], list) and d["data"], d
m = d["data"][0]
assert m["id"] == "Qwen/Qwen2.5-3B-Instruct", m
assert m["object"] == "model", m
assert m["owned_by"] == "vllm", m
assert m["root"] == "Qwen/Qwen2.5-3B-Instruct", m
assert m["parent"] is None, m
assert m["max_model_len"] > 0, m
PY
pass "GET /v1/models -> Qwen/Qwen2.5-3B-Instruct"

code="$(curl -sS -o "$WORK/model.json" -w '%{http_code}' "$BASE_URL/v1/models/Qwen/Qwen2.5-3B-Instruct")"
[ "$code" = "200" ] || { cat "$WORK/model.json"; fail "GET /v1/models/Qwen/Qwen2.5-3B-Instruct returned $code"; }
python3 - "$WORK/model.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
assert m["id"] == "Qwen/Qwen2.5-3B-Instruct" and m["object"] == "model", m
PY
pass "GET /v1/models/Qwen/Qwen2.5-3B-Instruct -> model object"

code="$(curl -sS -o "$WORK/model_404.json" -w '%{http_code}' "$BASE_URL/v1/models/does-not-exist")"
[ "$code" = "404" ] || { cat "$WORK/model_404.json"; fail "unknown model returned $code"; }
python3 - "$WORK/model_404.json" <<'PY'
import json, sys
err = json.load(open(sys.argv[1]))["error"]
assert err["type"] == "NotFoundError", err
PY
pass "unknown model -> 404 NotFoundError"

echo "== non-streaming completion =="
code="$(post '{"model":"smoke","messages":[{"role":"user","content":"Reply with the single word: pong"}],"max_tokens":16}' "$WORK/nonstream.json")"
[ "$code" = "200" ] || { cat "$WORK/nonstream.json"; fail "expected 200, got $code"; }
python3 - "$WORK/nonstream.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["object"] == "chat.completion", d
assert d["id"].startswith("chatcmpl-"), d["id"]
assert d["system_fingerprint"] == "fp_zinferlm"
assert d["model"] == "Qwen/Qwen2.5-3B-Instruct", d["model"]
choice = d["choices"][0]
assert choice["index"] == 0
assert choice["message"]["role"] == "assistant"
assert isinstance(choice["message"]["content"], str)
assert choice["finish_reason"] in ("stop", "length"), choice
usage = d["usage"]
assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] > 0, usage
PY
pass "schema, usage and finish_reason are valid"

echo "== streaming completion =="
curl -sS -N -D "$WORK/stream.headers" \
  -H 'Content-Type: application/json' \
  --data '{"model":"smoke","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"Reply with the single word: pong"}]}' \
  "$BASE_URL/v1/chat/completions" > "$WORK/stream.txt"
grep -qi '^content-type: text/event-stream' "$WORK/stream.headers" \
  || fail "streaming response is not text/event-stream"
python3 - "$WORK/stream.txt" <<'PY'
import json, sys
lines = open(sys.argv[1]).read().splitlines()
frames = [l[len("data: "):] for l in lines if l.startswith("data: ")]
assert frames, "no SSE data frames received"
assert frames[-1] == "[DONE]", frames[-1]
chunks = [json.loads(f) for f in frames[:-1]]
assert chunks[0]["object"] == "chat.completion.chunk"
assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"

content = "".join(
    c["choices"][0]["delta"].get("content") or ""
    for c in chunks if c["choices"]
)
assert content.strip(), "stream produced no content deltas"

finish = [c["choices"][0]["finish_reason"] for c in chunks
          if c["choices"] and c["choices"][0]["finish_reason"]]
assert finish and finish[-1] in ("stop", "length"), finish
PY
pass "role chunk, deltas, finish chunk and [DONE] are present"

echo "== streaming with include_usage =="
curl -sS -N \
  -H 'Content-Type: application/json' \
  --data '{"model":"smoke","stream":true,"max_tokens":8,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Say hi"}]}' \
  "$BASE_URL/v1/chat/completions" > "$WORK/stream_usage.txt"
python3 - "$WORK/stream_usage.txt" <<'PY'
import json, sys
frames = [l[len("data: "):] for l in open(sys.argv[1]).read().splitlines()
          if l.startswith("data: ")]
chunks = [json.loads(f) for f in frames if f != "[DONE]"]
usage = [c for c in chunks if "usage" in c]
assert usage, "no usage frame"
assert usage[-1]["choices"] == []
u = usage[-1]["usage"]
assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] > 0
PY
pass "usage frame present with empty choices"

echo "== error shapes =="
expect_error() { # expect_error <json> <status> <type> <param>
  local code
  code="$(post "$1" "$WORK/err.json")"
  [ "$code" = "$2" ] || { cat "$WORK/err.json"; fail "expected $2, got $code"; }
  python3 - "$WORK/err.json" "$3" "$4" <<'PY'
import json, sys
body = json.load(open(sys.argv[1]))
err = body["error"]
assert err["type"] == sys.argv[2], err
if sys.argv[3] != "-":
    assert err["param"] == sys.argv[3], err
PY
}

expect_error '{"model":"smoke"}' 400 invalid_request_error messages
pass "missing messages -> 400 invalid_request_error / messages"

expect_error '{"model":"smoke","messages":[{"role":"user","content":"hi"}],"tools":[]}' 400 invalid_request_error tools
pass "tools -> 400 invalid_request_error / tools"

expect_error '{"model":"smoke","messages":[{"role":"user","content":"hi"}],"n":2}' 400 invalid_request_error n
pass "n>1 -> 400 invalid_request_error / n"

expect_error '{"model":"smoke","messages":[{"role":"user","content":"hi"}],"temperature":9}' 400 invalid_request_error temperature
pass "temperature out of range -> 400"

code="$(curl -sS -o "$WORK/404.json" -w '%{http_code}' "$BASE_URL/v1/does-not-exist")"
[ "$code" = "404" ] || fail "unknown route returned $code"
pass "unknown route -> 404"

echo
echo "All compatibility checks passed."
