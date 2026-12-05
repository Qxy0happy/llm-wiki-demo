#!/usr/bin/env bash
# End-to-end acceptance for the WikiMem demo (SPEC §10.5, adapted to uv).
#
# Runs from the repository root against a throwaway workspace.  Every command
# uses --mock; a canary key and a discard base URL prove mock mode never touches
# the network and never leaks credentials.  Failures print the offending
# command and JSON document.
set -euo pipefail
cd "$(dirname "$0")"

export WIKIMEM_NOW=2026-12-04T00:00:00Z
export OPENAI_API_KEY='sk-canary-DO-NOT-LEAK'
export OPENAI_BASE_URL='http://127.0.0.1:9/v1'   # mock mode must not connect

WS=${WS:-$(mktemp -d /tmp/wikimem-demo.XXXXXX)}
OUT=$(mktemp -d /tmp/wikimem-out.XXXXXX)
cleanup() {
  rm -rf "$WS" "$OUT"
}
trap cleanup EXIT

wikimem() { uv run wikimem "$@"; }

step() { printf '\n== %s ==\n' "$*"; }

fail() {
  printf '\nFAIL: %s\n' "$*" >&2
  exit 1
}

assert_jq() {
  local label="$1" file="$2"
  shift 2
  if ! jq -e "$@" "$file" >/dev/null; then
    printf '\nFAIL [%s]: jq -e %s %s\n--- %s ---\n' "$label" "$*" "$file" "$file" >&2
    cat "$file" >&2
    exit 1
  fi
}

run_ok() {
  local label="$1" out="$2"
  shift 2
  if ! "$@" >"$out" 2>"$out.err"; then
    printf '\nFAIL [%s]: command exited non-zero: %s\n--- stdout ---\n' "$label" "$*" >&2
    cat "$out" >&2
    printf '\n--- stderr ---\n' >&2
    cat "$out.err" >&2
    exit 1
  fi
}

run_rc() {
  local label="$1" want="$2" out="$3"
  shift 3
  local got
  set +e
  "$@" >"$out" 2>"$out.err"
  got=$?
  set -e
  if [ "$got" -ne "$want" ]; then
    printf '\nFAIL [%s]: expected exit %s, got %s: %s\n--- stdout ---\n' \
      "$label" "$want" "$got" "$*" >&2
    cat "$out" >&2
    printf '\n--- stderr ---\n' >&2
    cat "$out.err" >&2
    exit 1
  fi
}

step "0. sync"
uv sync --frozen

step "1. seed demo workspace"
run_ok "seed" "$OUT/seed.out" uv run python seed_demo_wiki.py --workspace "$WS"
FIX="$WS/acceptance.json"
[ -f "$FIX" ] || fail "generator did not write $FIX"

step "2. index"
run_ok "index" "$OUT/index.json" wikimem index --workspace "$WS" --mock --json
assert_jq index "$OUT/index.json" '
  .command=="index" and .status=="ok" and .mock==true
  and .graph.nodes==20 and .graph.edges_directed==74
  and .graph.dead_links==1 and .pagerank.alpha==0.15
  and .embeddings.mode=="mock"'

step "3. status"
run_ok "status" "$OUT/status.json" wikimem status --workspace "$WS" --mock --json
assert_jq status "$OUT/status.json" '
  .mock==true and .cache.stale==false and .graph.dead_links==1
  and ((.cache.l1.pages|index("cache")) as $i | $i==1)
  and (.cache.prefix.sha256|test("^[0-9a-f]{64}$"))'

step "4. lint"
run_ok "lint" "$OUT/lint.json" \
  wikimem lint --workspace "$WS" --mock --semantic --json
assert_jq lint "$OUT/lint.json" '
  .command=="lint" and .summary.fatal==0 and .summary.error==0
  and .summary.warning>=1 and .params.semantic=="skipped_mock"
  and ([.findings[].code]|index("dead_link"))!=null'

step "5. query · scenario 3 (L1 zero-hop)"
S3Q=$(jq -r '.scenario3.query' "$FIX")
S3P=$(jq -r '.scenario3.page' "$FIX")
run_ok "query S3" "$OUT/q3.json" \
  wikimem query "$S3Q" --workspace "$WS" --mock --json
assert_jq "query S3" "$OUT/q3.json" --arg p "$S3P" '
  .trace.zero_hop==true and .trace.hop==0
  and .trace.tool_calls=={"total":0,"prefetch_candidates":0,"read_wiki_pages":0,"read_raw_source":0}
  and .trace.listwise==null and .trace.cards==[] and .trace.ppr_ranking==null
  and .trace.citation.unread==[] and .trace.citation.unknown==[]
  and (.answer|contains("[[\($p)]]"))
  and .trace.zero_hop_gate.eligible==true and .trace.zero_hop_gate.page_id==$p
  and (.trace.zero_hop_gate.score>=3)
  and (5*.trace.zero_hop_gate.score >= 3*.trace.zero_hop_gate.n_query_tokens)
  and (.trace.zero_hop_gate.score > .trace.zero_hop_gate.second_score)'
S3SHA=$(jq -r '.trace.cache.prefix_sha256' "$OUT/q3.json")
assert_jq "query S3 prefix" "$OUT/status.json" --arg s "$S3SHA" '
  .cache.prefix.sha256==$s
  and ((.cache.l1.pages|index("cache")) as $i | $i==1)'
run_ok "status after S3" "$OUT/status-after-s3.json" \
  wikimem status --workspace "$WS" --mock --json
assert_jq "status after S3" "$OUT/status-after-s3.json" --arg s "$S3SHA" '
  .cache.prefix.sha256==$s and .cache.stale==false'

step "6. query · scenario 1 (β=0 control, then β=1 default)"
S1Q=$(jq -r '.scenario1.query' "$FIX")
S1H=$(jq -r '.scenario1.hub' "$FIX")
S1B=$(jq -r '.scenario1.bridge' "$FIX")
printf 'ppr:\n  beta: 0\n' > "$WS/wikimem.yaml"
run_ok "query S1 control" "$OUT/q1-control.json" \
  wikimem query "$S1Q" --workspace "$WS" --mock --json
assert_jq "query S1 control" "$OUT/q1-control.json" --arg h "$S1H" --arg b "$S1B" '
  ([.trace.ppr_ranking[]|select(.is_seed|not)|.id]) as $ns
  | (([.trace.ppr_ranking[]|select(.id==$h)|.ppr_score][0])) as $hp
  | (([.trace.ppr_ranking[]|select(.id==$b)|.ppr_score][0])) as $bp
  | (($ns|index($h)) // -1) as $hr
  | (.trace.ppr_ranking|length)==20 and .trace.zero_hop==false
    and $hr>=0 and $hr<3 and $hp>$bp'
rm -f "$WS/wikimem.yaml"
run_ok "query S1" "$OUT/q1.json" \
  wikimem query "$S1Q" --workspace "$WS" --mock --json
assert_jq "query S1" "$OUT/q1.json" --arg h "$S1H" --arg b "$S1B" '
  ([.trace.ppr_ranking[]|select(.is_seed|not)|.id]) as $ns
  | (([.trace.ppr_ranking[]|select(.id==$h)|.ppr_score][0])) as $hp
  | (([.trace.ppr_ranking[]|select(.id==$b)|.ppr_score][0])) as $bp
  | (($ns|index($h)) // -1) as $hr
  | (.trace.ppr_ranking|length)==20 and .trace.zero_hop==false
    and $hr>=3 and $hp<$bp
    and ([.trace.seed_recall.rrf[0:5][].id])==["metrics","lint","cache","bm25"]
    and .trace.zero_hop_gate.eligible==false'

step "7. query · scenario 2 (soft-hypergraph bridge)"
S2Q=$(jq -r '.scenario2.query' "$FIX")
S2A=$(jq -r '.scenario2.seed_a' "$FIX")
S2B=$(jq -r '.scenario2.seed_b' "$FIX")
S2BR=$(jq -r '.scenario2.bridge' "$FIX")
run_ok "query S2" "$OUT/q2.json" \
  wikimem query "$S2Q" --workspace "$WS" --mock --json
assert_jq "query S2" "$OUT/q2.json" --arg a "$S2A" --arg b "$S2B" --arg br "$S2BR" '
  ([.trace.seed_recall.rrf[0:5][].id]) as $seeds
  | ([.trace.ppr_ranking[]|select(.is_seed|not)|.id]) as $ns
  | .trace.zero_hop==false
  and ($seeds|length)==2 and $seeds==[$a,$b]
  and ($seeds|index($br))==null
  and ([.trace.cards[]|select(.id==$br)|.is_seed][0])==false
  and (($ns|index($br)) // -1) >= 0 and (($ns|index($br)) // -1) < 5
  and (([.trace.seed_recall.bm25_ranking[]|select(.id==$br)|.score][0]) // 0)==0
  and (([.trace.seed_recall.vector_ranking[]|select(.id==$br)|.score][0]) // 0)==0
  and .trace.zero_hop_gate.eligible==false'

step "8. ingest (8th raw, twice idempotent)"
run_ok "ingest 1" "$OUT/ingest1.json" \
  wikimem ingest raw/缓存一致性协议.md --workspace "$WS" --mock --json
assert_jq "ingest 1" "$OUT/ingest1.json" '
  .command=="ingest" and .status=="written" and .llm_calls==0
  and .cache_status=="fresh" and (.created|index("缓存一致性协议"))!=null'
run_ok "ingest 2" "$OUT/ingest2.json" \
  wikimem ingest raw/缓存一致性协议.md --workspace "$WS" --mock --json
assert_jq "ingest 2" "$OUT/ingest2.json" '
  .command=="ingest" and .status=="unchanged" and .llm_calls==0
  and .created==[] and .updated==[] and .pending==[]'
[ "$(jq -r .wiki_state_after "$OUT/ingest1.json")" = \
  "$(jq -r .wiki_state_after "$OUT/ingest2.json")" ] \
  || fail "ingest is not idempotent"

step "9. exit codes (1/2/3/4)"
run_rc "lint --strict" 1 "$OUT/lint-strict.json" \
  wikimem lint --workspace "$WS" --mock --strict --json
assert_jq "lint --strict" "$OUT/lint-strict.json" '
  .command=="lint" and .summary.fatal==0 and .summary.error==0
  and .summary.warning>=1'

DUP="$OUT/dup-ws"
mkdir -p "$DUP"
cp -r "$WS/wiki" "$DUP/wiki"
FIRST=$(find "$DUP/wiki" -maxdepth 1 -name '*.md' | sort | head -1)
[ -n "$FIRST" ] || fail "no wiki page to duplicate"
cp "$FIRST" "$DUP/wiki/dup-copy.md"
run_rc "lint duplicate id" 3 "$OUT/dup.json" \
  wikimem lint --workspace "$DUP" --mock --json
assert_jq "lint duplicate id" "$OUT/dup.json" '
  .summary.fatal>=1 and .graph.graph_available==false
  and .graph.pagerank_converged==false
  and ([.findings[].code]|index("duplicate_id"))!=null'

run_rc "ingest bad raw path" 2 "$OUT/badraw.json" \
  wikimem ingest raw/nope.md --workspace "$WS" --mock --json
assert_jq "ingest bad raw path" "$OUT/badraw.json" '.error.code=="raw_not_found"'

run_rc "query missing key" 2 "$OUT/nokey.json" \
  env -u OPENAI_API_KEY -u MODEL_NAME -u WIKIMEM_MOCK \
  uv run wikimem query 'x' --workspace "$WS" --json
assert_jq "query missing key" "$OUT/nokey.json" '.error.code=="missing_api_key"'

WS4="$OUT/ws4"
run_ok "seed ws4" "$OUT/seed4.out" uv run python seed_demo_wiki.py --workspace "$WS4"
: > "$WS4/.wikimem"
run_rc "index write failure" 4 "$OUT/e4.json" \
  wikimem index --workspace "$WS4" --mock --json
assert_jq "index write failure" "$OUT/e4.json" \
  '.error.code=="write_failed" and .error.retryable==false'

step "10. canary secrecy"
run_ok "status -vv" "$OUT/verbose.json" \
  wikimem status --workspace "$WS" --mock -vv --json
if grep -R -F -q "$OPENAI_API_KEY" "$OUT" "$WS" 2>/dev/null; then
  printf '\nFAIL [canary]: secret leaked\n' >&2
  grep -R -F -n "$OPENAI_API_KEY" "$OUT" "$WS" >&2 || true
  exit 1
fi

printf '\nALL ACCEPTANCE CHECKS PASSED\n'
