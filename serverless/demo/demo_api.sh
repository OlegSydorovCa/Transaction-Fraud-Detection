#!/usr/bin/env bash
# Calls the deployed API with the demo transactions at several risk_appetite values.
#
#   ./demo_api.sh https://<endpoint>/
#
# Needs curl and jq. If the endpoint requires authentication, set CURL_AUTH, for example:
#   CURL_AUTH="--aws-sigv4 aws:amz:eu-central-1:lambda --user $AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" ./demo_api.sh <url>
set -euo pipefail

URL="${1:?Usage: $0 <endpoint-url>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILE="$SCRIPT_DIR/demo_transactions.json"
DIALS=(0.0 0.2 0.3 0.5 0.6 0.7 1.0)

for tool in curl jq; do
    command -v "$tool" >/dev/null 2>&1 || { echo "ERROR: '$tool' is required."; exit 1; }
done

COUNT="$(jq length "$FILE")"
for ((i = 0; i < COUNT; i++)); do
    NAME="$(jq -r ".[$i].name" "$FILE")"
    ACTUALLY="$(jq -r ".[$i].actually" "$FILE")"
    TX="$(jq -c ".[$i].transaction" "$FILE")"
    echo "== $NAME (actually: $ACTUALLY)"
    for a in "${DIALS[@]}"; do
        printf "   risk_appetite=%-4s " "$a"
        # shellcheck disable=SC2086
        curl -s -X POST "$URL" ${CURL_AUTH:-} -H "Content-Type: application/json" \
            -d "{\"transaction\": $TX, \"risk_appetite\": $a}" \
            | jq -r 'if .error then "ERROR \(.error.code): \(.error.message)" else "\(.decision)  threshold=\(.threshold)  score=\(.score)  probability=\(.fraud_probability)" end'
    done
done
