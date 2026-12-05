#!/usr/bin/env bash
# Builds the Lambda layer for the fraud scoring function (Python 3.12, x86_64).
#
#   ./prepare-lambda.sh                 install the wheels with pip, no Docker needed
#   USE_DOCKER=1 ./prepare-lambda.sh    install inside the AWS Lambda Python 3.12 image instead
#
# The layer zip unpacks to /opt/python/..., which is what lambda_function.py expects:
#   /opt/python/models/fraud_model.joblib.gz   the model, gzip-compressed (62 MB -> 13 MB). Without it the
#                                              layer would exceed the 250 MB AWS limit. The Lambda unpacks it
#                                              to /tmp at cold start. COMPRESS_MODEL=0 ships the raw file.
#   /opt/python/models/risk_policy.json
#   /opt/python/{numpy,scipy,sklearn,pandas,joblib,...}
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_VERSION="3.12"
ARCH="x86_64"
PYTHON_RUNTIME_IMAGE="public.ecr.aws/lambda/python:${PYTHON_VERSION}"

LAYER_DIR="$SCRIPT_DIR/layer"
LAYER_ZIP="$SCRIPT_DIR/fraud-detection-layer.zip"
MODEL_FILE="$SCRIPT_DIR/../models/fraud_model.joblib"
POLICY_FILE="$SCRIPT_DIR/../models/risk_policy.json"
REQUIREMENTS_FILE="$SCRIPT_DIR/requirements-layer.txt"

PYTHON_BIN="${PYTHON_BIN:-python3}"
USE_DOCKER="${USE_DOCKER:-0}"
COMPRESS_MODEL="${COMPRESS_MODEL:-1}"
MAX_UNZIPPED_MB=250          # AWS limit for the function code and all its layers together
MAX_DIRECT_UPLOAD_MB=50      # larger zips must be uploaded through S3

# Windows shells (Git Bash, Cygwin) hand native Windows tools Unix-style paths. Convert when possible.
native_path() {
    if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi
}

sha256_of() {                      # sha256_of FILE, or sha256_of - to read standard input
    local input="${1:--}"
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$input" | cut -d' ' -f1
    else shasum -a 256 "$input" | cut -d' ' -f1; fi
}

echo "[1/7] Checking required files and tools..."

for file in "$MODEL_FILE" "$POLICY_FILE" "$REQUIREMENTS_FILE"; do
    if [[ ! -f "$file" ]]; then
        echo "ERROR: Required file not found: $file"
        exit 1
    fi
done
for tool in zip unzip find du gzip; do
    command -v "$tool" >/dev/null 2>&1 || { echo "ERROR: '$tool' is required but not installed."; exit 1; }
done
if [[ "$USE_DOCKER" == "1" ]]; then
    command -v docker >/dev/null 2>&1 || { echo "ERROR: USE_DOCKER=1 but docker is not installed."; exit 1; }
else
    command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "ERROR: '$PYTHON_BIN' not found. Set PYTHON_BIN to a Python with pip."; exit 1; }
fi

echo "[2/7] Checking that the model, the risk policy and the pinned scikit-learn belong together..."

MODEL_SHA="$(sha256_of "$MODEL_FILE")"
if ! grep -q "\"sha256\": \"$MODEL_SHA\"" "$POLICY_FILE"; then
    echo "ERROR: risk_policy.json was not produced for this model file (SHA-256 $MODEL_SHA)."
    echo "       Re-run notebook 04, or restore the matching model."
    exit 1
fi
POLICY_SKLEARN="$(grep -o '"sklearn_version": "[^"]*"' "$POLICY_FILE" | cut -d'"' -f4)"
PINNED_SKLEARN="$(grep -i '^scikit-learn==' "$REQUIREMENTS_FILE" | head -1 | cut -d= -f3 | tr -d '[:space:]')"
if [[ -z "$PINNED_SKLEARN" || "$POLICY_SKLEARN" != "$PINNED_SKLEARN" ]]; then
    echo "ERROR: requirements-layer.txt pins scikit-learn '${PINNED_SKLEARN:-nothing}', the model was trained with '$POLICY_SKLEARN'."
    exit 1
fi
echo "      model sha256 ${MODEL_SHA:0:12}..., scikit-learn $PINNED_SKLEARN"

echo "[3/7] Cleaning old build artifacts..."

rm -rf "$LAYER_DIR"
rm -f "$LAYER_ZIP"

echo "[4/7] Creating layer directory structure and copying the model and the policy..."

mkdir -p "$LAYER_DIR/python/models"
cp "$POLICY_FILE" "$LAYER_DIR/python/models/risk_policy.json"
if [[ "$COMPRESS_MODEL" == "1" ]]; then
    MODEL_ENTRY="python/models/fraud_model.joblib.gz"
    gzip -6 -c "$MODEL_FILE" > "$LAYER_DIR/$MODEL_ENTRY"
    # The Lambda checks the SHA-256 of the unpacked file against the policy, so prove the round trip here.
    if [[ "$(gzip -dc "$LAYER_DIR/$MODEL_ENTRY" | sha256_of -)" != "$MODEL_SHA" ]]; then
        echo "ERROR: the compressed model does not unpack to the original file."
        exit 1
    fi
    echo "      model compressed: $(du -m "$MODEL_FILE" | cut -f1) MB -> $(du -m "$LAYER_DIR/$MODEL_ENTRY" | cut -f1) MB"
else
    MODEL_ENTRY="python/models/fraud_model.joblib"
    cp "$MODEL_FILE" "$LAYER_DIR/$MODEL_ENTRY"
fi

echo "[5/7] Installing Python dependencies into the layer (Python $PYTHON_VERSION, $ARCH)..."

if [[ "$USE_DOCKER" == "1" ]]; then
    # MSYS_NO_PATHCONV stops Git Bash from rewriting the container paths.
    MSYS_NO_PATHCONV=1 docker run --rm \
        --platform linux/amd64 \
        --entrypoint /bin/bash \
        -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
        -v "$LAYER_DIR":/opt/layer \
        -v "$REQUIREMENTS_FILE":/tmp/requirements-layer.txt:ro \
        "$PYTHON_RUNTIME_IMAGE" \
        -c "python -m pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements-layer.txt -t /opt/layer/python \
            && chown -R \"\$HOST_UID:\$HOST_GID\" /opt/layer"
else
    # Wheels built for the Lambda platform. Newer numpy and scipy wheels use the manylinux_2_27 and
    # manylinux_2_28 tags, so those tags must be listed or pip reports that numpy cannot be found.
    PLATFORM_ARGS=()
    for tag in "manylinux_2_28_$ARCH" "manylinux_2_27_$ARCH" "manylinux2014_$ARCH" "manylinux_2_17_$ARCH"; do
        PLATFORM_ARGS+=(--platform "$tag")
    done
    "$PYTHON_BIN" -m pip install \
        --no-cache-dir --only-binary=:all: --implementation cp --python-version "$PYTHON_VERSION" \
        "${PLATFORM_ARGS[@]}" \
        --target "$(native_path "$LAYER_DIR/python")" \
        -r "$(native_path "$REQUIREMENTS_FILE")"
fi

echo "[6/7] Removing files the Lambda does not need (tests, bytecode caches, console scripts)..."

find "$LAYER_DIR/python" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "$LAYER_DIR/python" -type d -name "tests" -prune -exec rm -rf {} +
find "$LAYER_DIR/python" -type f -name "*.pyc" -delete
rm -rf "$LAYER_DIR/python/bin"

UNZIPPED_MB="$(du -sm "$LAYER_DIR/python" | cut -f1)"
echo "      unpacked layer size: ${UNZIPPED_MB} MB (AWS limit: ${MAX_UNZIPPED_MB} MB for code and layers together)"
if (( UNZIPPED_MB > MAX_UNZIPPED_MB )); then
    echo "ERROR: the layer is larger than the AWS limit of ${MAX_UNZIPPED_MB} MB."
    exit 1
fi

echo "[7/7] Creating the layer zip and checking its structure..."

( cd "$LAYER_DIR" && zip -qr -9 "$LAYER_ZIP" python )

LISTING="$(unzip -Z1 "$LAYER_ZIP")"
for entry in "$MODEL_ENTRY" python/models/risk_policy.json \
             python/sklearn/__init__.py python/scipy/__init__.py python/numpy/__init__.py \
             python/pandas/__init__.py python/joblib/__init__.py; do
    if ! grep -qx "$entry" <<<"$LISTING"; then
        echo "ERROR: $entry is missing from the zip."
        exit 1
    fi
done

ZIP_MB="$(du -m "$LAYER_ZIP" | cut -f1)"
echo
echo "Done."
echo "  Created:   $LAYER_ZIP (${ZIP_MB} MB zipped, ${UNZIPPED_MB} MB unpacked)"
if (( ZIP_MB > MAX_DIRECT_UPLOAD_MB )); then
    echo "  Upload:    larger than ${MAX_DIRECT_UPLOAD_MB} MB, so upload it to S3 and publish the layer from there."
fi
echo
echo "Zip structure:"
echo "  $MODEL_ENTRY"
echo "  python/models/risk_policy.json"
echo "  python/{numpy,scipy,sklearn,pandas,joblib,...}"
echo
echo "Lambda settings: runtime python${PYTHON_VERSION}, architecture ${ARCH}, memory 1024 MB or more,"
echo "handler lambda_function.lambda_handler, this layer attached. The defaults of MODEL_PATH and"
echo "POLICY_PATH already point to /opt/python/models/."
