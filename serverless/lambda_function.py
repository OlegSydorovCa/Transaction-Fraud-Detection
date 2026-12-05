"""Fraud scoring Lambda with a risk appetite parameter.

The model (models/fraud_model.joblib) scores a transaction. The risk policy (models/risk_policy.json,
produced by notebook 04) turns the score and the amount into a decision. Both files ship in the layer:
    /opt/python/models/fraud_model.joblib.gz   (the same file, gzip-compressed; a plain .joblib also works)
    /opt/python/models/risk_policy.json

Request (API Gateway proxy event or a direct invocation):
    {
      "transaction": {"amt": 180.0, "category": "grocery_pos",
                      "trans_date_trans_time": "2020-06-21 23:14:25", "dob": "1988-03-09",
                      "lat": 40.7, "long": -74.0, "merch_lat": 40.9, "merch_long": -73.8},
      "risk_appetite": 0.5
    }
    The transaction fields may also sit at the top level of the payload.

Choose the risk with at most one of these keys (none means the default profile):
    risk_appetite  float from 0 (most cautious) to 1 (most permissive)
    risk_profile   "strict" | "balanced" | "lenient"
    threshold      float from 0 to 1, a fraction of tree votes
    constraints    {"min_recall", "max_fpr", "max_flag_rate", "min_precision"}
    cost           {"cost_review", "cost_friction", "loss_multiplier", "fixed_fraud_cost"}
    base_rate      optional expected fraud base rate, applies the prior-shift correction to the probability

The Lambda never logs the transaction content.
"""
import base64
import gzip
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn

LOGGER = logging.getLogger()
LOGGER.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

MODEL_PATH = os.environ.get("MODEL_PATH", "/opt/python/models/fraud_model.joblib")
POLICY_PATH = os.environ.get("POLICY_PATH", "/opt/python/models/risk_policy.json")
VERIFY_MODEL_HASH = os.environ.get("VERIFY_MODEL_HASH", "true").lower() == "true"
ALLOW_VERSION_MISMATCH = os.environ.get("ALLOW_VERSION_MISMATCH", "false").lower() == "true"
STRICT_CATEGORY = os.environ.get("STRICT_CATEGORY", "true").lower() == "true"
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", "100000"))

# Feature order must match training
FEATURES = ["amt", "category", "hour", "day_of_week", "age_years", "distance_km"]

# Raw fields the caller sends. The model features are derived from them exactly as in notebook 03.
REQUIRED_FIELDS = ["amt", "category", "trans_date_trans_time", "dob", "lat", "long", "merch_lat", "merch_long"]

EARTH_RADIUS_KM = 6_371.0088
SELECTORS = ("risk_appetite", "risk_profile", "threshold", "constraints", "cost")
CONSTRAINT_KEYS = ("min_recall", "max_fpr", "max_flag_rate", "min_precision")
COST_KEYS = ("cost_review", "cost_friction", "loss_multiplier", "fixed_fraud_cost")


# ---------------------------------------------------------------------------------------------------
# Loading. Everything below runs once per cold start.
# ---------------------------------------------------------------------------------------------------
def _sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _materialize_model(path):
    """Return a readable model file. The layer ships it gzip-compressed (<path>.gz) to stay under the
    250 MB Lambda limit, so it is unpacked to the temp directory once per cold start."""
    if os.path.exists(path):
        return path
    packed = path + ".gz"
    if not os.path.exists(packed):
        raise FileNotFoundError(f"Model file not found: {path} (nor {packed})")
    target = os.path.join(os.environ.get("MODEL_CACHE_DIR", tempfile.gettempdir()), os.path.basename(path))
    with gzip.open(packed, "rb") as source, open(target, "wb") as sink:
        shutil.copyfileobj(source, sink, 1 << 20)
    return target


def _known_categories(pipeline):
    prep = pipeline.named_steps["prep"]
    columns = next(spec[2] for spec in prep.transformers_ if spec[0] == "categorical")
    encoder = prep.named_transformers_["categorical"]
    return set(encoder.categories_[list(columns).index("category")])


with open(POLICY_PATH, encoding="utf-8") as handle:
    policy = json.load(handle)

MODEL_FILE = _materialize_model(MODEL_PATH)
if VERIFY_MODEL_HASH and _sha256(MODEL_FILE) != policy["model"]["sha256"]:
    raise RuntimeError("The model file does not match the risk policy (SHA-256 differs).")
if sklearn.__version__ != policy["model"]["sklearn_version"] and not ALLOW_VERSION_MISMATCH:
    raise RuntimeError(f"scikit-learn {sklearn.__version__} differs from the training version "
                       f"{policy['model']['sklearn_version']}.")

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
if bundle["features"] != FEATURES or policy["model"]["features"] != FEATURES:
    raise RuntimeError("Feature order differs between the code, the model and the policy.")
model.named_steps["model"].n_jobs = 1          # one row per request: threads only add overhead

LEVELS = int(policy["model"]["score_levels"])
CALIBRATION = policy["calibration"]["probability_by_votes"]
CALIBRATION_BASE_RATE = policy["calibration"]["base_rate"]
OPERATING_TABLE = pd.DataFrame(policy["operating_table"]).set_index("votes")
FPR_BY_VOTES = OPERATING_TABLE["fpr"].tolist()
DIAL_ANCHORS = {key: policy["risk_appetite"]["anchors"][key] for key in ("floor_fpr", "mid_votes", "top_votes")}
KNOWN_CATEGORIES = _known_categories(model)
POLICY_ID = f"{policy['policy_version']}+{policy['model']['sha256'][:12]}"


# ---------------------------------------------------------------------------------------------------
# Decision logic. It mirrors notebook 04 and is tested against it.
# ---------------------------------------------------------------------------------------------------
def shift_prior(probability, base_from, base_to):
    odds = probability / (1 - probability) * (base_to / (1 - base_to)) / (base_from / (1 - base_from))
    return odds / (1 + odds)


def check_dial(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"risk_appetite must be a number between 0 and 1, got {value!r}.")
    return float(value)


def dial_votes(value, fpr_by_votes, floor_fpr, mid_votes, top_votes):
    """Threshold in tree votes for a dial value. fpr_by_votes[i] is the validation FPR at threshold i + 1."""
    r = check_dial(value)
    fpr = np.asarray(fpr_by_votes, dtype=float)
    f_top, f_mid = fpr[top_votes - 1], fpr[mid_votes - 1]
    if r <= 0.5:
        log_target = np.log(f_top) + (r / 0.5) * (np.log(f_mid) - np.log(f_top))
    else:
        log_target = np.log(f_mid) + ((r - 0.5) / 0.5) * (np.log(floor_fpr) - np.log(f_mid))
    within = fpr <= np.exp(log_target) * (1 + 1e-9)
    return int(np.argmax(within)) + 1 if within.any() else len(fpr)


def resolve_votes(table, *, min_recall=None, max_fpr=None, max_flag_rate=None, min_precision=None):
    """Threshold that satisfies every limit. A recall target takes the largest feasible threshold,
    friction limits alone take the smallest."""
    given = {name: value for name, value in
             {"min_recall": min_recall, "max_fpr": max_fpr, "max_flag_rate": max_flag_rate,
              "min_precision": min_precision}.items() if value is not None}
    if not given:
        raise ValueError("Give at least one limit.")
    ok = pd.Series(True, index=table.index)
    if min_recall is not None:
        ok &= table["recall"] >= min_recall
    if max_fpr is not None:
        ok &= table["fpr"] <= max_fpr
    if max_flag_rate is not None:
        ok &= table["flag_rate"] <= max_flag_rate
    if min_precision is not None:
        ok &= table["precision"].fillna(1.0) >= min_precision
    if not ok.any():
        reach = {"best recall": table["recall"].max(), "lowest FPR": table["fpr"].min(),
                 "lowest flag rate": table["flag_rate"].min(), "best precision": table["precision"].max()}
        raise ValueError(f"Infeasible: {given}. Reachable on validation: "
                         + ", ".join(f"{name} {value:.4f}" for name, value in reach.items()) + ".")
    feasible = table.index[ok]
    return int(feasible.max() if min_recall is not None else feasible.min())


def cost_flags(p, amount, cost_review, cost_friction, loss_multiplier, fixed_fraud_cost):
    return p * (loss_multiplier * amount + fixed_fraud_cost) > cost_review + (1 - p) * cost_friction


def decide(score, amount, *, risk_appetite=None, risk_profile=None, threshold=None, constraints=None,
           cost=None, base_rate=None):
    if sum(item is not None for item in (risk_appetite, risk_profile, threshold, constraints, cost)) > 1:
        raise ValueError("Give at most one of risk_appetite, risk_profile, threshold, constraints, cost.")
    votes = min(max(int(round(score * LEVELS)), 0), LEVELS)
    p = CALIBRATION[votes]
    if base_rate is not None:
        p = shift_prior(p, CALIBRATION_BASE_RATE, base_rate)
    if cost is not None:
        settings = {**policy["cost_rule"]["defaults"], **cost}
        return {"flag": bool(cost_flags(p, amount, **settings)), "probability": p, "threshold": None, "rule": "cost"}
    if risk_appetite is not None:
        k = dial_votes(risk_appetite, FPR_BY_VOTES, **DIAL_ANCHORS)
        rule = f"risk_appetite:{float(risk_appetite):.3f}"
    elif constraints is not None:
        k, rule = resolve_votes(OPERATING_TABLE, **constraints), "constraints"
    elif threshold is not None:
        k, rule = int(math.ceil(threshold * LEVELS - 1e-9)), "threshold"
    else:
        name = risk_profile or policy["default_profile"]
        k, rule = policy["profiles"][name]["votes"], f"profile:{name}"
    return {"flag": votes >= k, "probability": p, "threshold": k / LEVELS, "rule": rule}


# ---------------------------------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------------------------------
class RequestError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _number(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RequestError(400, "invalid_field", f"{name} must be a finite number.")
    if low is not None and value < low or high is not None and value > high:
        bounds = " and ".join(text for text in (f">= {low:g}" if low is not None else "", f"<= {high:g}" if high is not None else "") if text)
        raise RequestError(400, "invalid_field", f"{name} must be {bounds}.")
    return float(value)


def _moment(value, name):
    if not isinstance(value, str):
        raise RequestError(400, "invalid_field", f"{name} must be an ISO 8601 string.")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        raise RequestError(400, "invalid_field", f"{name} must be an ISO 8601 date or date and time, for example 2020-06-21 23:14:25.")
    return parsed.replace(tzinfo=None)      # the model was trained on the recorded wall-clock time


def derive_features(transaction):
    """Raw transaction fields to the model features, with the same definitions as notebook 03."""
    missing = [field for field in REQUIRED_FIELDS if transaction.get(field) is None]
    if missing:
        raise RequestError(400, "missing_field", f"Missing required fields: {', '.join(missing)}.")
    amount = _number(transaction["amt"], "amt", low=0.0, high=1e9)
    category = transaction["category"]
    if not isinstance(category, str) or not category:
        raise RequestError(400, "invalid_field", "category must be a non-empty string.")
    if STRICT_CATEGORY and category not in KNOWN_CATEGORIES:
        raise RequestError(400, "unknown_category", f"category {category!r} is unknown. Known: {sorted(KNOWN_CATEGORIES)}.")
    moment = _moment(transaction["trans_date_trans_time"], "trans_date_trans_time")
    born = _moment(transaction["dob"], "dob")
    if born > moment:
        raise RequestError(400, "invalid_field", "dob is after the transaction time.")
    lat1, lon1 = _number(transaction["lat"], "lat", -90, 90), _number(transaction["long"], "long", -180, 180)
    lat2, lon2 = _number(transaction["merch_lat"], "merch_lat", -90, 90), _number(transaction["merch_long"], "merch_long", -180, 180)

    before_birthday = (moment.month * 100 + moment.day) < (born.month * 100 + born.day)
    phi1, phi2, lam1, lam2 = map(math.radians, (lat1, lat2, lon1, lon2))
    a = math.sin((phi2 - phi1) / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin((lam2 - lam1) / 2) ** 2
    return {
        "amt": amount,
        "category": category,
        "hour": moment.hour,
        "day_of_week": moment.weekday(),                       # Monday is 0, as in pandas
        "age_years": moment.year - born.year - int(before_birthday),
        "distance_km": 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, a))),
    }


def parse_selectors(payload):
    chosen = [name for name in SELECTORS if payload.get(name) is not None]
    if len(chosen) > 1:
        raise RequestError(400, "conflicting_selectors", f"Give at most one of {', '.join(SELECTORS)}. Received: {', '.join(chosen)}.")
    options = {}
    if "risk_appetite" in chosen:
        try:
            options["risk_appetite"] = check_dial(payload["risk_appetite"])
        except ValueError as error:
            raise RequestError(400, "invalid_risk_appetite", str(error))
    if "risk_profile" in chosen:
        if payload["risk_profile"] not in policy["profiles"]:
            raise RequestError(400, "invalid_risk_profile", f"risk_profile must be one of {sorted(policy['profiles'])}.")
        options["risk_profile"] = payload["risk_profile"]
    if "threshold" in chosen:
        options["threshold"] = _number(payload["threshold"], "threshold", 0.0, 1.0)
    for name, allowed in (("constraints", CONSTRAINT_KEYS), ("cost", COST_KEYS)):
        if name in chosen:
            values = payload[name]
            if not isinstance(values, dict) or (name == "constraints" and not values):
                raise RequestError(400, f"invalid_{name}", f"{name} must be an object with keys from {list(allowed)}.")
            unknown = sorted(set(values) - set(allowed))
            if unknown:
                raise RequestError(400, f"invalid_{name}", f"Unknown {name} keys: {unknown}. Allowed: {list(allowed)}.")
            options[name] = {key: _number(value, f"{name}.{key}", low=0.0) for key, value in values.items()}
    if payload.get("base_rate") is not None:
        rate = _number(payload["base_rate"], "base_rate")
        if not 0.0 < rate < 1.0:
            raise RequestError(400, "invalid_base_rate", "base_rate must be between 0 and 1, exclusive.")
        options["base_rate"] = rate
    return options


def _is_proxy_event(event):
    return isinstance(event, dict) and "body" in event and any(key in event for key in ("requestContext", "httpMethod", "version"))


def _payload(event):
    if not _is_proxy_event(event):
        return event
    body = event["body"]
    if body is None:
        raise RequestError(400, "empty_body", "The request body is empty.")
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    if isinstance(body, str):
        if len(body.encode("utf-8")) > MAX_BODY_BYTES:
            raise RequestError(413, "body_too_large", f"The request body exceeds {MAX_BODY_BYTES} bytes.")
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            raise RequestError(400, "invalid_json", "The request body is not valid JSON.")
    return body


def _response(status, body, proxy):
    if proxy:
        return {"statusCode": status, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}
    return body if status == 200 else {**body, "statusCode": status}


# ---------------------------------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------------------------------
def score_transaction(features):
    frame = pd.DataFrame([features], columns=FEATURES)
    return float(model.predict_proba(frame)[0, 1])


def _warm_up():
    category = sorted(KNOWN_CATEGORIES)[0]
    score_transaction({"amt": 50.0, "category": category, "hour": 12, "day_of_week": 2, "age_years": 40, "distance_km": 30.0})


_warm_up()


def lambda_handler(event, context):
    started = time.perf_counter()
    proxy = _is_proxy_event(event)
    request_id = getattr(context, "aws_request_id", None)
    status, rule, flag = 200, None, None
    try:
        payload = _payload(event)
        if not isinstance(payload, dict):
            raise RequestError(400, "invalid_request", "The request must be a JSON object.")
        transaction = payload["transaction"] if isinstance(payload.get("transaction"), dict) else payload
        options = parse_selectors(payload)
        features = derive_features(transaction)
        score = score_transaction(features)
        try:
            result = decide(score, features["amt"], **options)
        except ValueError as error:
            raise RequestError(422, "infeasible_request", str(error))
        rule, flag = result["rule"], result["flag"]
        body = {
            "decision": "flag" if flag else "approve",
            "flag": flag,
            "score": round(score, 4),
            "fraud_probability": round(result["probability"], 6),
            "threshold": result["threshold"],
            "rule": rule,
            "policy": POLICY_ID,
            "request_id": request_id,
        }
    except RequestError as error:
        status = error.status
        body = {"error": {"code": error.code, "message": error.message}, "request_id": request_id}
    except Exception:
        LOGGER.exception("Scoring failed")
        status = 500
        body = {"error": {"code": "internal_error", "message": "The transaction could not be scored."}, "request_id": request_id}
    LOGGER.info(json.dumps({"request_id": request_id, "status": status, "rule": rule, "flag": flag,
                            "latency_ms": round(1000 * (time.perf_counter() - started), 2), "policy": POLICY_ID}))
    return _response(status, body, proxy)


if __name__ == "__main__":
    import sys
    with open(sys.argv[1], encoding="utf-8") as event_file:
        print(json.dumps(lambda_handler(json.load(event_file), None), indent=2))
