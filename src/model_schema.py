import json
import re
from jsonschema import Draft7Validator

MODEL_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["linearity", "parameters", "sets",
                 "variables", "constraints", "objective"],
    "additionalProperties": False,
    "properties": {
        "linearity": {"enum": ["linear", "nonlinear"]},

        "sets": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["symbol", "description", "values"],
                "properties": {
                    "symbol":      {"type": "string"},
                    "description": {"type": "string"},
                    "values":      {"type": "array"},
                },
            },
        },

        "parameters": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["symbol", "type", "index_sets", "index_names",
                             "description", "domain", "unit", "value"],
                "properties": {
                    "symbol":      {"type": "string"},
                    "type":        {"type": "string"},
                    "index_sets":  {"type": "array", "items": {"type": "string"}},
                    "index_names": {"type": "array", "items": {"type": "string"}},
                    "description": {"type": "string"},
                    "domain":      {"type": "string"},
                    "unit":        {"type": ["string", "null"]},
                    "value":       {"anyOf": [
                        {"type": "number"},
                        {"type": "object"},   # {label: num} or {row: {col: num}}
                    ]},
                },
            },
        },

        "variables": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["symbol", "type", "index_sets", "index_names",
                             "description", "unit", "lower_bound"],
                "properties": {
                    "symbol":      {"type": "string"},
                    "type":        {"type": "string"},
                    "index_sets":  {"type": "array", "items": {"type": "string"}},
                    "index_names": {"type": "array", "items": {"type": "string"}},
                    "description": {"type": "string"},
                    "unit":        {"type": ["string", "null"]},
                    "lower_bound": {"type": ["number", "null"]},
                    "upper_bound": {"type": ["number", "null"]},
                },
            },
        },

        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "description", "for_all",
                             "lhs", "sense", "rhs"],
                "properties": {
                    "name":        {"type": "string"},
                    "description": {"type": "string"},
                    "for_all":     {"type": "array",
                                    "items": {"type": "object"}},
                    "lhs":         {"type": "string"},
                    "sense":       {"enum": ["<=", ">=", "==", "<", ">"]},
                    "rhs":         {"type": ["string", "number"]},
                },
            },
        },

        "objective": {
            "type": "object",
            "required": ["name", "sense", "expression", "description"],
            "properties": {
                "name":        {"type": "string"},
                "sense":       {"enum": ["minimize", "maximize"]},
                "expression":  {"type": "string"},
                "description": {"type": "string"},
            },
        },
    },
}

class FenceError(ValueError):
        """Raised when the raw output contains multiple fenced blocks."""

class ModelSchemaValidator:
    """Validates the SLM's six-key optimization-model JSON."""

    _FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

    def __init__(self, schema: dict = MODEL_SCHEMA):
        self._validator = Draft7Validator(schema)   # build once

    def _strip_fences(self, text: str) -> str:
        text = text.strip()
        matches = self._FENCE_RE.findall(text)
        if len(matches) == 1:
            return matches[0].strip()
        if len(matches) > 1:
            raise FenceError(
                f"Ambiguous output: found {len(matches)} fenced JSON blocks, expected at most 1"
            )
        return text

    def validate(self, raw: str) -> tuple[dict | None, list[str]]:
        """
        Returns (parsed_json_or_None, list_of_error_strings).
        Empty list means the JSON is schema-valid.
        """
        try:
            text = self._strip_fences(raw)
        except FenceError as e:
            return None, [str(e)]
        try:
            data = json.loads(text, parse_constant=self._reject_constant)
        except (json.JSONDecodeError, ValueError) as e:
            return None, [f"Invalid JSON: {e}"]


        errors = sorted(self._validator.iter_errors(data), key=lambda e: e.path)
        return data, [f"{list(e.path)}: {e.message}" for e in errors]

    def is_valid(self, raw: str) -> bool:
        parsed, _errors = self.validate(raw)
        return parsed is not None and not _errors


    @staticmethod
    def _reject_constant(token: str):
        raise ValueError(f"Non-standard JSON constant {token!r} is not allowed")

def _tests():
    import sys
    import math

    validator = ModelSchemaValidator()

    # ---------- valid fixtures ----------

    VALID_MINIMAL = json.dumps({
        "linearity": "linear",
        "parameters": [],
        "sets": [],
        "variables": [],
        "constraints": [],
        "objective": {
            "name": "Cost",
            "sense": "minimize",
            "expression": "5*x1 + 4*x2",
            "description": "total cost",
        },
    })

    VALID_FULL = json.dumps({
        "linearity": "linear",
        "sets": [
            {"symbol": "S", "description": "sources", "values": ["A", "B"]},
        ],
        "parameters": [
            {"symbol": "cost", "type": "numeric", "index_sets": ["S"],
             "index_names": ["i"], "description": "unit cost",
             "domain": "continuous", "unit": "euros",
             "value": {"A": 5, "B": 4}},
        ],
        "variables": [
            {"symbol": "x", "type": "continuous", "index_sets": ["S"],
             "index_names": ["i"], "description": "shipped units",
             "unit": "units", "lower_bound": 0, "upper_bound": None},
        ],
        "constraints": [
            {"name": "Demand", "description": "meet demand",
             "for_all": [], "lhs": "x['A'] + x['B']",
             "sense": ">=", "rhs": 10},
        ],
        "objective": {
            "name": "TotalCost",
            "sense": "minimize",
            "expression": "sum {i in S} cost[i] * x[i]",
            "description": "minimize total cost",
        },
    })

    # SLMs love wrapping JSON in fences — both variants must be accepted.
    VALID_FENCED_JSON = "```json\n" + VALID_MINIMAL + "\n```"
    VALID_FENCED_BARE = "```\n"    + VALID_MINIMAL + "\n```"

    # ---------- invalid fixtures ----------

    NOT_JSON      = "Sure! Here is your model: ..."          # unparseable
    JSON_NOT_OBJ  = "[]"                                     # list, not object
    MISSING_KEYS  = json.dumps({"linearity": "linear"})      # 5 keys absent

    EXTRA_KEY = json.dumps({
        **json.loads(VALID_MINIMAL),
        "task": "extraneous",                                # forbidden key
    })

    BAD_LINEARITY = json.dumps({
        **json.loads(VALID_MINIMAL),
        "linearity": "quadratic",
    })

    BAD_SET = json.dumps({
        **json.loads(VALID_MINIMAL),
        "sets": [{"description": "missing symbol", "values": []}],
    })

    BAD_PARAM_VALUE = json.dumps({
        **json.loads(VALID_MINIMAL),
        "parameters": [{
            "symbol": "p", "type": "numeric", "index_sets": [],
            "index_names": [], "description": "",
            "domain": "continuous", "unit": None,
            "value": True,                                   # bool ≠ number
        }],
    })

    BAD_VAR_BOUND = json.dumps({
        **json.loads(VALID_MINIMAL),
        "variables": [{
            "symbol": "x", "type": "continuous", "index_sets": [],
            "index_names": [], "description": "",
            "unit": None, "lower_bound": "abc", "upper_bound": None,
        }],
    })

    BAD_CONSTRAINT_SENSE = json.dumps({
        **json.loads(VALID_MINIMAL),
        "constraints": [{
            "name": "C1", "description": "",
            "for_all": [], "lhs": "x", "sense": "less than", "rhs": 5,
        }],
    })

    BAD_OBJECTIVE_SENSE = json.dumps({
        **json.loads(VALID_MINIMAL),
        "objective": {
            "name": "obj", "sense": "min", "expression": "x",
            "description": "",
        },
    })

    # One fixture that should surface several errors at once — verifies that
    # iter_errors() collects everything, not just the first violation.
    MULTI_ERROR = json.dumps({
        "linearity": "linear",
        "parameters": [],
        "sets": [],
        "variables": [{
            "symbol": "x", "type": "continuous", "index_sets": [],
            "index_names": [], "description": "",
            "unit": None, "lower_bound": "not-a-number", "upper_bound": None,
        }],
        "constraints": [{
            "name": "C1", "description": "", "for_all": [],
            "lhs": "x", "sense": "wat", "rhs": 5,
        }],
        "objective": {
            "name": "obj", "sense": "minimize", "expression": "x",
            "description": "",
        },
        "task": "should not be here",
    })

    # ---------- run ----------

    CASES = [
        # name                                raw                    expect_valid
        ("valid minimal model",               VALID_MINIMAL,         True),
        ("valid fully populated model",       VALID_FULL,            True),
        ("valid model in ```json fence",      VALID_FENCED_JSON,     True),
        ("valid model in bare ``` fence",     VALID_FENCED_BARE,     True),
        ("not JSON at all",                   NOT_JSON,              False),
        ("JSON but not an object",            JSON_NOT_OBJ,          False),
        ("missing required top-level keys",   MISSING_KEYS,          False),
        ("extra top-level key",               EXTRA_KEY,             False),
        ("invalid linearity value",           BAD_LINEARITY,         False),
        ("set element missing 'symbol'",      BAD_SET,               False),
        ("parameter.value is a boolean",      BAD_PARAM_VALUE,       False),
        ("variable.lower_bound is a string",  BAD_VAR_BOUND,         False),
        ("constraint.sense invalid",          BAD_CONSTRAINT_SENSE,  False),
        ("objective.sense invalid",           BAD_OBJECTIVE_SENSE,   False),
        ("many errors at once",               MULTI_ERROR,           False),
    ]

    failed = 0
    for name, raw, expect_valid in CASES:
        parsed, errors = validator.validate(raw)
        passed = (not errors) if expect_valid else bool(errors)

        # For the truly unparseable case we also expect parsed is None.
        if name == "not JSON at all" and parsed is not None:
            passed = False

        status = "PASS" if passed else "FAIL"
        kind = type(parsed).__name__ if parsed is not None else "None"
        print(f"[{status}] {name:<36}  parsed={kind:<6} errors={len(errors)}")
        for err in errors:
            print(f"         - {err}")
        if not passed:
            failed += 1

    print()
    if failed:
        print(f"{failed}/{len(CASES)} case(s) FAILED")
        sys.exit(1)
    print(f"All {len(CASES)} cases passed.")

    # ============================================================
    # EDGE CASES
    # ============================================================

    def _base_with(**overrides) -> dict:
        """Take VALID_MINIMAL and patch top-level keys."""
        d = json.loads(VALID_MINIMAL)
        d.update(overrides)
        return d

    var = lambda **kw: {
        "symbol": "x", "type": "continuous", "index_sets": [],
        "index_names": [], "description": "", "unit": None,
        "lower_bound": 0, "upper_bound": None, **kw,
    }
    param = lambda **kw: {
        "symbol": "p", "type": "numeric", "index_sets": [],
        "index_names": [], "description": "", "domain": "continuous",
        "unit": None, "value": 1, **kw,
    }

    # ---- Tier 1: real bugs (must be rejected) ----
    # Constructed via raw string to preserve the non-standard literal:
    EDGE_NAN_VALUE = (
        '{"linearity":"linear","parameters":[{"symbol":"p","type":"numeric",'
        '"index_sets":[],"index_names":[],"description":"","domain":"continuous",'
        '"unit":null,"value":NaN}],"sets":[],"variables":[],"constraints":[],'
        '"objective":{"name":"o","sense":"minimize","expression":"x","description":""}}'
    )
    EDGE_INF_VALUE = EDGE_NAN_VALUE.replace("NaN", "Infinity")
    EDGE_NEG_INF_VALUE = EDGE_NAN_VALUE.replace("NaN", "-Infinity")

    # ---- Tier 2: schema limitations (currently PASS, documented) ----
    EDGE_DUPLICATE_VARS = json.dumps(
        _base_with(variables=[var(), var()])          # two `x`s
    )
    EDGE_EMPTY_SYMBOL = json.dumps(
        _base_with(variables=[var(symbol="")])
    )
    EDGE_VALUE_DICT_BAD_LEAVES = json.dumps(
        _base_with(parameters=[param(value={"A": "not-a-number"})])
    )
    EDGE_ZERO_BOUND = json.dumps(
        _base_with(variables=[var(lower_bound=0, upper_bound=0)])
    )
    EDGE_EMPTY_CONSTRAINTS = json.dumps(_base_with(constraints=[]))
    EDGE_UNREFERENCED_SYMBOL = json.dumps(
        _base_with(objective={
            "name": "o", "sense": "minimize",
            "expression": "y_that_was_never_declared", "description": "",
        })
    )

    # ---- Tier 2b: type ambiguities worth pinning ----
    EDGE_BOOL_AS_BOUND = json.dumps(_base_with(variables=[var(lower_bound=True)]))
    EDGE_INT_AS_NUMBER = json.dumps(_base_with(variables=[var(lower_bound=0, upper_bound=10**100)]))
    EDGE_FLOAT_AS_NUMBER = json.dumps(_base_with(variables=[var(lower_bound=0.5)]))
    EDGE_DUP_KEYS_SELF_CORRECT = (
        '{"linearity":"nonsense","linearity":"linear","parameters":[],"sets":[],'
        '"variables":[],"constraints":[],'
        '"objective":{"name":"o","sense":"minimize","expression":"x","description":""}}'
    )   # Python keeps the LAST "linear" → passes

    # ---- Tier 3: fence-stripper behavior ----
    EDGE_PROSE_BEFORE_FENCE = "Here is the model:\n```json\n" + VALID_MINIMAL + "\n```"
    EDGE_PROSE_AFTER_FENCE  = "```json\n" + VALID_MINIMAL + "\n```\nHope this helps!"
    EDGE_UNCLOSED_FENCE     = "```json\n" + VALID_MINIMAL
    EDGE_TWO_FENCES         = ("```json\n" + VALID_MINIMAL + "\n```\n"
                               "```json\n" + VALID_MINIMAL + "\n```")

    # ---- Tier 4: parser trivia ----
    EDGE_EMPTY_INPUT      = ""
    EDGE_WHITESPACE_INPUT = "   \n\t  "
    EDGE_EMPTY_FENCE      = "```\n\n```"
    EDGE_UNICODE          = json.dumps(
        _base_with(objective={
            "name": "café", "sense": "minimize", "expression": "x",
            "description": "ünïcode 中文 🚀",
        })
    )

    # ---- Runner -------------------------------------------------------
    #
    # Columns: (name, raw, expect_valid, note)
    #
    EDGE_CASES = [
        # Tier 1 — real bugs, MUST be rejected after the parse_constant fix
        ("NaN as parameter value",        EDGE_NAN_VALUE,       False, "Tier1 bug"),
        ("Infinity as parameter value",   EDGE_INF_VALUE,       False, "Tier1 bug"),
        ("-Infinity as parameter value",  EDGE_NEG_INF_VALUE,   False, "Tier1 bug"),

        # Tier 2 — schema limitations, currently PASS (documents the gap)
        ("duplicate variable symbols",    EDGE_DUPLICATE_VARS,  True,  "schema gap"),
        ("empty-string symbol",           EDGE_EMPTY_SYMBOL,    True,  "schema gap"),
        ("value dict w/ non-numeric leaf",EDGE_VALUE_DICT_BAD_LEAVES, True, "schema gap"),
        ("zero as lower/upper bound",     EDGE_ZERO_BOUND,      True,  "falsy-but-valid"),
        ("empty constraints array",       EDGE_EMPTY_CONSTRAINTS, True, "schema gap"),
        ("unreferenced symbol in expr",   EDGE_UNREFERENCED_SYMBOL, True, "schema gap"),

        # Tier 2b — type ambiguities
        ("bool as numeric bound",         EDGE_BOOL_AS_BOUND,   False, "bool != number"),
        ("huge int as bound",             EDGE_INT_AS_NUMBER,   True,  "10**100 ok"),
        ("float as bound",                EDGE_FLOAT_AS_NUMBER, True,  "ok"),
        ("duplicate keys, last wins",     EDGE_DUP_KEYS_SELF_CORRECT, True, "json quirk"),

        # Tier 3 — fence-stripper behavior (current, may be "wrong")
        ("prose before ``` fence",        EDGE_PROSE_BEFORE_FENCE, True, "stripper"),
        ("prose after ``` fence",         EDGE_PROSE_AFTER_FENCE,  True, "stripper"),
        ("unclosed ``` fence",            EDGE_UNCLOSED_FENCE,     False, "stripper"),
        ("two ``` fenced blocks",         EDGE_TWO_FENCES,         False, "stripper"),

        # Tier 4 — parser trivia
        ("empty string input",            EDGE_EMPTY_INPUT,     False, "parser"),
        ("whitespace-only input",         EDGE_WHITESPACE_INPUT,False, "parser"),
        ("empty ``` fence",               EDGE_EMPTY_FENCE,     False, "parser"),
        ("unicode strings",               EDGE_UNICODE,         True,  "ok"),
    ]

    failed = 0
    for name, raw, expect_valid, tag in EDGE_CASES:
        parsed, errors = validator.validate(raw)
        passed = (not errors) if expect_valid else bool(errors)

        # For the NaN/Inf tier-1 cases, also assert parsing actually failed.
        if tag == "Tier1 bug":
            passed = passed and parsed is None

        status = "PASS" if passed else "FAIL"
        kind = type(parsed).__name__ if parsed is not None else "None"
        print(f"[{status}] [{tag:<14}] {name:<32} parsed={kind:<6} errors={len(errors)}")
        for err in errors:
            print(f"         - {err}")
        if not passed:
            failed += 1

    print()
    if failed:
        print(f"{failed}/{len(EDGE_CASES)} edge case(s) FAILED")
        sys.exit(1)
    print(f"All {len(EDGE_CASES)} edge cases passed.")

if __name__ == "__main__":
    _tests()