# semantic_validator.py
from dataclasses import dataclass, field
import json
import re
from jsonschema import Draft7Validator

from .model_serving import Inference, OpenAI_Inference, Gemini_Inference


JUDGE_RESPONSE_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["is_equivalent", "summary", "issues"],
    "additionalProperties": False,
    "properties": {
        "is_equivalent": {"type": "boolean"},
        "summary": {"type": "string"},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["category", "severity", "message"],
                "additionalProperties": False,
                "properties": {
                    "category": {
                        "enum": [
                            "linearity",
                            "sets",
                            "parameters",
                            "variables",
                            "constraints",
                            "objective",
                            "other",
                        ]
                    },
                    "severity": {"enum": ["error", "warning"]},
                    "message": {"type": "string"},
                },
            },
        },
    },
}


@dataclass
class SemanticIssue:
    category: str
    severity: str
    message: str


@dataclass
class SemanticValidationResult:
    is_valid: bool
    summary: str
    issues: list[SemanticIssue] = field(default_factory=list)
    raw_response: str = ""

    def error_messages(self) -> list[str]:
        return [
            f"[{issue.category}] {issue.message}"
            for issue in self.issues
            if issue.severity == "error"
        ]


JUDGE_SYSTEM_PROMPT = """
You are an expert Operations Research auditor. Your job is to determine whether a candidate optimization-model JSON produced by a modeller is mathematically and logically equivalent to the ground-truth problem specification (`parameters.json` and `problem_info.json`).

OUTPUT FORMAT:
Return ONLY raw JSON (no markdown fences, no commentary) matching this exact schema:
{
  "is_equivalent": true | false,
  "summary": "Brief one-sentence verdict",
  "issues": [
    {
      "category": "linearity" | "sets" | "parameters" | "variables" | "constraints" | "objective" | "other",
      "severity": "error" | "warning",
      "message": "Specific discrepancy"
    }
  ]
}

EQUIVALENCE RULES (read carefully):
1. Symbol names DO NOT need to match (e.g., `x1` vs `units_A` or scalar variables `x1, x2` vs indexed `x[i]` are equivalent if their mathematical roles, index domains, and bounds match).
2. Algebraic rearrangements are equivalent (e.g., `x + y <= 10` is equivalent to `x <= 10 - y`; multiplying an inequality by -1 flips its sense appropriately).
3. Every numeric value in `parameters.json` must be faithfully represented in the candidate model's parameters (or directly in expressions with identical meaning). Flag missing, hallucinated, or altered numbers as `severity: "error"`.
4. Check `linearity` ("linear" vs "nonlinear"), `objective.sense` ("minimize" vs "maximize"), objective coefficients/terms, variable domains (`continuous`, `integer`, `binary`) and `lower_bound` / `upper_bound`, and every constraint's sense (`<=`, `>=`, `==`) and mathematical relation against `problem_info.json`.
5. Ignore cosmetic differences in `description` or `name` fields unless they indicate a reversed or wrong semantic meaning.
6. Set `"is_equivalent": true` ONLY when there are zero `"error"`-level issues. Minor stylistic differences can be `"warning"` with `"is_equivalent": true`.
""".strip()


class ModellerSemanticValidator:
    """Uses an OpenAI model to verify logical equivalence between modeller JSON and ground truth."""

    _FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

    def __init__(
        self,
        provider: str = "gemini",
        model: str = "gemini-3.8-flash",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = 0.0,
        inference_engine: Inference | None = None,
    ):
        self.temperature = temperature
        self._response_validator = Draft7Validator(JUDGE_RESPONSE_SCHEMA)
        if inference_engine is not None:
            self.engine = inference_engine
        else:
            self.engine = Gemini_Inference(
                system_prompt=JUDGE_SYSTEM_PROMPT,
                model=model or "gemini-3.8-flash",
                api_key=api_key,
            )

    @staticmethod
    def _to_pretty_json(payload: str | dict | None) -> str:
        if payload is None:
            return "null"
        if isinstance(payload, str):
            try:
                return json.dumps(json.loads(payload), indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                return payload.strip()
        return json.dumps(payload, indent=2, ensure_ascii=False)

    def _strip_fences(self, text: str) -> str:
        text = text.strip()
        matches = self._FENCE_RE.findall(text)
        if len(matches) == 1:
            return matches[0].strip()
        return text

    def validate(
        self,
        modeller_output: str | dict,
        parameters_json: str | dict,
        problem_info_json: str | dict | None = None,
        problem_description: str | None = None,
        max_new_tokens: int = 1500,
    ) -> SemanticValidationResult:
        candidate_str = self._to_pretty_json(modeller_output)
        params_str = self._to_pretty_json(parameters_json)
        info_str = self._to_pretty_json(problem_info_json)

        sections = []
        if problem_description:
            sections.append(f"### ORIGINAL WORD PROBLEM (CONTEXT) ###\n{problem_description.strip()}")
        sections.append(f"### GROUND TRUTH: parameters.json ###\n{params_str}")
        if problem_info_json is not None:
            sections.append(f"### GROUND TRUTH: problem_info.json ###\n{info_str}")
        sections.append(f"### CANDIDATE MODELLER OUTPUT ###\n{candidate_str}")
        sections.append("Compare the candidate model against the ground truth and return the JSON verdict.")

        prompt = "\n\n".join(sections)
        raw_reply = self.engine.run_chat(
            [{"role": "user", "content": prompt}],
            max_new_tokens=max_new_tokens,
            temperature=self.temperature,
        )

        cleaned = self._strip_fences(raw_reply)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return SemanticValidationResult(
                is_valid=False,
                summary="Judge model returned invalid JSON.",
                issues=[
                    SemanticIssue(
                        category="other",
                        severity="error",
                        message=f"Failed to parse judge response as JSON: {exc}",
                    )
                ],
                raw_response=raw_reply,
            )

        schema_errors = list(self._response_validator.iter_errors(parsed))
        if schema_errors:
            return SemanticValidationResult(
                is_valid=False,
                summary="Judge response did not match expected verdict schema.",
                issues=[
                    SemanticIssue(
                        category="other",
                        severity="error",
                        message=f"{list(err.path)}: {err.message}",
                    )
                    for err in schema_errors
                ],
                raw_response=raw_reply,
            )

        issues = [
            SemanticIssue(
                category=item["category"],
                severity=item["severity"],
                message=item["message"],
            )
            for item in parsed["issues"]
        ]
        has_errors = any(i.severity == "error" for i in issues)
        is_valid = bool(parsed["is_equivalent"]) and not has_errors

        return SemanticValidationResult(
            is_valid=is_valid,
            summary=parsed["summary"],
            issues=issues,
            raw_response=raw_reply,
        )