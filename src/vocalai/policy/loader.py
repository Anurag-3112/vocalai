"""Validated JSON policy loader."""

import json
from pathlib import Path

from pydantic import ValidationError

from vocalai.policy.models import PolicyDocument

DEFAULT_POLICY_PATH = Path("policies/finserv_default.json")


class PolicyLoadError(ValueError):
    """Raised when a policy JSON file is missing, malformed, or fails validation."""


def load_policy_from_text(raw_json: str) -> PolicyDocument:
    """Parse and validate a PolicyDocument from JSON text."""
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise PolicyLoadError(f"Invalid JSON in policy: {exc.msg}") from exc

    if not isinstance(parsed, dict):
        raise PolicyLoadError("Policy root must be a JSON object.")

    try:
        return PolicyDocument.model_validate(parsed)
    except ValidationError as exc:
        raise PolicyLoadError(f"Policy validation failed: {exc}") from exc


def load_policy(path: Path | str = DEFAULT_POLICY_PATH) -> PolicyDocument:
    """Load and validate a JSON policy file from disk."""
    policy_path = Path(path)
    try:
        raw_json = policy_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyLoadError(f"Unable to read policy file {policy_path}: {exc}") from exc

    return load_policy_from_text(raw_json)
