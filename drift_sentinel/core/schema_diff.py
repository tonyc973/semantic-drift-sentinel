"""
Schema-Level Structural Diffing

Complements embedding-based drift detection with precise, explainable
structural analysis. While embeddings catch *semantic* drift (meaning changed),
this module catches *structural* drift (shape changed):

  - Fields added or removed
  - Field types changed (string -> int, flat -> nested object)
  - Nesting depth changes (flat key -> nested object)
  - Field renames (heuristic: same position + same type + similar values)

The embedding detector answers: "Is the response *meaning* different?"
The schema differ answers: "Is the response *shape* different, and *how*?"

Usage:
    differ = SchemaTracker()

    # Learn baseline shape from first N responses
    for response in baseline_responses:
        differ.observe("slack-mcp::get_threads", response)

    # Compare new responses
    diff = differ.compare("slack-mcp::get_threads", new_response)
    if diff.has_changes:
        print(diff.summary)
        print(diff.changes)  # field-level detail
"""

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger("drift_sentinel.schema_diff")


# ---------------------------------------------------------------------------
# Schema representation
# ---------------------------------------------------------------------------

# Type tags for JSON values
_TYPE_MAP = {
    str: "string",
    int: "number",
    float: "number",
    bool: "boolean",
    type(None): "null",
    list: "array",
    dict: "object",
}


def _type_tag(value: Any) -> str:
    """Return a stable type tag for a JSON value."""
    return _TYPE_MAP.get(type(value), "unknown")


def extract_schema(obj: Any, path: str = "$", max_depth: int = 10) -> dict[str, str]:
    """
    Extract a flat schema from a JSON-like object.

    Returns a dict mapping dotted paths to type tags:
        {"$.channel": "string", "$.reply_count": "number", "$.reactions": "object",
         "$.reactions.thumbsup": "number"}

    Arrays are represented by their element schema (sampled from first element).
    """
    schema: dict[str, str] = {}

    if max_depth <= 0:
        schema[path] = _type_tag(obj)
        return schema

    if isinstance(obj, dict):
        schema[path] = "object"
        for key, value in sorted(obj.items()):
            child_path = f"{path}.{key}"
            schema.update(extract_schema(value, child_path, max_depth - 1))
    elif isinstance(obj, list):
        schema[path] = "array"
        if obj:
            # Sample first element for element schema
            schema.update(extract_schema(obj[0], f"{path}[]", max_depth - 1))
    else:
        schema[path] = _type_tag(obj)

    return schema


def _parse_content(content: str) -> Optional[Any]:
    """Try to parse content as JSON. Returns None if not JSON."""
    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Schema fingerprint — a compact representation of a schema
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SchemaFingerprint:
    """Immutable representation of an observed JSON schema."""
    fields: frozenset  # frozenset of (path, type_tag) tuples
    top_level_keys: frozenset  # just the immediate keys under $
    depth: int  # max nesting depth

    @classmethod
    def from_schema(cls, schema: dict[str, str]) -> "SchemaFingerprint":
        fields = frozenset(schema.items())
        top_keys = frozenset(
            k.split(".")[1] for k in schema if k.startswith("$.") and k.count(".") == 1
        )
        depth = max((k.count(".") for k in schema), default=0)
        return cls(fields=fields, top_level_keys=top_keys, depth=depth)

    @property
    def field_paths(self) -> set[str]:
        return {path for path, _ in self.fields}

    @property
    def field_types(self) -> dict[str, str]:
        return dict(self.fields)


# ---------------------------------------------------------------------------
# Diff result
# ---------------------------------------------------------------------------

@dataclass
class FieldChange:
    """A single structural change between baseline and observed schema."""
    change_type: str  # "added" | "removed" | "type_changed" | "possible_rename"
    path: str
    baseline_type: Optional[str] = None
    observed_type: Optional[str] = None
    rename_from: Optional[str] = None  # for possible_rename
    confidence: float = 1.0  # 0-1, lower for heuristic matches

    @property
    def is_breaking(self) -> bool:
        """Would this change likely break an agent parsing the response?"""
        return self.change_type in ("removed", "type_changed", "possible_rename")


@dataclass
class SchemaDiff:
    """Result of comparing an observed schema against a baseline."""
    changes: list[FieldChange] = field(default_factory=list)
    baseline_field_count: int = 0
    observed_field_count: int = 0

    @property
    def has_changes(self) -> bool:
        return len(self.changes) > 0

    @property
    def breaking_changes(self) -> list[FieldChange]:
        return [c for c in self.changes if c.is_breaking]

    @property
    def added_fields(self) -> list[FieldChange]:
        return [c for c in self.changes if c.change_type == "added"]

    @property
    def removed_fields(self) -> list[FieldChange]:
        return [c for c in self.changes if c.change_type == "removed"]

    @property
    def type_changes(self) -> list[FieldChange]:
        return [c for c in self.changes if c.change_type == "type_changed"]

    @property
    def possible_renames(self) -> list[FieldChange]:
        return [c for c in self.changes if c.change_type == "possible_rename"]

    @property
    def severity(self) -> str:
        """Determine severity based on structural changes."""
        n_breaking = len(self.breaking_changes)
        n_total = len(self.changes)
        if n_total == 0:
            return "none"
        base_count = max(self.baseline_field_count, 1)
        breaking_ratio = n_breaking / base_count

        if breaking_ratio > 0.5 or n_breaking >= 5:
            return "critical"
        elif breaking_ratio > 0.3 or n_breaking >= 3:
            return "high"
        elif n_breaking >= 1:
            return "medium"
        elif n_total >= 1:
            return "low"
        return "none"

    @property
    def summary(self) -> str:
        parts = []
        if self.added_fields:
            parts.append(f"+{len(self.added_fields)} added")
        if self.removed_fields:
            parts.append(f"-{len(self.removed_fields)} removed")
        if self.type_changes:
            parts.append(f"~{len(self.type_changes)} type changed")
        if self.possible_renames:
            parts.append(f"?{len(self.possible_renames)} possible renames")
        return ", ".join(parts) if parts else "no changes"


# ---------------------------------------------------------------------------
# Schema comparison engine
# ---------------------------------------------------------------------------

def diff_schemas(baseline: dict[str, str], observed: dict[str, str]) -> SchemaDiff:
    """
    Compare two flat schemas and return detailed structural differences.

    Uses heuristics to detect likely field renames (a removed + added pair
    with the same type at the same depth level).
    """
    base_paths = set(baseline.keys())
    obs_paths = set(observed.keys())

    added_paths = obs_paths - base_paths
    removed_paths = base_paths - obs_paths
    common_paths = base_paths & obs_paths

    changes: list[FieldChange] = []

    # 1. Type changes on fields that exist in both
    for path in sorted(common_paths):
        if baseline[path] != observed[path]:
            changes.append(FieldChange(
                change_type="type_changed",
                path=path,
                baseline_type=baseline[path],
                observed_type=observed[path],
            ))

    # 2. Detect possible renames before reporting adds/removes
    # Heuristic: a removed field and an added field at the same depth,
    # with the same type, are likely a rename.
    rename_pairs = _detect_renames(baseline, observed, removed_paths, added_paths)
    renamed_removed = set()
    renamed_added = set()

    for old_path, new_path, confidence in rename_pairs:
        changes.append(FieldChange(
            change_type="possible_rename",
            path=new_path,
            baseline_type=baseline[old_path],
            observed_type=observed[new_path],
            rename_from=old_path,
            confidence=confidence,
        ))
        renamed_removed.add(old_path)
        renamed_added.add(new_path)

    # 3. Pure additions (not part of a rename)
    for path in sorted(added_paths - renamed_added):
        changes.append(FieldChange(
            change_type="added",
            path=path,
            observed_type=observed[path],
        ))

    # 4. Pure removals (not part of a rename)
    for path in sorted(removed_paths - renamed_removed):
        changes.append(FieldChange(
            change_type="removed",
            path=path,
            baseline_type=baseline[path],
        ))

    return SchemaDiff(
        changes=changes,
        baseline_field_count=len(base_paths),
        observed_field_count=len(obs_paths),
    )


def _detect_renames(
    baseline: dict[str, str],
    observed: dict[str, str],
    removed: set[str],
    added: set[str],
) -> list[tuple[str, str, float]]:
    """
    Heuristic rename detection.

    Match removed/added field pairs by:
      1. Same parent path (same depth level)
      2. Same type tag
      3. Leaf name similarity (common prefix/suffix)

    Returns list of (old_path, new_path, confidence) tuples.
    """
    if not removed or not added:
        return []

    # Group by (parent_path, type) for matching
    def _parent(path: str) -> str:
        parts = path.rsplit(".", 1)
        return parts[0] if len(parts) > 1 else "$"

    def _leaf(path: str) -> str:
        return path.rsplit(".", 1)[-1]

    removed_by_group: dict[tuple[str, str], list[str]] = {}
    for path in removed:
        key = (_parent(path), baseline[path])
        removed_by_group.setdefault(key, []).append(path)

    added_by_group: dict[tuple[str, str], list[str]] = {}
    for path in added:
        key = (_parent(path), observed[path])
        added_by_group.setdefault(key, []).append(path)

    renames = []
    used_removed = set()
    used_added = set()

    for group_key in removed_by_group:
        if group_key not in added_by_group:
            continue

        rem_list = removed_by_group[group_key]
        add_list = added_by_group[group_key]

        # Score all pairs and greedily match best
        pairs = []
        for rp in rem_list:
            for ap in add_list:
                score = _name_similarity(_leaf(rp), _leaf(ap))
                pairs.append((score, rp, ap))

        pairs.sort(reverse=True)

        for score, rp, ap in pairs:
            if rp in used_removed or ap in used_added:
                continue
            # Only consider it a rename if there's *some* similarity,
            # or if there's exactly one candidate in each group
            if score > 0.2 or (len(rem_list) == 1 and len(add_list) == 1):
                confidence = min(1.0, score + 0.3) if score > 0.2 else 0.4
                renames.append((rp, ap, round(confidence, 2)))
                used_removed.add(rp)
                used_added.add(ap)

    return renames


def _name_similarity(a: str, b: str) -> float:
    """
    Simple string similarity for field names.
    Uses longest common subsequence ratio.
    """
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0

    # Normalize: lowercase, strip underscores/hyphens
    a_norm = a.lower().replace("_", "").replace("-", "")
    b_norm = b.lower().replace("_", "").replace("-", "")

    if a_norm == b_norm:
        return 0.95

    # LCS length ratio
    m, n = len(a_norm), len(b_norm)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a_norm[i - 1] == b_norm[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[m][n]
    return (2.0 * lcs_len) / (m + n)


# ---------------------------------------------------------------------------
# Schema Tracker — maintains per-tool baseline schemas
# ---------------------------------------------------------------------------

class SchemaTracker:
    """
    Tracks the structural schema of tool responses over time.

    Maintains a "consensus schema" per tool (the union of fields seen across
    baseline observations, with majority-vote types) and compares new
    responses against it.
    """

    def __init__(self, min_observations: int = 5):
        self.min_observations = min_observations
        # key -> list of observed schemas (during baseline building)
        self._observations: dict[str, list[dict[str, str]]] = {}
        # key -> consensus baseline schema
        self._baselines: dict[str, dict[str, str]] = {}
        # key -> count of non-JSON responses
        self._non_json_counts: dict[str, int] = {}

    def observe(self, tool_key: str, content: str) -> Optional[SchemaDiff]:
        """
        Observe a tool response. During baseline building, accumulates schemas.
        After baseline is established, returns a SchemaDiff if structure changed.

        Returns None during baseline building or if content isn't JSON.
        """
        parsed = _parse_content(content)
        if parsed is None:
            self._non_json_counts[tool_key] = self._non_json_counts.get(tool_key, 0) + 1
            return None

        schema = extract_schema(parsed)

        # Still building baseline?
        if tool_key not in self._baselines:
            if tool_key not in self._observations:
                self._observations[tool_key] = []
            self._observations[tool_key].append(schema)

            if len(self._observations[tool_key]) >= self.min_observations:
                self._baselines[tool_key] = self._build_consensus(
                    self._observations[tool_key]
                )
                del self._observations[tool_key]
                logger.info(
                    "Schema baseline established for %s (%d fields)",
                    tool_key, len(self._baselines[tool_key]),
                )
            return None

        # Compare against baseline
        diff = diff_schemas(self._baselines[tool_key], schema)
        return diff if diff.has_changes else None

    def _build_consensus(self, schemas: list[dict[str, str]]) -> dict[str, str]:
        """
        Build a consensus schema from multiple observations.

        A field is included if it appears in >50% of observations.
        Its type is the most common type observed.
        """
        n = len(schemas)
        field_counts: Counter = Counter()
        type_counts: dict[str, Counter] = {}

        for schema in schemas:
            for path, type_tag in schema.items():
                field_counts[path] += 1
                if path not in type_counts:
                    type_counts[path] = Counter()
                type_counts[path][type_tag] += 1

        consensus = {}
        threshold = n * 0.5
        for path, count in field_counts.items():
            if count >= threshold:
                consensus[path] = type_counts[path].most_common(1)[0][0]

        return consensus

    def get_baseline(self, tool_key: str) -> Optional[dict[str, str]]:
        """Return the baseline schema for a tool, if established."""
        return self._baselines.get(tool_key)

    def reset_baseline(self, tool_key: str) -> None:
        """Clear the baseline for a tool, forcing re-observation."""
        self._baselines.pop(tool_key, None)
        self._observations.pop(tool_key, None)

    def has_baseline(self, tool_key: str) -> bool:
        return tool_key in self._baselines
