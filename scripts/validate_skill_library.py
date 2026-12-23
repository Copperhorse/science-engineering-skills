#!/usr/bin/env python3
"""Static validator for the science-engineering-skills Agent Skills library.

Uses Python standard library only. Validates:
- Directory structure and expected skill presence
- YAML frontmatter syntax and Agent Skills specification compliance
- Name matching directory name, naming regex, description length
- Recommended SKILL.md line budgets (target <=350, hard max 500)
- Relative markdown link resolution (references, examples, scripts)
- Presence and schema validity of evals/evals.json and cross_skill_evals.json
- Absence of unresolved placeholders or duplicate skill names
- Python syntax validity of all bundled .py scripts
"""

from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SKILL_CATEGORIES = (
    "data-science",
    "data-engineering",
    "machine-learning",
    "mlops",
    "ai-engineering",
    "critical-review",
)

EXPECTED_SKILLS: dict[str, list[str]] = {
    "data-science": [
        "data-profiling-and-eda",
        "statistical-analysis",
        "experimental-design-and-causal-inference",
        "data-quality-and-validation",
        "feature-engineering",
        "ml-problem-framing-and-baselines",
        "model-validation-and-data-leakage-audit",
        "model-evaluation-and-threshold-optimization",
        "model-error-analysis-and-interpretability",
        "time-series-analysis-and-forecasting",
    ],
    "data-engineering": [
        "python-data-science-engineering",
        "sql-engineering-and-query-optimization",
        "data-pipeline-engineering",
        "data-modeling-and-warehousing",
        "pipeline-orchestration-and-observability",
        "python-testing-and-performance-profiling",
    ],
    "machine-learning": [
        "scikit-learn-model-development",
        "pytorch-model-development",
        "neural-network-training-and-debugging",
        "transfer-learning-and-fine-tuning",
        "hardware-aware-ml-training-and-inference",
    ],
    "mlops": [
        "experiment-tracking-and-reproducibility",
        "model-serving-and-monitoring",
    ],
    "ai-engineering": [
        "rag-and-retrieval-engineering",
        "retrieval-evaluation-and-reranking",
        "llm-application-and-agent-engineering",
        "llm-evaluation-and-benchmarking",
        "local-llm-inference-optimization",
    ],
    "critical-review": [
        "scientific-methodology-reviewer",
    ],
}

ROOT_REQUIRED_FILES = (
    "README.md",
    "AGENT_PRINCIPLES.md",
    "SKILL_ROUTING.md",
    "SKILL_COVERAGE_MATRIX.md",
    "SOURCE_NOTES.md",
    "evals/cross_skill_evals.json",
    "scripts/validate_skill_library.py",
)

ALLOWED_FRONTMATTER_KEYS = {
    "name",
    "description",
    "license",
    "compatibility",
    "metadata",
    "allowed-tools",
}

NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
MD_LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
PLACEHOLDER_PATTERNS = [
    re.compile(r"\bTODO\b"),
    re.compile(r"\bFIXME\b"),
    re.compile(r"\bTBD\b"),
    re.compile(r"\bPLACEHOLDER\b", re.IGNORECASE),
    re.compile(r"<\s*insert\b", re.IGNORECASE),
    re.compile(r"\.\.\.\s*fill\s+in", re.IGNORECASE),
]

TARGET_MAX_LINES = 350
HARD_MAX_LINES = 500
MIN_SKILL_LINES = 100


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    skill_line_counts: dict[str, int] = field(default_factory=dict)
    total_files_checked: int = 0

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def parse_frontmatter(text: str) -> tuple[dict[str, object] | None, str, str | None]:
    """Minimal YAML frontmatter parser using stdlib only.

    Supports scalar key: value, folded/literal scalars (> / | / >- / |-),
    quoted strings, and 1-level nested mappings (such as metadata:).
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text, "Missing opening '---' frontmatter delimiter on line 1"

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None, text, "Missing closing '---' frontmatter delimiter"

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :])

    data: dict[str, object] = {}
    i = 0
    while i < len(fm_lines):
        raw = fm_lines[i]
        if not raw.strip() or raw.lstrip().startswith("#"):
            i += 1
            continue
        if raw[0].isspace():
            return None, body, f"Unexpected indentation in frontmatter at line {i + 2}: {raw!r}"
        if ":" not in raw:
            return None, body, f"Invalid YAML line {i + 2}: {raw!r}"

        key, rest = raw.split(":", 1)
        key = key.strip()
        val = rest.strip()

        if val in (">", ">-", "|", "|-"):
            block_lines: list[str] = []
            i += 1
            while i < len(fm_lines) and (fm_lines[i].startswith("  ") or not fm_lines[i].strip()):
                block_lines.append(fm_lines[i].strip())
                i += 1
            sep = "\n" if val.startswith("|") else " "
            data[key] = sep.join(line for line in block_lines if line).strip()
            continue

        if val == "":
            # Nested mapping (e.g., metadata:)
            nested: dict[str, str] = {}
            i += 1
            while i < len(fm_lines):
                sub = fm_lines[i]
                if not sub.strip() or sub.lstrip().startswith("#"):
                    i += 1
                    continue
                if not sub.startswith(" "):
                    break
                if ":" not in sub:
                    return None, body, f"Invalid nested YAML at line {i + 2}: {sub!r}"
                sk, sv = sub.strip().split(":", 1)
                nested[sk.strip()] = sv.strip().strip('"').strip("'")
                i += 1
            data[key] = nested
            continue

        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            val = val[1:-1]
        data[key] = val
        i += 1

    return data, body, None


INLINE_CODE_PATTERN = re.compile(r"`[^`\n]+`")


def strip_code_fences(markdown: str) -> str:
    """Remove fenced code blocks and inline code spans so placeholder/link checks ignore code literals."""
    out: list[str] = []
    in_fence = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(INLINE_CODE_PATTERN.sub("", line))
    return "\n".join(out)


def check_placeholders(path: Path, text: str, report: ValidationReport, root: Path) -> None:
    prose = strip_code_fences(text)
    rel = path.relative_to(root)
    for pat in PLACEHOLDER_PATTERNS:
        m = pat.search(prose)
        if m:
            report.error(f"{rel}: unresolved placeholder matched {m.group(0)!r}")


def check_markdown_links(path: Path, text: str, report: ValidationReport, root: Path) -> None:
    prose = strip_code_fences(text)
    rel = path.relative_to(root)
    for match in MD_LINK_PATTERN.finditer(prose):
        target = match.group(1).strip()
        if not target or target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        target_no_anchor = target.split("#", 1)[0]
        if not target_no_anchor:
            continue
        resolved = (path.parent / target_no_anchor).resolve()
        if not resolved.exists():
            report.error(f"{rel}: broken relative link -> {target}")


def validate_evals_json(
    evals_path: Path,
    expected_skill_name: str,
    report: ValidationReport,
    root: Path,
) -> None:
    rel = evals_path.relative_to(root)
    if not evals_path.exists():
        report.error(f"{rel}: missing evals.json")
        return

    try:
        payload = json.loads(evals_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        report.error(f"{rel}: invalid JSON ({exc})")
        return

    if not isinstance(payload, dict):
        report.error(f"{rel}: root must be a JSON object")
        return

    if payload.get("skill_name") != expected_skill_name:
        report.error(
            f"{rel}: skill_name {payload.get('skill_name')!r} != {expected_skill_name!r}"
        )

    evals = payload.get("evals")
    if not isinstance(evals, list) or len(evals) < 3:
        report.error(f"{rel}: 'evals' must be a list with at least 3 entries")
        return

    seen_ids: set[int] = set()
    for idx, entry in enumerate(evals):
        if not isinstance(entry, dict):
            report.error(f"{rel}: evals[{idx}] must be an object")
            continue
        eid = entry.get("id")
        if not isinstance(eid, int) or eid in seen_ids:
            report.error(f"{rel}: evals[{idx}] has missing/duplicate integer 'id'")
        else:
            seen_ids.add(eid)

        for req_str in ("prompt", "expected_output"):
            val = entry.get(req_str)
            if not isinstance(val, str) or len(val.strip()) < 20:
                report.error(f"{rel}: evals[{idx}].{req_str} must be a non-trivial string")

        files = entry.get("files")
        if not isinstance(files, list):
            report.error(f"{rel}: evals[{idx}].files must be a list")

        expectations = entry.get("expectations")
        if not isinstance(expectations, list) or len(expectations) < 3:
            report.error(f"{rel}: evals[{idx}].expectations must list at least 3 checks")
        elif any(not isinstance(x, str) or not x.strip() for x in expectations):
            report.error(f"{rel}: evals[{idx}].expectations contains empty/non-string item")


def validate_cross_skill_evals(path: Path, all_skill_names: set[str], report: ValidationReport, root: Path) -> None:
    rel = path.relative_to(root)
    if not path.exists():
        report.error(f"{rel}: missing cross-skill evals file")
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        report.error(f"{rel}: invalid JSON ({exc})")
        return

    evals = payload.get("evals") if isinstance(payload, dict) else None
    if not isinstance(evals, list) or len(evals) < 8:
        report.error(f"{rel}: must contain at least 8 cross-skill evaluation entries")
        return

    for idx, entry in enumerate(evals):
        if not isinstance(entry, dict):
            report.error(f"{rel}: evals[{idx}] must be an object")
            continue
        skills = entry.get("skills_involved")
        if not isinstance(skills, list) or len(skills) < 2:
            report.error(f"{rel}: evals[{idx}].skills_involved must reference >= 2 skills")
        else:
            unknown = [s for s in skills if s not in all_skill_names]
            if unknown:
                report.error(f"{rel}: evals[{idx}] references unknown skills: {unknown}")
        for field_name in ("prompt", "expected_output"):
            if not isinstance(entry.get(field_name), str) or len(entry[field_name].strip()) < 20:
                report.error(f"{rel}: evals[{idx}].{field_name} must be a non-trivial string")
        expectations = entry.get("expectations")
        if not isinstance(expectations, list) or len(expectations) < 3:
            report.error(f"{rel}: evals[{idx}].expectations must have >= 3 items")


def validate_python_script(path: Path, report: ValidationReport, root: Path) -> None:
    rel = path.relative_to(root)
    try:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(rel))
    except SyntaxError as exc:
        report.error(f"{rel}: Python syntax error at line {exc.lineno}: {exc.msg}")


def validate_skill_dir(
    skill_dir: Path,
    seen_names: dict[str, Path],
    report: ValidationReport,
    root: Path,
) -> None:
    rel_dir = skill_dir.relative_to(root)
    folder_name = skill_dir.name
    skill_md = skill_dir / "SKILL.md"

    if not skill_md.exists():
        report.error(f"{rel_dir}: missing SKILL.md")
        return

    text = skill_md.read_text(encoding="utf-8")
    report.total_files_checked += 1
    lines = text.splitlines()
    line_count = len(lines)
    report.skill_line_counts[folder_name] = line_count

    if line_count < MIN_SKILL_LINES:
        report.error(f"{rel_dir}/SKILL.md: too short ({line_count} lines < {MIN_SKILL_LINES})")
    elif line_count > HARD_MAX_LINES:
        report.error(f"{rel_dir}/SKILL.md: exceeds hard line cap ({line_count} > {HARD_MAX_LINES})")
    elif line_count > TARGET_MAX_LINES:
        report.warn(f"{rel_dir}/SKILL.md: above target line budget ({line_count} > {TARGET_MAX_LINES})")

    fm, _body, err = parse_frontmatter(text)
    if err or fm is None:
        report.error(f"{rel_dir}/SKILL.md: {err}")
    else:
        unknown_keys = set(fm.keys()) - ALLOWED_FRONTMATTER_KEYS
        if unknown_keys:
            report.error(f"{rel_dir}/SKILL.md: unsupported frontmatter keys: {sorted(unknown_keys)}")

        name = fm.get("name")
        if not isinstance(name, str) or not name:
            report.error(f"{rel_dir}/SKILL.md: missing or non-string 'name'")
        else:
            if name != folder_name:
                report.error(f"{rel_dir}/SKILL.md: name {name!r} != directory {folder_name!r}")
            if not NAME_PATTERN.match(name) or "--" in name:
                report.error(f"{rel_dir}/SKILL.md: invalid name format {name!r}")
            if name in seen_names:
                report.error(f"{rel_dir}: duplicate skill name {name!r} (also in {seen_names[name]})")
            else:
                seen_names[name] = rel_dir

        desc = fm.get("description")
        if not isinstance(desc, str) or not desc.strip():
            report.error(f"{rel_dir}/SKILL.md: missing or empty 'description'")
        else:
            if len(desc) > 1024:
                report.error(f"{rel_dir}/SKILL.md: description exceeds 1024 chars ({len(desc)})")
            if len(desc) < 50:
                report.warn(f"{rel_dir}/SKILL.md: description may be too brief ({len(desc)} chars)")

        compat = fm.get("compatibility")
        if compat is not None and (not isinstance(compat, str) or len(compat) > 500):
            report.error(f"{rel_dir}/SKILL.md: compatibility must be string <= 500 chars")

    check_placeholders(skill_md, text, report, root)
    check_markdown_links(skill_md, text, report, root)

    # Check references/ and examples/ non-empty and referenced
    refs_dir = skill_dir / "references"
    if not refs_dir.exists() or not any(refs_dir.glob("*.md")):
        report.error(f"{rel_dir}: missing references/*.md")
    else:
        for ref_file in sorted(refs_dir.glob("*.md")):
            ref_text = ref_file.read_text(encoding="utf-8")
            report.total_files_checked += 1
            if len(ref_text.strip()) < 200:
                report.error(f"{ref_file.relative_to(root)}: reference file appears empty/stub")
            check_placeholders(ref_file, ref_text, report, root)
            check_markdown_links(ref_file, ref_text, report, root)
            if ref_file.name not in text:
                report.warn(f"{rel_dir}/SKILL.md: does not explicitly mention references/{ref_file.name}")

    examples_dir = skill_dir / "examples"
    if not examples_dir.exists() or not any(examples_dir.glob("*.md")):
        report.error(f"{rel_dir}: missing examples/*.md")
    else:
        for ex_file in sorted(examples_dir.glob("*.md")):
            ex_text = ex_file.read_text(encoding="utf-8")
            report.total_files_checked += 1
            if len(ex_text.strip()) < 200:
                report.error(f"{ex_file.relative_to(root)}: example file appears empty/stub")
            check_placeholders(ex_file, ex_text, report, root)
            check_markdown_links(ex_file, ex_text, report, root)
            if ex_file.name not in text:
                report.warn(f"{rel_dir}/SKILL.md: does not explicitly mention examples/{ex_file.name}")

    scripts_dir = skill_dir / "scripts"
    if scripts_dir.exists():
        py_files = list(scripts_dir.glob("*.py"))
        if not py_files:
            report.error(f"{rel_dir}/scripts: empty scripts directory")
        for py_file in py_files:
            report.total_files_checked += 1
            validate_python_script(py_file, report, root)

    # Check empty subdirectories anywhere inside skill_dir
    for sub in skill_dir.iterdir():
        if sub.is_dir() and not any(sub.iterdir()):
            report.error(f"{sub.relative_to(root)}: empty directory")

    validate_evals_json(skill_dir / "evals" / "evals.json", folder_name, report, root)


def validate_library(root: Path) -> ValidationReport:
    report = ValidationReport()

    for rel_file in ROOT_REQUIRED_FILES:
        fpath = root / rel_file
        if not fpath.exists():
            report.error(f"Missing required root file: {rel_file}")
        elif fpath.suffix == ".md":
            txt = fpath.read_text(encoding="utf-8")
            report.total_files_checked += 1
            check_placeholders(fpath, txt, report, root)
            check_markdown_links(fpath, txt, report, root)
        elif fpath.suffix == ".py":
            report.total_files_checked += 1
            validate_python_script(fpath, report, root)

    seen_names: dict[str, Path] = {}
    all_expected: set[str] = set()

    for cat in SKILL_CATEGORIES:
        cat_dir = root / cat
        if not cat_dir.is_dir():
            report.error(f"Missing category directory: {cat}/")
            continue

        expected_set = set(EXPECTED_SKILLS[cat])
        all_expected.update(expected_set)
        actual_dirs = sorted(p for p in cat_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
        actual_set = {p.name for p in actual_dirs}

        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        for m in missing:
            report.error(f"{cat}/{m}: missing expected skill directory")
        for e in extra:
            report.warn(f"{cat}/{e}: unexpected extra skill directory")

        for sdir in actual_dirs:
            validate_skill_dir(sdir, seen_names, report, root)

    validate_cross_skill_evals(root / "evals" / "cross_skill_evals.json", all_expected, report, root)
    return report


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    report = validate_library(root)

    print("=" * 72)
    print(f"Skill Library Validation Report: {root}")
    print("=" * 72)
    print(f"Skills checked:     {len(report.skill_line_counts)} / {sum(len(v) for v in EXPECTED_SKILLS.values())}")
    print(f"Files inspected:    {report.total_files_checked}")
    if report.skill_line_counts:
        counts = list(report.skill_line_counts.values())
        print(
            f"SKILL.md line stats: min={min(counts)}, median={sorted(counts)[len(counts)//2]}, "
            f"max={max(counts)} (target <= {TARGET_MAX_LINES}, hard cap <= {HARD_MAX_LINES})"
        )
    print(f"Errors:             {len(report.errors)}")
    print(f"Warnings:           {len(report.warnings)}")

    if report.warnings:
        print("\nWARNINGS:")
        for w in report.warnings:
            print(f"  [WARN]  {w}")

    if report.errors:
        print("\nERRORS:")
        for e in report.errors:
            print(f"  [ERROR] {e}")
        print("\nRESULT: FAILED")
        return 1

    print("\nRESULT: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
