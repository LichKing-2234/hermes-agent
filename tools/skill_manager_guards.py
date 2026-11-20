"""Write/delete guards for ``skill_manage``. Every guard returns ``None`` when the
operation may proceed, else a refusal (error dict or message). Origin-owned state
(``_find_skill``, ``_skills_dir``) is reached lazily via ``tools.skill_manager_tool``
so test patches keep working."""

import contextvars as _ctxvars
import difflib
import fnmatch
import logging
import re
import threading
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional

logger = logging.getLogger("tools.skill_manager_tool")


def _policy_string_list(policy: dict, key: str, *, required: bool = False) -> list[str]:
    if required and key not in policy:
        raise ValueError(f"{key} is required")
    value = policy.get(key, [])
    if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
        raise ValueError(f"{key} must be a list of non-empty strings")
    return value


def _validate_mutation_policy(policy: dict) -> dict:
    keys = {"skills", "writable_paths", "protected_paths", "blocked_content_patterns"}
    if not isinstance(policy, dict) or set(policy) - keys:
        raise ValueError("each policy must be a mapping containing only documented policy fields")
    selectors = _policy_string_list(policy, "skills", required=True)
    if not selectors:
        raise ValueError("skills must contain at least one directory-name selector")
    writable = _policy_string_list(policy, "writable_paths", required=True)
    protected = _policy_string_list(policy, "protected_paths")
    for pattern in writable + protected:
        path = PurePosixPath(pattern)
        if path.is_absolute() or ".." in path.parts or "\\" in pattern:
            raise ValueError("path patterns must be relative POSIX paths without '..'")
    content = _policy_string_list(policy, "blocked_content_patterns")
    return {"skills": selectors, "writable_paths": writable, "protected_paths": protected,
            "content_patterns": [re.compile(pattern) for pattern in content]}


def _matching_mutation_policies(skill_dir: Path):
    """Read the active profile on each operation; no built-in skill names or business rules."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_backend import ConfigBackendUnavailable
    try:
        skills = load_config_readonly().get("skills", {})
        if not isinstance(skills, dict):
            raise ValueError("skills must be a mapping")
        configured = skills.get("mutation_policies", [])
        if not isinstance(configured, list):
            raise ValueError("expected a list")
        policies = [_validate_mutation_policy(rule) for rule in configured]
        if not policies:
            return [], None
        canonical = skill_dir.resolve().name
        return [p for p in policies if any(fnmatch.fnmatchcase(canonical, s) for s in p["skills"])], None
    except (OSError, ValueError, TypeError, re.error, ConfigBackendUnavailable) as exc:
        return [], _refusal(
            f"Refusing skill mutation: skills.mutation_policies could not be loaded: {exc}. "
            "Repair the operator configuration before retrying.",
            _mutation_policy=True, _policy_config_error=True)


def _policy_path_matches(relative: str, pattern: str) -> bool:
    """Match anchored path segments; '*' stays within one segment and '**' spans directories."""
    def match(parts, patterns):
        if not patterns:
            return not parts
        if patterns[0] == "**":
            return any(match(parts[i:], patterns[1:]) for i in range(len(parts) + 1))
        return bool(parts and fnmatch.fnmatchcase(parts[0], patterns[0])
                    and match(parts[1:], patterns[1:]))
    return match(PurePosixPath(relative).parts, PurePosixPath(pattern).parts)


def _refusal(message: str, **extra: Any) -> dict[str, Any]:
    return {"success": False, "error": message, **extra}


def _is_background_review() -> bool:
    """True inside the autonomous curator review fork, and on any lookup failure: every guard keyed
    on this is stricter for the fork, so an unknown origin gets the fork's guards."""
    try:
        from tools.skill_provenance import is_background_review
        return bool(is_background_review())
    except Exception:
        logger.warning("write-origin lookup failed; applying background-review guards", exc_info=True)
        return True


def _resolved_str(path: Path) -> str:
    with suppress(Exception):
        return str(path.resolve())
    return str(path)


class _BackgroundReviewReadMarks:
    """Read marks shared by copied tool contexts within one review run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paths: set[str] = set()

    def add(self, path: str) -> None:
        with self._lock:
            self._paths.add(path)

    def contains(self, path: str) -> bool:
        with self._lock:
            return path in self._paths


_background_review_read_paths: _ctxvars.ContextVar[Optional[_BackgroundReviewReadMarks]] = (
    _ctxvars.ContextVar("background_review_read_paths", default=None))


def mark_background_review_skill_read(path: Path) -> None:
    """Record that the active background-review fork has read a skill file. The fork must not
    patch content it only inferred from the transcript: skill_view/read_file call this, and
    the write guards require the mark."""
    if not _is_background_review():
        return
    if (marks := _background_review_read_paths.get()) is None:
        _background_review_read_paths.set(marks := _BackgroundReviewReadMarks())
    marks.add(_resolved_str(path))


def _background_review_has_read(path: Path) -> bool:
    marks = _background_review_read_paths.get()
    return marks is not None and marks.contains(_resolved_str(path))


def _reset_background_review_read_marks() -> None:
    """Start a fresh, isolated read set for the current review context."""
    _background_review_read_paths.set(_BackgroundReviewReadMarks())


def _resolved_roots(skill_path: Path):
    """``(resolved skill_path, [(root, resolved_root), ...])`` over every resolvable skills root."""
    from agent.skill_utils import get_all_skills_dirs
    try:
        resolved = skill_path.resolve()
    except OSError:
        resolved = skill_path
    roots = []
    for root in get_all_skills_dirs():
        with suppress(OSError):
            roots.append((root, root.resolve()))
    return resolved, roots


def _containing_skills_root(skill_path: Path) -> Path:
    """Skills root (local or external_dirs) containing ``skill_path``; local dir if none match."""
    from tools import skill_manager_tool as _smt
    resolved, roots = _resolved_roots(skill_path)
    return next((root for root, r in roots if resolved.is_relative_to(r)), _smt._skills_dir())


def _is_path_redirect(path: Path) -> bool:
    """Symlink or (Windows 3.12+) junction — either lets a poisoned tree redirect rmtree outside."""
    try:
        return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return False


def _validate_delete_target(skill_dir: Path) -> Optional[str]:
    """Last-line guard before rmtree: even a poisoned tree must never delete (1) a path outside
    every known skills root, (2) a skills root itself, (3) a symlink/junction (rmtree follows it).

    ``_find_skill`` already restricts ``skill_dir`` to a real ``SKILL.md`` parent discovered by walking the
    skills roots, so the agent cannot inject an arbitrary path the way Kilo Code's HTTP endpoint could
    (their issue 11227: a built-in-skill sentinel resolved to the server cwd and a recursive delete wiped
    the user's entire working directory). This is the matching defense-in-depth for our agent-facing
    ``skill_manage`` delete path: even if discovery or a poisoned tree hands us a bad directory, never
    recursively delete See #11227.
    """
    if _is_path_redirect(skill_dir):
        return (f"Refusing to delete '{skill_dir}': the skill directory is a "
                f"symlink/junction. Remove the link target manually if intended.")
    try:
        skill_dir.resolve()
    except OSError as exc:
        return f"Refusing to delete '{skill_dir}': could not resolve path ({exc})."
    resolved, roots = _resolved_roots(skill_dir)
    for _root, root in roots:
        if resolved == root:
            return (f"Refusing to delete '{skill_dir}': resolves to the skills root "
                    f"itself, which would remove every installed skill.")
        if resolved.is_relative_to(root):
            return None
    return f"Refusing to delete '{skill_dir}': path does not resolve inside any known skills root."


def _is_pinned(name: str, what: str) -> Optional[bool]:
    """skill_usage pinned flag; None (logged at debug) when the record is unreadable."""
    try:
        from tools import skill_usage
        return bool(skill_usage.get_record(name).get("pinned"))
    except Exception:
        logger.debug("%s lookup failed for %s", what, name, exc_info=True)
        return None


def _pinned_guard(name: str) -> Optional[str]:
    """Refusal message if *name* is pinned or essential, else None. Pin only guards DELETION;
    patches/edits stay allowed. ESSENTIAL_SKILLS are permanently pinned (the system prompt
    references them). Best-effort: an unreadable sidecar lets the delete through."""
    try:
        from agent.skill_utils import ESSENTIAL_SKILLS
        if name in ESSENTIAL_SKILLS:
            return (
                f"Skill '{name}' is essential to Hermes (the agent's own "
                f"operating manual referenced by the system prompt) and "
                f"cannot be deleted. Patches and edits are still allowed.")
    except Exception:
        logger.debug("essential-guard lookup failed for %s", name, exc_info=True)
    if _is_pinned(name, "pinned-guard"):
        return (
            f"Skill '{name}' is pinned and cannot be deleted by skill_manage. Ask the user to "
            f"run `hermes curator unpin {name}` if they want to delete it. Patches and edits "
            f"are allowed on pinned skills; only deletion is blocked.")
    return None


def _background_review_delete_guard(name: str, skill_dir: Path) -> Optional[dict[str, Any]]:
    """Refuse autonomous deletes of anything but curator-owned sediment. Content writes are not
    gated by ownership: the review fork exists to improve every skill it learns from, and every
    write is ledgered and reversible, while an archive removes a skill the user relies on."""
    if not _is_background_review():
        return None
    refuse = "Refusing background curator delete for"
    if _is_pinned(name, "pinned skill guard"):
        return _refusal(
            f"{refuse} pinned skill '{name}': pinned skills "
            f"are off-limits to autonomous maintenance. Ask the user to run `hermes curator "
            f"unpin {name}` if they want it changed.")
    try:
        from agent.skill_utils import is_external_skill_path
        if is_external_skill_path(skill_dir):
            return _refusal(
                f"{refuse} skill '{name}': the skill lives in skills.external_dirs, which are "
                f"externally owned and read-only to autonomous curation.")
    except Exception:
        logger.debug("external skill guard lookup failed for %s", name, exc_info=True)
    try:
        from tools import skill_usage
        for predicate, label in (
            (skill_usage.is_protected_builtin, "protected built-in"),
            (skill_usage.is_hub_installed, "hub-installed"),
            (skill_usage.is_bundled, "bundled")):
            if predicate(name):
                return _refusal(f"{refuse} {label} skill '{name}'.")
        # Not curator-managed (no `created_by: "agent"`) => user-owned, never archived
        # autonomously. A MISSING record and `created_by: null` must resolve identically:
        # keying on presence let the guard's own bookkeeping flip the verdict (#67140).
        usage_rec = skill_usage.load_usage().get(name)
        if not skill_usage._is_curator_managed_record(usage_rec):
            _detail = (f"created_by={usage_rec.get('created_by')!r}" if isinstance(usage_rec, dict)
                       else "no usage record")
            return _refusal(
                f"{refuse} skill '{name}': the skill is not "
                f"curator-managed ({_detail}). Only curator-managed skills may be archived "
                f"autonomously. Run `hermes curator adopt {name}` to opt it in.")
    except Exception:
        logger.warning("owned skill guard lookup failed for %s", name, exc_info=True)
        return _refusal(
            f"{refuse} skill '{name}': agent ownership could not "
            f"be verified because the provenance record is unavailable or unreadable.")
    return None


def _background_review_read_before_write_guard(
    name: str, target: Path, action: str, file_label: str) -> Optional[dict[str, Any]]:
    """Require review forks to load the exact target before mutating it."""
    if not _is_background_review() or _background_review_has_read(target):
        return None
    return _refusal(
        f"Refusing background curator {action} for skill '{name}': the current {file_label} "
        f"content has not been loaded in this review turn. Call skill_view(name) for SKILL.md, or "
        f"skill_view(name, file_path=...) for a supporting file, then retry the write using the "
        f"content just returned.",
        _read_before_write_required=True)


def _locked_guard(name: str, action: str) -> Optional[dict[str, Any]]:
    """Refuse every mutating ``skill_manage`` action on a skill the user locked (``hermes curator
    lock`` / the Desktop lock switch), whoever asks: foreground turns, the background review and the
    curator pass alike. ``create`` is exempt (the collision check already refuses a name that resolves
    anywhere). An unreadable sidecar fails CLOSED for the autonomous passes (silently relaxing a
    lock is the failure this exists to prevent) and open for normal turns, so one corrupt file does
    not freeze every skill edit. Keyed by directory name, so the bare, ``cat/name`` and
    frontmatter-name forms all resolve to the same record."""
    if action == "create" or not name:
        return None
    try:
        from tools import skill_manager_tool as _smt
        from tools import skill_usage
        candidates = {name, Path(name).name}
        if existing := _smt._find_skill(name):
            candidates.add(existing["path"].name)
        locked = next((c for c in candidates if skill_usage.is_locked(c)), None)
    except Exception:
        logger.warning("locked skill guard lookup failed for %s", name, exc_info=True)
        if not _is_background_review():
            return None  # a corrupt sidecar must not freeze every skill edit in normal turns
        return _refusal(
            f"Refusing {action} for skill '{name}': its lock state could not be verified because the "
            f"skills/.usage.json sidecar is unreadable. Leave the skill alone and tell the user; they "
            f"can repair the sidecar or move it aside.", _locked=True)
    if locked:
        from tools.skill_lock import skill_refusal
        return _refusal(f"Refusing {action}: {skill_refusal(locked)}", _locked=True)
    return None

def _background_review_preflight(action: str, name: str) -> Optional[dict[str, Any]]:
    """Apply locks, configured package protection, and autonomous ownership guards to singles/batches."""
    from tools import skill_manager_tool as _smt
    if name_error := _smt._validate_name(name if action == "create" or not name else Path(name).name):
        return _refusal(name_error)
    # Validate before discovery/lock helpers read the backend: an unavailable managed config
    # raises SystemExit, and must become a tool refusal rather than terminate the agent.
    _, error = _matching_mutation_policies(Path(name or "."))
    if error:
        return error
    if (locked := _locked_guard(name, action)) is not None:
        return locked
    existing = _smt._find_skill(name)
    skill_dir = existing["path"] if existing else Path(name or ".")
    policies, error = _matching_mutation_policies(skill_dir)
    if error:
        return error
    if policies and action in {"create", "delete"}:
        return _refusal(
            f"Refusing {action} of skill '{name}': its configured mutation policy protects the package. "
            "Use operator maintenance outside skill_manage for package changes.", _mutation_policy=True)
    if action == "delete" and existing:
        return _background_review_delete_guard(name, skill_dir)
    return None


def _skill_mutation_path_guard(name: str, skill_dir: Path, target: Path, action: str) -> Optional[dict[str, Any]]:
    """Apply configured path rules to both the requested spelling and its resolved symlink target."""
    policies, error = _matching_mutation_policies(skill_dir)
    if error or not policies:
        return error
    try:
        relatives = {target.relative_to(skill_dir).as_posix(),
                     target.resolve().relative_to(skill_dir.resolve()).as_posix()}
    except ValueError:
        return _refusal(f"Refusing {action}: target is outside skill '{name}'.", _mutation_policy=True)
    for policy in policies:
        for relative in relatives:
            writable = any(_policy_path_matches(relative, p) for p in policy["writable_paths"])
            protected = any(_policy_path_matches(relative, p) for p in policy["protected_paths"])
            if not writable or protected:
                return _refusal(
                    f"Refusing {action} of '{relative}' in skill '{name}': configured mutation policy "
                    "protects this path. Use operator maintenance outside skill_manage to change it.",
                    _mutation_policy=True)
    return None


def _skill_mutation_content_guard(skill_dir: Path, original: str | Path, content: str) -> Optional[dict[str, Any]]:
    """Apply optional operator regexes to changed lines, including removed text."""
    policies, error = _matching_mutation_policies(skill_dir)
    if error:
        return error
    patterns = [pattern for policy in policies for pattern in policy["content_patterns"]]
    if not patterns:
        return None
    if isinstance(original, Path):
        original = original.read_text(encoding="utf-8-sig")
    changed = "\n".join(line[2:] for line in difflib.ndiff(original.splitlines(), content.splitlines())
                        if line.startswith(("+ ", "- ")))
    if any(pattern.search(changed) for pattern in patterns):
        return _refusal(
            "Refusing skill mutation: changed content matches a configured blocked_content_patterns rule. "
            "Use operator maintenance outside skill_manage to change protected instructions.",
            _mutation_policy=True)
    return None


def _curator_consolidation_delete_guard(
    name: str, absorbed_into: Optional[str]) -> Optional[dict[str, Any]]:
    """Fail closed on unverified deletes during the curator consolidation pass. The fork's only
    legitimate delete is a consolidation declared via ``absorbed_into=<umbrella>`` (existence
    validated in ``_delete_skill``); the deterministic inactivity prune never calls skill_manage,
    so a bare delete here can only be the LLM pass pruning without evidence.

    A delete with no forwarding target — ``absorbed_into`` omitted (``None``) or empty (``""``) — is the
    fail-open behavior reported in #29912: the consolidation pass archived whole clusters of active skills
    with zero verified consolidations (``consolidated_this_run == 0``), leaving active automations pointing
    at names that no longer resolve. Refuse it; keep the skill active.
    """
    if not _is_background_review() or (isinstance(absorbed_into, str) and absorbed_into.strip()):
        return None
    return _refusal(
        f"Refusing background curator delete of skill '{name}': the consolidation pass may only "
        f"archive a skill it has absorbed into an umbrella. Pass absorbed_into=<umbrella> (the "
        f"umbrella must already exist) to record a verified consolidation. Pruning a skill with no "
        f"forwarding target is not permitted here — the deterministic inactivity prune handles "
        f"staleness archival separately. Keeping '{name}' active.",
        _fail_closed=True)
