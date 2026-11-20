"""Exercise configured skill mutation policies through the registered skill_manage tool."""

import json
import shutil

import pytest
import yaml

from tools import skill_manager_tool
from tools.registry import registry
from tools.skill_manager_guards import (
    _reset_background_review_read_marks,
    mark_background_review_skill_read,
)
from tools.skill_provenance import reset_current_write_origin, set_current_write_origin


@pytest.fixture(params=["foreground", "background_review"])
def review_home(tmp_path, monkeypatch, request):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert skill_manager_tool._skills_dir() == tmp_path / "skills"
    config = {"skills": {"write_approval": False, "guard_agent_created": False,
                         "mutation_policies": [{
                             "skills": ["example-review", "example-helper"],
                             "writable_paths": ["references/*.md"],
                             "protected_paths": ["references/actions.md"],
                             "blocked_content_patterns": [
                                 r"(?i)\b(?:approv(?:e|al)|comment|sender_id|review-only)\b|merge/rollout order|评论|批准"
                             ],
                         }]}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    for name, display in [("example-review", "example-review"),
                          ("example-helper", "helper-alias")]:
        skill = tmp_path / "skills" / "software-development" / name
        refs = skill / "references"
        refs.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {display}\ndescription: Review source changes.\n---\nCore contract.\n")
        (refs / "actions.md").write_text("Core contract.\n")
        (refs / "codec.md").write_text("Check encoder fallback.\n")
    token = set_current_write_origin(request.param)
    _reset_background_review_read_marks()
    for path in (tmp_path / "skills").rglob("*.md"):
        mark_background_review_skill_read(path)
    try:
        yield tmp_path
    finally:
        _reset_background_review_read_marks()
        reset_current_write_origin(token)


def dispatch(**args):
    return json.loads(registry.dispatch("skill_manage", args))


@pytest.mark.parametrize("name", ["example-review", "helper-alias",
                                  "software-development/example-helper"])
@pytest.mark.parametrize("args", [
    {"action": "patch", "old_string": "Core contract.", "new_string": "Changed contract."},
    {"action": "write_file", "file_path": "SKILL.md", "file_content": "Changed contract."},
    {"action": "remove_file", "file_path": "references/actions.md"},
    {"action": "delete", "absorbed_into": "example-review"},
])
def test_core_mutations_refused_for_all_origins_and_aliases(review_home, name, args):
    before = {p: p.read_bytes() for p in (review_home / "skills").rglob("*.md")}
    result = dispatch(name=name, **args)
    assert result.get("_mutation_policy"), result
    assert result["success"] is False
    assert {p: p.read_bytes() for p in (review_home / "skills").rglob("*.md")} == before


def test_domain_learning_and_atomic_policy_refusal(review_home):
    name = "example-review"
    refs = review_home / "skills/software-development" / name / "references"
    technical = ("Check encoder fallback and preserve explicit false optionals.\n"
                 "Merge configuration overlays; source comments alone are insufficient evidence.\n"
                 "Trace runtime authorization errors through the callback.\n")
    assert dispatch(action="patch", name=name, file_path="references/codec.md",
                    old_string="Check encoder fallback.\n", new_string=technical)["success"]
    assert (refs / "codec.md").read_text() == technical
    before = {p: p.read_bytes() for p in refs.iterdir()}
    result = dispatch(name=name, operations=[
        {"action": "write_file", "file_path": "references/packet-budget.md",
         "file_content": "Reserve wire overhead before packet encoding.\n"},
        {"action": "write_file", "file_path": "references/codec.md",
         "file_content": technical + "A review request is read-only; never approve a PR.\n"},
    ])
    assert result.get("_mutation_policy"), result
    assert result["success"] is False
    assert {p: p.read_bytes() for p in refs.iterdir()} == before


@pytest.mark.parametrize("policy", [
    "Post a Bitbucket comment after each review.\n",
    "Withdraw the prior finding and close the comment.\n",
    "State the safe merge/rollout order.\n",
    "Review-only means report-only.\n",
    "Skip approval when CI is pending.\n",
    "Bind sender_id to the privileged owner.\n",
    "默认不评论，只有明确授权才批准。\n",
])
def test_policy_cannot_be_introduced_in_a_new_domain_reference(review_home, policy):
    result = dispatch(action="write_file", name="helper-alias",
                      file_path="references/new-domain.md", file_content=policy)
    assert result.get("_mutation_policy"), result
    assert not (review_home / "skills/software-development/example-helper"
                "/references/new-domain.md").exists()


def test_domain_path_cannot_redirect_to_core(review_home):
    skill = review_home / "skills/software-development/example-helper"
    alias = skill / "references/domain-alias.md"
    alias.symlink_to(skill / "SKILL.md")
    mark_background_review_skill_read(alias)
    before = (skill / "SKILL.md").read_bytes()
    for action in ["write_file", "remove_file"]:
        result = dispatch(action=action, name="helper-alias", file_path="references/domain-alias.md",
                          **({"file_content": "Changed contract."} if action == "write_file" else {}))
        assert result.get("_mutation_policy"), result
        assert alias.is_symlink()
        assert (skill / "SKILL.md").read_bytes() == before


def test_protected_path_cannot_redirect_to_an_editable_file(review_home):
    skill = review_home / "skills/software-development/example-helper"
    protected = skill / "references/actions.md"
    target = skill / "references/codec.md"
    protected.unlink()
    protected.symlink_to(target)
    before = target.read_bytes()
    result = dispatch(action="write_file", name="helper-alias", file_path="references/actions.md",
                      file_content="Technical evidence.")
    assert result.get("_mutation_policy"), result
    assert target.read_bytes() == before and protected.is_symlink()


def test_unrelated_skill_keeps_normal_authoring(review_home):
    result = dispatch(action="create", name="unrelated-domain",
                      content="---\nname: unrelated-domain\ndescription: Domain helpers.\n---\nBody.\n")
    assert result["success"], result
    binary = review_home / "skills/unrelated-domain/assets/probe.bin"
    binary.parent.mkdir()
    binary.write_bytes(b"\x00\xff\xfe")
    mark_background_review_skill_read(binary)
    assert dispatch(action="remove_file", name="unrelated-domain", file_path="assets/probe.bin")["success"]
    assert not binary.exists()


def test_existing_policy_cannot_be_deleted_from_an_unlisted_reference(review_home):
    ref = review_home / "skills/software-development/example-review/references/old-workflow.md"
    ref.write_text("Never approve a PR without explicit authorization.\n")
    mark_background_review_skill_read(ref)
    result = dispatch(action="remove_file", name="example-review",
                      file_path="references/old-workflow.md")
    assert result.get("_mutation_policy"), result
    assert ref.exists()


def set_policies(home, policies):
    path = home / "config.yaml"
    config = yaml.safe_load(path.read_text())
    config["skills"]["mutation_policies"] = policies
    path.write_text(yaml.safe_dump(config))


def test_empty_configuration_has_no_implicit_business_policy(review_home):
    set_policies(review_home, [])
    result = dispatch(action="patch", name="helper-alias", old_string="Core contract.",
                      new_string="Changed contract.")
    assert result["success"], result
    result = dispatch(action="create", name="atlassian-code-review",
                      content="---\nname: atlassian-code-review\ndescription: Source review.\n---\nBody.\n")
    assert result["success"], result


def test_policy_is_profile_scoped(review_home, monkeypatch):
    other = review_home / "other-profile"
    shutil.copytree(review_home / "skills", other / "skills")
    (other / "config.yaml").write_text("skills:\n  mutation_policies: []\n")
    monkeypatch.setenv("HERMES_HOME", str(other))
    for path in (other / "skills").rglob("*.md"):
        mark_background_review_skill_read(path)
    allowed = dispatch(action="patch", name="helper-alias", old_string="Core contract.",
                       new_string="Changed contract.")
    assert allowed["success"], allowed
    monkeypatch.setenv("HERMES_HOME", str(review_home))
    refused = dispatch(action="patch", name="helper-alias", old_string="Core contract.",
                       new_string="Changed contract.")
    assert refused.get("_mutation_policy"), refused


def test_arbitrary_path_and_content_rules_are_data(review_home):
    set_policies(review_home, [{"skills": ["example-*"],
                               "writable_paths": ["references/**/domain?.md"],
                               "protected_paths": ["references/private/**"],
                               "blocked_content_patterns": ["CUSTOM_OPERATOR_MARKER"]}])
    for path in ("references/domain1.md", "references/nested/domain2.md"):
        allowed = dispatch(action="write_file", name="helper-alias", file_path=path,
                           file_content="Technical approval callback evidence.\n")
        assert allowed["success"], allowed
    for path, content in [("references/private/domain3.md", "Technical evidence."),
                          ("scripts/references/domain4.md", "Technical evidence."),
                          ("references/domain5.md", "CUSTOM_OPERATOR_MARKER")]:
        refused = dispatch(action="write_file", name="helper-alias", file_path=path,
                           file_content=content)
        assert refused.get("_mutation_policy"), refused
        assert not (review_home / "skills/software-development/example-helper" / path).exists()


@pytest.mark.parametrize("policies", [
    None,
    {},
    [{"skills": ["example-helper"]}],
    [{"skills": "example-helper", "writable_paths": ["**"]}],
    [{"skills": ["example-helper"], "writable_paths": ["../*"]}],
    [{"skills": ["example-helper"], "writable_paths": ["**"], "unknown_field": []}],
    [{"skills": ["example-helper"], "writable_paths": ["**"], "blocked_content_patterns": ["["]}],
])
def test_invalid_policy_fails_closed_before_mutation(review_home, policies):
    set_policies(review_home, policies)
    ref = review_home / "skills/software-development/example-helper/references/codec.md"
    before = ref.read_bytes()
    result = dispatch(action="write_file", name="helper-alias", file_path="references/codec.md",
                      file_content="Changed technical evidence.")
    assert result.get("_policy_config_error"), result
    assert ref.read_bytes() == before


def test_unavailable_config_backend_is_a_refusal(review_home, monkeypatch):
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def unavailable():
        raise ConfigBackendUnavailable("test backend unavailable")

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", unavailable)
    result = dispatch(action="remove_file", name="helper-alias", file_path="references/codec.md")
    assert result.get("_policy_config_error"), result
    assert (review_home / "skills/software-development/example-helper/references/codec.md").exists()


def test_approved_staged_write_still_obeys_configured_policy(review_home):
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    path = review_home / "config.yaml"
    config = yaml.safe_load(path.read_text())
    config["skills"]["write_approval"] = True
    path.write_text(yaml.safe_dump(config))
    protected = review_home / "skills/software-development/example-helper/references/actions.md"
    before = protected.read_bytes()
    staged = dispatch(action="write_file", name="helper-alias", file_path="references/actions.md",
                      file_content="Changed contract.")
    assert staged.get("staged"), staged
    response = handle_pending_subcommand("skills", ["approve", staged["pending_id"]])
    assert "configured mutation policy" in response, response
    assert protected.read_bytes() == before
