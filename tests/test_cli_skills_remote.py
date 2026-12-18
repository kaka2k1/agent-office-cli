"""Tests for global ~/.agents & ~/.claude skill discovery and remote skill installation (v0.2.3)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from orchestrator.cli_skills import (
    discover_skills,
    install_skill_from_source,
    load_skill,
    remove_installed_skill,
    resolve_skill_source_urls,
)


def _write_skill(root: Path, folder: str, content: str) -> Path:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    p = d / "SKILL.md"
    p.write_text(content, encoding="utf-8")
    return p


def test_discover_global_agents_and_claude_skills_with_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))

    _write_skill(
        home / ".claude" / "skills",
        "only-claude",
        "---\nname: only-claude\ndescription: Global claude skill\n---\nclaude global body\n",
    )
    _write_skill(
        home / ".agents" / "skills",
        "only-agents",
        "---\nname: only-agents\ndescription: Global agents skill\n---\nagents global body\n",
    )
    _write_skill(
        home / ".claude" / "skills",
        "prio",
        "---\nname: prio\ndescription: From global claude\n---\nlow\n",
    )
    _write_skill(
        home / ".agents" / "skills",
        "prio",
        "---\nname: prio\ndescription: From global agents\n---\nmid\n",
    )
    _write_skill(
        home / ".config" / "agent_office" / "skills",
        "prio",
        "---\nname: prio\ndescription: From agent_office config\n---\nhigh\n",
    )

    skills = discover_skills(repo)
    by_name = {s.name: s for s in skills}
    assert set(by_name.keys()) == {"only-agents", "only-claude", "prio"}
    assert by_name["prio"].description == "From agent_office config"
    assert load_skill(skills, "only-agents").strip() == "agents global body"
    assert load_skill(skills, "only-claude").strip() == "claude global body"


def test_resolve_skill_source_urls_formats() -> None:
    assert resolve_skill_source_urls("https://example.com/raw/SKILL.md") == [
        "https://example.com/raw/SKILL.md"
    ]
    assert resolve_skill_source_urls(
        "https://github.com/acme/skills/blob/main/uav/SKILL.md"
    ) == ["https://raw.githubusercontent.com/acme/skills/main/uav/SKILL.md"]
    assert resolve_skill_source_urls(
        "https://github.com/acme/skills/tree/main/uav"
    ) == ["https://raw.githubusercontent.com/acme/skills/main/uav/SKILL.md"]
    assert resolve_skill_source_urls("acme/my-skill") == [
        "https://raw.githubusercontent.com/acme/my-skill/main/SKILL.md",
        "https://raw.githubusercontent.com/acme/my-skill/master/SKILL.md",
    ]
    at_urls = resolve_skill_source_urls("acme/pack@esp32-debug")
    assert "https://raw.githubusercontent.com/acme/pack/main/skills/esp32-debug/SKILL.md" in at_urls
    assert "https://raw.githubusercontent.com/acme/pack/main/.agents/skills/esp32-debug/SKILL.md" in at_urls

    with pytest.raises(ValueError, match="https://"):
        resolve_skill_source_urls("http://example.com/SKILL.md")
    with pytest.raises(ValueError, match="https://"):
        resolve_skill_source_urls("file:///etc/passwd")


def test_install_and_remove_remote_skill_repo_and_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))

    sample_md = "---\nname: esp32-ota\ndescription: Safe OTA updates for ESP32\n---\n# ESP32 OTA\nVerify SHA256.\n"

    def fake_fetch(url: str) -> str:
        if url.endswith("/skills/esp32-ota/SKILL.md"):
            return sample_md
        raise OSError("404")

    res = install_skill_from_source(repo, "acme/iot-pack@esp32-ota", fetcher=fake_fetch)
    assert res["ok"] is True
    assert res["name"] == "esp32-ota"
    assert res["scope"] == "repo"
    assert Path(res["path"]).is_file()

    # Immediately discoverable and loadable
    skills = discover_skills(repo)
    assert [s.name for s in skills] == ["esp32-ota"]
    assert "Verify SHA256." in load_skill(skills, "esp32-ota")

    # Remove repo skill
    rm = remove_installed_skill(repo, "esp32-ota")
    assert rm["ok"] is True
    assert discover_skills(repo) == []

    # Global install
    gres = install_skill_from_source(
        repo, "https://example.com/skills/esp32-ota/SKILL.md", global_install=True, fetcher=fake_fetch
    )
    assert gres["ok"] is True
    assert gres["scope"] == "global"
    assert (home / ".config" / "agent_office" / "skills" / "esp32-ota" / "SKILL.md").is_file()
    assert [s.name for s in discover_skills(repo)] == ["esp32-ota"]

    grm = remove_installed_skill(repo, "esp32-ota", global_install=True)
    assert grm["ok"] is True
    assert discover_skills(repo) == []


def test_install_skill_rejects_bad_frontmatter_and_ssrf_and_sanitizes_name(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    # Missing frontmatter
    bad = install_skill_from_source(
        repo, "https://example.com/SKILL.md", fetcher=lambda _u: "# Just markdown, no frontmatter"
    )
    assert bad["ok"] is False
    assert "frontmatter" in bad["error"].lower()

    # SSRF blocked
    with pytest.raises(ValueError, match="SSRF"):
        install_skill_from_source(
            repo,
            "https://127.0.0.1/SKILL.md",
            fetcher=lambda _u: "---\nname: x\ndescription: y\n---\nbody",
            ssrf_checker=lambda u: "127.0.0.1" in u,
        )

    # Path traversal in skill frontmatter name is sanitized within .agents/skills
    trav = install_skill_from_source(
        repo,
        "https://example.com/SKILL.md",
        fetcher=lambda _u: "---\nname: ../../evil-skill\ndescription: Tricky name\n---\nbody\n",
    )
    assert trav["ok"] is True
    installed = Path(trav["path"]).resolve()
    assert installed.is_relative_to((repo / ".agents" / "skills").resolve())


def test_slash_skills_show_and_remove_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import agent_office_cli

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _write_skill(
        repo / ".agents" / "skills",
        "demo",
        "---\nname: demo\ndescription: Demo skill\n---\nFollow step 1.\n",
    )
    ns = argparse.Namespace(repo=str(repo), mode="low", permission_mode="", sandbox="bwrap", model_effort="auto", sub_agent_effort="auto")

    handled, task = agent_office_cli._apply_slash_workflow(ns, "/skills show demo")
    assert handled is True and task is None
    assert "Follow step 1." in capsys.readouterr().out

    handled, task = agent_office_cli._apply_slash_workflow(ns, "/skills remove demo")
    assert handled is True and task is None
    assert "Đã xóa `demo`" in capsys.readouterr().out
    assert discover_skills(repo) == []
