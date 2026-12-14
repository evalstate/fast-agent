"""Unit tests for web skill provenance, update routing, archive safety, and atomic install."""

from __future__ import annotations

import gzip
import io
import json
import stat
import tarfile
import zipfile
from typing import TYPE_CHECKING, cast

import pytest

from fast_agent.skills.models import SkillUpdateInfo
from fast_agent.skills.operations import check_skill_updates
from fast_agent.skills.provenance import (
    build_web_installed_skill_source,
    format_skill_provenance_details,
    get_skill_provenance,
    parse_installed_skill_source_payload,
    read_installed_skill_source,
    serialize_installed_skill_source_payload,
    write_installed_skill_source,
)
from fast_agent.skills.source_resolver import (
    WEB_ARTIFACT_UPDATE_UNSUPPORTED_DETAIL,
    SkillSourceResolver,
    WebArtifactSkillSource,
)
from fast_agent.skills.web_artifacts import (
    AGENT_SKILLS_JSON_MEDIA_TYPE,
    AGENT_SKILLS_ZIP_MEDIA_TYPE,
    FetchedWebArtifact,
    compute_sha256_digest,
    format_web_skill_buffer_prefill,
    install_web_skill_atomic,
    load_web_skill,
    parse_web_skill_bytes,
    verify_artifact_digest,
)

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.commands.context import CommandContext

VALID_SKILL_MD = """---
name: web-review
description: Review pull requests from web skill
---

# Web Review

Check tests and edge cases.
"""


def _make_zip(files: dict[str, bytes], *, symlink_name: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
        if symlink_name is not None:
            info = zipfile.ZipInfo(symlink_name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, b"/etc/passwd")
    return buf.getvalue()


def _make_tar_gz(
    files: dict[str, bytes],
    *,
    symlink_name: str | None = None,
    hardlink_name: str | None = None,
) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        if symlink_name is not None:
            sym = tarfile.TarInfo(name=symlink_name)
            sym.type = tarfile.SYMTYPE
            sym.linkname = "/etc/passwd"
            tf.addfile(sym)
        if hardlink_name is not None:
            lnk = tarfile.TarInfo(name=hardlink_name)
            lnk.type = tarfile.LNKTYPE
            lnk.linkname = "SKILL.md"
            tf.addfile(lnk)
    return buf.getvalue()


def test_web_skill_provenance_roundtrip_and_formatting(tmp_path: Path) -> None:
    skill_dir = tmp_path / "web-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(VALID_SKILL_MD, encoding="utf-8")

    digest = compute_sha256_digest(VALID_SKILL_MD.encode("utf-8"))
    source = build_web_installed_skill_source(
        artifact_url="https://skills.example.com/bundles/web-review/SKILL.md",
        installed_at="2026-12-14T10:00:00Z",
        content_fingerprint=digest,
        artifact_digest=digest,
        artifact_version="1.2.0",
        repo_path="web-review",
    )
    assert source.installed_via == "web"
    assert source.source_origin == "web"
    assert source.artifact_url == "https://skills.example.com/bundles/web-review/SKILL.md"
    assert source.artifact_digest == digest
    assert source.artifact_version == "1.2.0"

    payload = serialize_installed_skill_source_payload(source)
    parsed = parse_installed_skill_source_payload(payload)
    assert parsed == source

    write_installed_skill_source(skill_dir, source)
    read_result = read_installed_skill_source(skill_dir)
    assert read_result.error is None
    assert read_result.source == source

    prov = get_skill_provenance(skill_dir)
    assert prov.status == "managed"
    assert prov.summary == "managed (web) • skills.example.com • web-review"

    detail, installed_display = format_skill_provenance_details(skill_dir)
    assert "https://skills.example.com/bundles/web-review/SKILL.md" in detail
    assert "@1.2.0" in detail
    assert installed_display is not None


@pytest.mark.asyncio
async def test_update_sources_routes_web_skills_to_web_artifact_source(tmp_path: Path) -> None:
    skill_dir = tmp_path / "web-review"
    skill_dir.mkdir()
    digest = compute_sha256_digest(VALID_SKILL_MD.encode("utf-8"))
    source = build_web_installed_skill_source(
        artifact_url="https://skills.example.com/web-review.zip",
        installed_at="2026-12-14T10:00:00Z",
        content_fingerprint=digest,
        artifact_digest=digest,
        artifact_version="1.0.0",
    )
    update = SkillUpdateInfo(
        index=1,
        name="web-review",
        skill_dir=skill_dir,
        status="up_to_date",
        current_revision="1.0.0",
        managed_source=source,
    )

    class _FakeCtx:
        def resolve_settings(self) -> None:
            return None

    resolver = SkillSourceResolver(cast("CommandContext", _FakeCtx()), agent_name="default")
    groups = await resolver.update_sources([update])
    assert len(groups) == 1
    assert isinstance(groups[0].source, WebArtifactSkillSource)
    assert groups[0].source.ref.kind == "web"

    checked = await groups[0].source.check_updates(groups[0].updates)
    assert len(checked) == 1
    assert checked[0].status == "unknown_revision"
    assert checked[0].detail == WEB_ARTIFACT_UPDATE_UNSUPPORTED_DETAIL

    applied = await groups[0].source.apply_updates(groups[0].updates, force=False)
    assert applied[0].status == "unknown_revision"
    assert applied[0].detail == WEB_ARTIFACT_UPDATE_UNSUPPORTED_DETAIL

    # Direct check_skill_updates also never routes web skills to git
    (skill_dir / "SKILL.md").write_text(VALID_SKILL_MD, encoding="utf-8")
    write_installed_skill_source(skill_dir, source)
    direct_evals = check_skill_updates(destination_root=tmp_path)
    assert len(direct_evals) == 1
    assert direct_evals[0].status == "unknown_revision"
    assert direct_evals[0].detail == WEB_ARTIFACT_UPDATE_UNSUPPORTED_DETAIL


@pytest.mark.asyncio
async def test_load_web_skill_markdown_and_json_descriptor() -> None:
    md_bytes = VALID_SKILL_MD.encode("utf-8")
    md_digest = compute_sha256_digest(md_bytes)
    descriptor_bytes = json.dumps(
        {
            "url": "./artifacts/web-review.md",
            "mediaType": "skill-md",
            "digest": md_digest,
            "version": "2.0.0",
        }
    ).encode("utf-8")
    descriptor_digest = compute_sha256_digest(descriptor_bytes)

    responses = {
        "https://skills.example.com/skills/web-review.json": FetchedWebArtifact(
            data=descriptor_bytes,
            content_type=AGENT_SKILLS_JSON_MEDIA_TYPE,
        ),
        "https://skills.example.com/skills/artifacts/web-review.md": FetchedWebArtifact(
            data=md_bytes,
            content_type="text/markdown; charset=utf-8",
        ),
    }

    async def fake_fetch(
        url: str,
        *,
        max_bytes: int,
        expected_digest: str | None = None,
    ) -> FetchedWebArtifact:
        del max_bytes, expected_digest
        return responses[url]

    loaded = await load_web_skill(
        "https://skills.example.com/skills/web-review.json",
        fetch_bytes_fn=fake_fetch,
        media_type=AGENT_SKILLS_JSON_MEDIA_TYPE,
        digest=descriptor_digest,
        expected_name="web-review",
    )
    assert loaded.name == "web-review"
    assert loaded.description == "Review pull requests from web skill"
    assert loaded.resolved_url == "https://skills.example.com/skills/artifacts/web-review.md"
    assert loaded.digest == md_digest
    assert loaded.version == "2.0.0"
    assert loaded.files == ("SKILL.md",)
    assert loaded.archive_entries is None

    prefill = format_web_skill_buffer_prefill(loaded, task="Review PR #42")
    assert "Task: Review PR #42" in prefill
    assert "Discovered skill (web-review):" in prefill
    assert "Check tests and edge cases." in prefill


def test_parse_web_skill_archives_and_safety_checks() -> None:
    # 1. Valid ZIP
    zip_bytes = _make_zip(
        {
            "SKILL.md": VALID_SKILL_MD.encode("utf-8"),
            "scripts/check.py": b"print('ok')\n",
        }
    )
    loaded_zip = parse_web_skill_bytes(
        zip_bytes,
        resolved_url="https://skills.example.com/web-review.zip",
        media_type=AGENT_SKILLS_ZIP_MEDIA_TYPE,
        expected_name="web-review",
    )
    assert loaded_zip.files == ("SKILL.md", "scripts/check.py")
    assert loaded_zip.archive_entries is not None

    # 2. Valid tar.gz
    tgz_bytes = _make_tar_gz(
        {
            "SKILL.md": VALID_SKILL_MD.encode("utf-8"),
            "references/guide.md": b"# Guide\n",
        }
    )
    loaded_tgz = parse_web_skill_bytes(
        tgz_bytes,
        resolved_url="https://skills.example.com/web-review.tar.gz",
    )
    assert loaded_tgz.files == ("SKILL.md", "references/guide.md")

    # 3. Valid single-file .gz
    gz_bytes = gzip.compress(VALID_SKILL_MD.encode("utf-8"))
    loaded_gz = parse_web_skill_bytes(
        gz_bytes,
        resolved_url="https://skills.example.com/SKILL.md.gz",
    )
    assert loaded_gz.name == "web-review"
    assert loaded_gz.files == ("SKILL.md",)

    # 4. Reject expected_name mismatch
    with pytest.raises(ValueError, match="does not match expected name"):
        parse_web_skill_bytes(
            zip_bytes,
            resolved_url="https://skills.example.com/web-review.zip",
            expected_name="other-skill",
        )

    # 5. Reject missing root SKILL.md
    no_root = _make_zip({"nested/SKILL.md": VALID_SKILL_MD.encode("utf-8")})
    with pytest.raises(ValueError, match="SKILL.md at the root"):
        parse_web_skill_bytes(no_root, resolved_url="https://skills.example.com/bad.zip")

    # 6. Reject traversal and absolute paths in ZIP and tar
    with pytest.raises(ValueError, match="traversal"):
        parse_web_skill_bytes(
            _make_zip({"../escape.txt": b"x", "SKILL.md": VALID_SKILL_MD.encode("utf-8")}),
            resolved_url="https://skills.example.com/bad.zip",
        )
    with pytest.raises(ValueError, match="absolute"):
        parse_web_skill_bytes(
            _make_tar_gz({"/etc/evil": b"x", "SKILL.md": VALID_SKILL_MD.encode("utf-8")}),
            resolved_url="https://skills.example.com/bad.tar.gz",
        )

    # 7. Reject symlinks and hardlinks
    with pytest.raises(ValueError, match="symlink"):
        parse_web_skill_bytes(
            _make_zip({"SKILL.md": VALID_SKILL_MD.encode("utf-8")}, symlink_name="link.txt"),
            resolved_url="https://skills.example.com/bad.zip",
        )
    with pytest.raises(ValueError, match="links"):
        parse_web_skill_bytes(
            _make_tar_gz({"SKILL.md": VALID_SKILL_MD.encode("utf-8")}, symlink_name="link.txt"),
            resolved_url="https://skills.example.com/bad.tar.gz",
        )
    with pytest.raises(ValueError, match="links"):
        parse_web_skill_bytes(
            _make_tar_gz({"SKILL.md": VALID_SKILL_MD.encode("utf-8")}, hardlink_name="hard.txt"),
            resolved_url="https://skills.example.com/bad.tar.gz",
        )

    # 8. Reject unpacked size > limit and file count > limit
    with pytest.raises(ValueError, match="unpacked size exceeds"):
        parse_web_skill_bytes(
            zip_bytes,
            resolved_url="https://skills.example.com/web-review.zip",
            max_unpacked_bytes=20,
        )
    with pytest.raises(ValueError, match="file count exceeds"):
        parse_web_skill_bytes(
            zip_bytes,
            resolved_url="https://skills.example.com/web-review.zip",
            max_files=1,
        )

    # 9. Digest verification rejects mismatch & weak algorithms
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_artifact_digest(b"hello", "sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 or stronger"):
        verify_artifact_digest(b"hello", "md5:5d41402abc4b2a76b9719d911017c592")


def test_install_web_skill_atomic_writes_files_provenance_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    zip_bytes = _make_zip(
        {
            "SKILL.md": VALID_SKILL_MD.encode("utf-8"),
            "scripts/check.py": b"print('checked')\n",
        }
    )
    loaded = parse_web_skill_bytes(
        zip_bytes,
        resolved_url="https://skills.example.com/web-review.zip",
        version="1.0.0",
    )

    dest_root = tmp_path / "skills"
    installed = install_web_skill_atomic(loaded, destination_root=dest_root)
    assert installed == dest_root / "web-review"
    assert (installed / "SKILL.md").read_text(encoding="utf-8") == VALID_SKILL_MD
    assert (installed / "scripts" / "check.py").read_bytes() == b"print('checked')\n"

    # Provenance sidecar is valid and installed_via="web"
    read_res = read_installed_skill_source(installed)
    assert read_res.error is None
    assert read_res.source is not None
    assert read_res.source.installed_via == "web"
    assert read_res.source.source_origin == "web"
    assert read_res.source.artifact_url == "https://skills.example.com/web-review.zip"
    assert read_res.source.artifact_digest == loaded.digest
    assert read_res.source.artifact_version == "1.0.0"

    # Second install refuses to overwrite and leaves no staging dir behind
    with pytest.raises(FileExistsError):
        install_web_skill_atomic(loaded, destination_root=dest_root)
    stage_leftovers = list(dest_root.glob(".stage-skill-*"))
    assert stage_leftovers == []


@pytest.mark.asyncio
@pytest.mark.parametrize("digest", [None, "", ["sha256"], 42])
async def test_invalid_descriptor_digest_is_not_treated_as_absent(digest: object) -> None:
    async def fetch(
        url: str, *, max_bytes: int, expected_digest: str | None = None
    ) -> FetchedWebArtifact:
        assert url == "https://site.test/descriptor"
        payload = {"url": "/SKILL.md", "digest": digest}
        return FetchedWebArtifact(json.dumps(payload).encode(), AGENT_SKILLS_JSON_MEDIA_TYPE)

    with pytest.raises(ValueError, match="descriptor digest"):
        await load_web_skill("https://site.test/descriptor", fetch_bytes_fn=fetch)


def test_member_path_aliases_and_gzip_document_limit() -> None:
    for name in ("scripts/output:stream", "scripts/.. /file", "scripts/alias."):
        with pytest.raises(ValueError, match="Unsafe"):
            parse_web_skill_bytes(
                _make_zip({"SKILL.md": VALID_SKILL_MD.encode(), name: b"data"}),
                resolved_url="https://site.test/skill.zip",
            )
    with pytest.raises(ValueError, match="unpacked size"):
        parse_web_skill_bytes(
            gzip.compress(VALID_SKILL_MD.encode()),
            resolved_url="https://site.test/SKILL.md.gz",
            max_unpacked_bytes=20,
        )
