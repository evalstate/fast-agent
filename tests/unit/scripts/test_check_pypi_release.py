import io
import json

import pytest

from scripts import check_pypi_release


@pytest.fixture
def registry(monkeypatch):
    releases = {}

    def lookup(url, *, timeout):
        package = url.split("/")[-2]
        return io.StringIO(json.dumps({"releases": releases.get(package, {})}))

    monkeypatch.setattr(check_pypi_release, "urlopen", lookup)
    return releases


@pytest.fixture
def published(registry):
    for package in ("fast-agent-mcp", "fast-agent-acp", "hf-inference-acp"):
        stem = package.replace("-", "_")
        registry[package] = {
            "1.2.3": [
                {"filename": f"{stem}-1.2.3-py3-none-any.whl", "yanked": False},
                {"filename": f"{stem}-1.2.3.tar.gz", "yanked": False},
            ]
        }
    return registry


def test_new_version_can_publish_but_complete_version_is_skipped(published):
    assert check_pypi_release.needs_publish("1.2.4")
    assert not check_pypi_release.needs_publish("1.2.3")


def test_missing_wrapper_blocks_publication(published):
    del published["hf-inference-acp"]
    with pytest.raises(SystemExit, match="Partial release"):
        check_pypi_release.needs_publish("1.2.3")


def test_missing_wheel_is_not_a_successful_release(published):
    published["fast-agent-mcp"]["1.2.3"].pop(0)
    with pytest.raises(SystemExit, match="fast_agent_mcp-1.2.3-py3-none-any.whl"):
        check_pypi_release.needs_publish("1.2.3")


def test_yanked_file_blocks_publication(published):
    published["fast-agent-acp"]["1.2.3"][0]["yanked"] = True
    with pytest.raises(SystemExit, match="yanked"):
        check_pypi_release.needs_publish("1.2.3")


def test_failed_registry_lookup_does_not_enable_upload(monkeypatch):
    def unavailable(url, *, timeout):
        raise TimeoutError

    monkeypatch.setattr(check_pypi_release, "urlopen", unavailable)
    with pytest.raises(TimeoutError):
        check_pypi_release.needs_publish("1.2.3")
