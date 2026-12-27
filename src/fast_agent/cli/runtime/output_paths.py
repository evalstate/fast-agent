"""Output path planning shared by CLI preflight and export."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from fast_agent.utils.filename import sanitize_filename_suffix
from fast_agent.utils.text import strip_to_none


def split_requested_models(model: str) -> list[str]:
    return [
        model_name
        for raw_model_name in model.split(",")
        if (model_name := strip_to_none(raw_model_name)) is not None
    ]


def build_result_file_with_suffix(base_file: Path, suffix: str) -> Path:
    if base_file.suffix:
        return base_file.with_name(f"{base_file.stem}-{suffix}{base_file.suffix}")
    return base_file.with_name(f"{base_file.name}-{suffix}")


def build_fan_out_result_paths(
    result_file: str,
    fan_out_agent_names: list[str],
) -> list[tuple[str, Path]]:
    base_path = Path(result_file)
    suffix_counts: dict[str, int] = {}
    exports: list[tuple[str, Path]] = []

    for agent_name in fan_out_agent_names:
        suffix = sanitize_filename_suffix(agent_name)
        suffix_counts[suffix] = suffix_counts.get(suffix, 0) + 1
        if suffix_counts[suffix] > 1:
            suffix = f"{suffix}-{suffix_counts[suffix]}"
        exports.append((agent_name, build_result_file_with_suffix(base_path, suffix)))

    return exports


def preflight_atif2(
    output: Path,
    *,
    trajectory: Path | None,
    results: str | None,
    model: str | None,
    target_agent: str | None,
    inputs: list[str | None],
) -> Path:
    """Reject overlapping files before starting work. The writer enforces exclusivity."""
    from fast_agent.io.path_uri import file_uri_to_path
    from fast_agent.io.source_resolver import REMOTE_TEXT_SCHEMES
    from fast_agent.trace.writer import journal_path

    output = output.expanduser()
    destinations = [output, journal_path(output)]
    if output.suffix == ".gz":
        destinations.append(journal_path(output, live=True))
    for path in destinations:
        if path.exists() or path.is_symlink():
            raise ValueError(f"Destination already exists: {path}")

    if trajectory is not None:
        destinations.append(trajectory.expanduser())
    if results:
        destinations.append(Path(results))
        if model and "," in model and target_agent is None:
            destinations.extend(
                path
                for _, path in build_fan_out_result_paths(results, split_requested_models(model))
            )

    # resolve() catches symlinks including dangling links to future outputs.
    # Existing v1/results files can also be hard links to one another or inputs.
    reserved: set[Path] = set()
    for source in inputs:
        if source:
            parsed = urlparse(source)
            if parsed.scheme not in REMOTE_TEXT_SCHEMES:
                path = file_uri_to_path(parsed) if parsed.scheme == "file" else Path(source)
                reserved.add(path.expanduser().resolve())
    resolved_destinations = [destination.resolve() for destination in destinations]
    directories = {parent for path in resolved_destinations for parent in path.parents}
    for destination in resolved_destinations:
        if destination in directories:
            raise ValueError("An output file cannot also be a directory")
        if destination in reserved or (
            destination.exists()
            and any(path.exists() and destination.samefile(path) for path in reserved)
        ):
            raise ValueError("Input and output paths must be distinct")
        reserved.add(destination)
    return output.resolve()
