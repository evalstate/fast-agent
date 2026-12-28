"""Scoped, lossless server labels for MCP diagnostics and cache controls."""

from collections.abc import Collection, Mapping


class ServerSelectors:
    """Keep registry keys for actions; accept user input only when it identifies one key."""

    def __init__(
        self, names: Mapping[str, str], *, eligible: Collection[str] | None = None
    ) -> None:
        self._eligible = set(names if eligible is None else eligible)
        self._matches: dict[str, list[str]] = {}
        for key, name in names.items():
            self._matches.setdefault(key, []).append(key)
            if name != key:
                self._matches.setdefault(name, []).append(key)

        self._labels: dict[str, str] = {}
        for key, name in names.items():
            label = name
            if len(self._matches[name]) > 1 or len(self._matches[key]) > 1:
                label = f"{name} [{key}]"
                # A literal name may already look like a disambiguated label.
                while label in self._matches:
                    label += "*"
                self._matches[label] = [key]
            self._labels[key] = label

    def label(self, key: str) -> str:
        return self._labels.get(key, key)

    def resolve(self, target: str, *, selected: bool = False) -> str:
        # A row selected before a detach must not become someone else's alias.
        matches = [target] if selected else self._matches.get(target, [])
        if len(matches) > 1:
            choices = " or ".join(
                f'"{self.label(key)}"' for key in matches if key in self._eligible
            )
            if choices:
                raise ValueError(f"Ambiguous MCP server '{target}'. Use {choices}.")
        if not matches or matches[0] not in self._eligible:
            raise ValueError(f"MCP server '{target}' is not attached to the local tool cache.")
        return matches[0]
