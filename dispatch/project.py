"""Package metadata, read once from ``pyproject.toml``.

The distributions are assembled by hand: the C libraries come from
``dispatch.build`` and the archives from ``dispatch.wheel`` / ``dispatch.sdist``,
not from a setuptools extension.  This module is what keeps their ``METADATA``
honest -- name, version, summary, license, dependencies, classifiers and the
long description are read from ``toeplitz-ls/pyproject.toml`` and the root
``README.md``, so a wheel cannot advertise one license while the archive next to
it ships another.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "toeplitz-ls" / "pyproject.toml"
README = ROOT / "README.md"
RC_README_DIFF = ROOT / "dispatch" / "README-v1.1.0rc1.diff"
LICENSE = ROOT / "LICENSE"

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_PRERELEASE_RE = re.compile(r"\d[.-]?(?:rc\d*|alpha\d*|beta\d*|[ab]\d+)(?:[.+_-]|$)", re.IGNORECASE)


class MetadataError(RuntimeError):
    pass


def _tomllib():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        try:
            import tomli as tomllib
        except ModuleNotFoundError:
            raise MetadataError("reading %s needs Python 3.11+ or the 'tomli' package" % PYPROJECT) from None
    return tomllib


def load() -> dict:
    with open(PYPROJECT, "rb") as handle:
        return _tomllib().load(handle)


def project() -> dict:
    try:
        return load()["project"]
    except KeyError:
        raise MetadataError("%s has no [project] table" % PYPROJECT) from None


def version() -> str:
    try:
        return str(project()["version"])
    except KeyError:
        raise MetadataError("%s has no project.version" % PYPROJECT) from None


def license_id() -> str:
    """The license text, from either the SPDX string or the legacy table form."""
    value = project().get("license")
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
    raise MetadataError('%s must declare a license, e.g. license = { text = "MIT" }; got %r' % (PYPROJECT, value))


def dist_info(version_: str | None = None) -> str:
    return "%s-%s.dist-info" % (str(project()["name"]).replace("-", "_"), version_ or version())


def _is_prerelease(ver: str) -> bool:
    return bool(_PRERELEASE_RE.search(ver.strip()))


def _apply_unified_diff(text: str, patch_text: str) -> str:
    """Apply a single-file unified diff strictly in memory without external tools."""
    src = text.splitlines(keepends=True)
    patch_lines = patch_text.splitlines(keepends=True)
    out: list[str] = []
    pos = 0
    i = 0
    while i < len(patch_lines):
        line = patch_lines[i]
        if line.startswith(("--- ", "+++ ")):
            i += 1
            continue
        m = _HUNK_RE.match(line)
        if not m:
            raise MetadataError("unexpected line in %s: %r" % (RC_README_DIFF, line))
        old_start = int(m.group(1))
        old_count = int(m.group(2)) if m.group(2) is not None else 1
        target_idx = max(0, old_start - 1) if old_count > 0 else old_start
        if target_idx < pos or target_idx > len(src):
            raise MetadataError("hunk out of range in %s at line %d" % (RC_README_DIFF, old_start))
        out.extend(src[pos:target_idx])
        pos = target_idx
        i += 1
        seen_old = 0
        while i < len(patch_lines) and not _HUNK_RE.match(patch_lines[i]):
            hline = patch_lines[i]
            if hline.startswith("\\"):
                i += 1
                continue
            tag, body = hline[0], hline[1:]
            if tag == " ":
                if pos >= len(src) or src[pos] != body:
                    raise MetadataError("context mismatch applying %s at line %d" % (RC_README_DIFF, pos + 1))
                out.append(src[pos])
                pos += 1
                seen_old += 1
            elif tag == "-":
                if pos >= len(src) or src[pos] != body:
                    raise MetadataError("deletion mismatch applying %s at line %d" % (RC_README_DIFF, pos + 1))
                pos += 1
                seen_old += 1
            elif tag == "+":
                out.append(body)
            else:
                raise MetadataError("invalid hunk tag %r in %s" % (tag, RC_README_DIFF))
            i += 1
        if seen_old != old_count:
            raise MetadataError("hunk length mismatch in %s: expected %d, got %d" % (RC_README_DIFF, old_count, seen_old))
    out.extend(src[pos:])
    return "".join(out)


def readme_text(version_: str | None = None) -> str:
    """Return the README body, applying ``README-v1.1.0rc1.diff`` on pre-releases."""
    text = README.read_text(encoding="utf-8")
    ver = version_ or version()
    if _is_prerelease(ver) and RC_README_DIFF.is_file():
        return _apply_unified_diff(text, RC_README_DIFF.read_text(encoding="utf-8"))
    return text


def metadata(version_: str | None = None) -> str:
    """The wheel/sdist ``METADATA``, header block plus the README body."""
    proj = project()
    ver = version_ or version()
    lines = [
        "Metadata-Version: 2.1",
        "Name: %s" % proj["name"],
        "Version: %s" % ver,
    ]
    if proj.get("description"):
        lines.append("Summary: %s" % " ".join(str(proj["description"]).split()))
    lines.append("License: %s" % license_id())

    for author in proj.get("authors", []):
        if author.get("name"):
            lines.append("Author: %s" % author["name"])
        if author.get("email"):
            lines.append("Author-email: %s" % author["email"])

    if proj.get("keywords"):
        lines.append("Keywords: %s" % ",".join(proj["keywords"]))
    if proj.get("requires-python"):
        lines.append("Requires-Python: %s" % proj["requires-python"])
    for classifier in proj.get("classifiers", []):
        lines.append("Classifier: %s" % classifier)
    for label, url in (proj.get("urls") or {}).items():
        lines.append("Project-URL: %s, %s" % (label, url))
    for dependency in proj.get("dependencies", []):
        lines.append("Requires-Dist: %s" % dependency)
    for extra, dependencies in (proj.get("optional-dependencies") or {}).items():
        lines.append("Provides-Extra: %s" % extra)
        for dependency in dependencies:
            lines.append('Requires-Dist: %s; extra == "%s"' % (dependency, extra))

    lines.append("Description-Content-Type: text/markdown")
    lines.append("")
    return "\n".join(lines) + "\n" + readme_text(ver)
