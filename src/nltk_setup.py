"""Make sure the small NLTK datasets used by this project are available.

NLTK ships the code for tokenizing and lemmatizing, but the data files
(Punkt tokenizer models, WordNet, stopword lists) are downloaded separately.
Run ``python setup_nltk.py`` once, or let :func:`ensure_nltk_data` do it
lazily on first use.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import nltk

# resource name -> nltk.data.find path prefix
RESOURCES: dict[str, str] = {
    "punkt": "tokenizers",
    "punkt_tab": "tokenizers",  # required by word_tokenize in NLTK >= 3.9
    "wordnet": "corpora",
    "omw-1.4": "corpora",
    "stopwords": "corpora",
}

_checked: set[str] = set()


def _base_dir(resource: str) -> Path:
    return Path(nltk.data.find(RESOURCES[resource]))


def is_available(resource: str) -> bool:
    """Return True when ``resource`` is downloaded *and* usable."""
    try:
        path = _base_dir(resource) / resource
    except LookupError:
        return False
    if not path.exists():
        return False
    if resource == "wordnet":
        # The download can leave a zip that NLTK finds but cannot read.
        return (path / "lexnames").exists()
    return True


def _extract_downloaded_zip(resource: str) -> bool:
    """Unpack a downloaded zip, flattening archives with a nested root folder."""
    try:
        base = _base_dir(resource)
    except LookupError:
        return False

    archive = base / f"{resource}.zip"
    if not archive.exists():
        return False

    target = base / resource
    target.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as zipped:
            names = [name for name in zipped.namelist() if name]
            roots = {name.split("/")[0] for name in names}
            nested = roots == {resource} and any("/" in name for name in names)
            zipped.extractall(target)

        if nested:
            inner = target / resource
            if inner.is_dir():
                for child in inner.iterdir():
                    destination = target / child.name
                    if destination.exists():
                        shutil.rmtree(destination) if destination.is_dir() else destination.unlink()
                    shutil.move(str(child), str(destination))
                inner.rmdir()
    except (OSError, zipfile.BadZipFile):
        return False
    return True


def ensure_nltk_data(verbose: bool = False) -> None:
    """Download (and unpack) missing NLTK resources, at most once per resource.

    Network errors are not fatal: preprocessing has graceful fallbacks so
    the chatbot still works in an offline environment.
    """
    for resource in RESOURCES:
        if resource in _checked:
            continue
        _checked.add(resource)

        if is_available(resource):
            continue
        if _extract_downloaded_zip(resource) and is_available(resource):
            continue

        try:
            nltk.download(resource, quiet=not verbose)
        except Exception as exc:  # pragma: no cover - depends on network
            if verbose:
                print(f"  ! Could not download {resource}: {exc}")

        if not is_available(resource):
            _extract_downloaded_zip(resource)
