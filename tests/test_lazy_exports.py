"""PEP-562 lazy-export consistency tests for the public packages.

Each public package emits its heavy exports lazily via a ``__getattr__``
dispatcher plus an ``__all__`` list (and a ``TYPE_CHECKING`` mirror for
static analysis). These tests close the drift gap that class produced two
manual-fix tickets:

* a name added to ``__all__`` without a matching ``__getattr__`` branch
  fails only at runtime via ``AttributeError``;
* a ``_SUBMODULE_ATTRS`` entry orphaned from ``__all__`` never fails.

For every package in ``__all__`` we assert the name resolves via
``getattr`` to a non-None object, and that unknown attributes raise
``AttributeError``. For ``robotsix_llmio.core`` we additionally assert the
``_SUBMODULE_ATTRS`` dict stays exactly in sync with ``__all__``.
"""

from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    "package_name",
    [
        "robotsix_llmio",
        "robotsix_llmio.core",
        "robotsix_llmio.deepseek",
        "robotsix_llmio.openrouter",
    ],
)
def test_all_names_resolve_via_getattr(package_name: str) -> None:
    """Every ``__all__`` name resolves to a non-None object."""
    import importlib

    pkg = importlib.import_module(package_name)

    for name in pkg.__all__:
        assert getattr(pkg, name) is not None, f"{package_name}.{name}"


@pytest.mark.parametrize(
    "package_name",
    [
        "robotsix_llmio",
        "robotsix_llmio.core",
        "robotsix_llmio.deepseek",
        "robotsix_llmio.openrouter",
    ],
)
def test_unknown_attribute_raises(package_name: str) -> None:
    """Accessing an attribute outside ``__all__`` raises AttributeError."""
    import importlib

    pkg = importlib.import_module(package_name)

    with pytest.raises(AttributeError):
        pkg._no_such_lazy_export  # noqa: B018


def test_core_submodule_attrs_match_all() -> None:
    """core's ``_SUBMODULE_ATTRS`` dict stays in sync with ``__all__``.

    A ``_SUBMODULE_ATTRS`` entry orphaned from ``__all__`` is dead weight
    that never surfaces at runtime; one missing from the dict is a
    ``__getattr__`` gap. Both must never diverge.
    """
    from robotsix_llmio import core

    assert set(core._SUBMODULE_ATTRS) == set(core.__all__)
