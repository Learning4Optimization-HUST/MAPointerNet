"""Centralized warning configuration for all modules."""

import warnings


_IGNORED_WARNING_CATEGORIES = (RuntimeWarning, UserWarning)


def _ignored_warning_categories():
    return _IGNORED_WARNING_CATEGORIES


def _ignore_warning_category(category) -> None:
    warnings.filterwarnings("ignore", category=category)


def setup_warnings() -> None:
    """Register the project's default warning filters."""
    for category in _ignored_warning_categories():
        _ignore_warning_category(category)
