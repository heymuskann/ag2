# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""supermemory extension for AG2.

Gives an agent long-term memory with :class:`SupermemoryPlugin`: each turn it
reads the user's profile and the memories that match the user's message, plus
any shared knowledge, and after the reply it saves the exchange to the user's
own supermemory namespace. Optional tools let the model search, add and (with
the user's approval) forget memories.

Maintainer: @heymuskann
Docs: https://docs.ag2.ai/docs/user-guide/extensions/supermemory/
"""

from ag2.exceptions import missing_additional_dependency

try:
    from .plugin import SearchOptions, SupermemoryPlugin
except ImportError as e:
    SearchOptions = missing_additional_dependency(  # type: ignore[misc]
        "SearchOptions", "supermemory>=5.0.1,<6", e
    )
    SupermemoryPlugin = missing_additional_dependency(  # type: ignore[misc]
        "SupermemoryPlugin", "supermemory>=5.0.1,<6", e
    )

__all__ = (
    "SearchOptions",
    "SupermemoryPlugin",
)
