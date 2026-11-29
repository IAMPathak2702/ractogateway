RactoGateway reStructuredText Test Document
============================================

Introduction
------------

This RST file tests the ``TextReader``'s ability to handle reStructuredText format.
RactoGateway reads ``.rst`` files as plain text — no special RST parsing is performed.

Key Classes
-----------

.. code-block:: python

   from ractogateway.rag.readers import TextReader
   from pathlib import Path

   reader = TextReader(encoding="utf-8")
   doc = reader.read(Path("sample.rst"))
   print(doc.content)

Supported Extensions
--------------------

``TextReader`` handles the following extensions by default:

- ``.txt`` — plain text
- ``.md`` — Markdown
- ``.rst`` — reStructuredText
- ``.log`` — log files
- ``.json`` — JSON (as text)
- ``.yaml`` / ``.yml`` — YAML (as text)
- ``.toml`` — TOML configuration
- ``.ini`` / ``.cfg`` — INI configuration

Notes
-----

* All files are decoded with the specified encoding (default UTF-8).
* If UTF-8 decoding fails, the reader falls back to ``latin-1``.
* The ``Document`` returned has ``content``, ``source``, and ``metadata`` fields.
