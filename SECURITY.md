# Security

Report a problem privately through **Security → Report a vulnerability** on this repository.

- **Pinned data.** All 28 source files come from one fixed commit of a public mirror, are read up to 16 MB each, and are refused unless their SHA-256 matches the list in `src/madrasa/files.sha256`.
- **A locked database.** The files are loaded into an in-memory DuckDB, after which access to any other file or the network is switched off and the setting is locked. A test proves both.
- **No code in model files.** The shipped trees are plain JSON, checked before use so that every node points only forward. Nothing is unpickled.
- **A static page.** The dashboard loads one JSON file from its own site under a content policy that blocks other scripts, styles and connections. All text is inserted as text, never as markup; the address only selects a module and a day from fixed lists.
- **Student data.** The dataset is anonymised by the Open University. Nothing here tries to identify a student, and the page shows ranks, not identifiers.
