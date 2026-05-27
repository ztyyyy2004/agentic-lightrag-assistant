# Security Notes

Do not commit real API keys, database passwords, service tokens, internal URLs, private documents, logs, vector stores, or generated knowledge-base data.

Before publishing or pushing changes:

1. Keep real credentials only in local `.env` files.
2. Confirm `git status` does not include `.env`, `server_config.json`, logs, runtime workspaces, inputs, or storage directories.
3. Scan for sensitive strings such as `API_KEY`, `PASSWORD`, `TOKEN`, `SECRET`, `sk-`, private IP ranges, and local absolute paths.
4. If a credential was ever committed to a public repository, rotate it immediately; deleting it from the latest commit is not enough.

This repository was created as a fresh copy so the previous local Git histories are not published.
