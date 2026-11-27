# Security Policy

## Supported Versions

Security fixes are applied to the latest minor release on `master`.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, a secret-scrubbing bypass, XSS in HTML trace reports, path-traversal in `FileCassetteStore`, or unbounded decompression), please do **not** open a public issue.

Instead, report it privately via GitHub Security Advisories on `Hoaiduc195/rhinotape` or contact the maintainer directly. Please include:

- A description of the vulnerability and its impact.
- Minimal steps or a proof-of-concept cassette/request to reproduce it.
- Any suggested remediation if known.

## Security Guarantees & Best Practices

- `rhinotape` automatically scrubs common API key headers (`Authorization`, `x-api-key`, `x-goog-api-key`, AWS SigV4 volatile headers, etc.), sensitive query parameters (`key`, `api_key`, `token`), and URL userinfo before writing cassettes.
- Use `redact_pii=True` (or specific PII presets) when recording prompts containing user data.
- Encrypt sensitive cassettes at rest (`.tape.json.enc` / `.tape.json.gz.enc`) via `rhinotape encrypt` (built-in `stdlib-etm-sha256` with PBKDF2-HMAC-SHA256 210,000 iterations or optional `aes-256-gcm`) and sign/verify integrity with HMAC-SHA256 (`Cassette.sign()`, `rhinotape verify --verify-signatures`).
- Run `rhinotape verify <dir> --check-secrets --check-pii --format sarif -o rhinotape.sarif` in CI (e.g. GitHub Code Scanning) or via `.pre-commit-hooks.yaml` to block accidental leaks.
- When running `rhinotape serve`, restrict dynamic upstream forwarding via SSRF allowlists (`allowed_upstream_hosts`) and protect `/__tape__/*` control endpoints with `--admin-token`.
- Remote `S3CassetteStore` XML parsing rejects `<!DOCTYPE` and `<!ENTITY` declarations to block XXE, and CAS `pull_cassettes()` / `rhinotape pull` strictly verifies SHA-256 checksums and sizes before writing any downloaded cassette atomically to disk.
- Cassette loading, decompression, remote HTTP/S3 transfers, and trace imports enforce `MAX_CASSETTE_BYTES` (100 MiB) to guard against zip bombs and resource exhaustion.
