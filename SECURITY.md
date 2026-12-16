# Security policy

## Supported versions

Fixes land on `main` and in the next tagged release. Older tags do not get
backports.

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

1. Open the repository's **Security** tab and choose **Report a vulnerability**.
2. If that button is not shown, open an issue that says only that you have a
   security report and asks for a private contact. Leave the details out of it.

Include what you sent, what came back, the commit or release you tested, and
the settings that matter (`NEURALSEARCH_*` variables, with keys removed). You
should hear back within a week. Once a fix is released, the report is credited
in the release notes unless you ask otherwise.

## What the service protects, and how

| Concern | What the service does | Setting |
|---|---|---|
| Who may search | every call except `/health` and the demo page needs a key once keys are set | `NEURALSEARCH_API_KEYS`, `NEURALSEARCH_API_KEYS_FILE` |
| Who may change documents | once admin keys are set, only they may call `POST /documents` and `DELETE /documents/{id}`; with no keys at all, writes are refused | `NEURALSEARCH_ADMIN_KEYS`, `NEURALSEARCH_OPEN_WRITES` |
| One customer reading another's corpus | a key listed for a collection reaches only that collection; others get 404 | `NEURALSEARCH_COLLECTION_KEYS_FILE` |
| Key leaks through logs | keys are compared in constant time and logged or counted only as a short hash | — |
| Abuse and overload | a rate limit per key (or per client address with no keys), a cap on concurrent requests, and a request timeout | `NEURALSEARCH_RATE_LIMIT`, `NEURALSEARCH_MAX_CONCURRENCY`, `NEURALSEARCH_REQUEST_TIMEOUT_S` |
| Browsers on other sites | CORS is closed unless origins are listed | `NEURALSEARCH_CORS_ORIGINS` |

[`docs/DEPLOY.md`](docs/DEPLOY.md#access-control) shows these settings in a
deployment.

## Out of scope

- A deployment that leaves `NEURALSEARCH_API_KEYS` empty and is reachable from
  the internet. The API is open by design until keys are set.
- TLS. Run the service behind a proxy or platform that terminates HTTPS.
- Third-party models and libraries. Report those upstream; we will update the
  pinned version once a fix is out.
