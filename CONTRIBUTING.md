# Contributing

Thanks for taking the time. Bug reports, measurements on new datasets and pull
requests are all welcome.

## Set up

Python 3.10 to 3.12 on Linux, macOS or Windows. One script does the same work
on all three:

```bash
python scripts/dev.py install   # virtualenv in .venv with the dev extras
python scripts/dev.py cpp       # optional: build the C++ HNSW core (needs CMake and a compiler)
python scripts/dev.py check     # ruff, format check, mypy and the tests
```

`make install` and `make check` call the same script.

## Before you open a pull request

- `python scripts/dev.py check` passes. CI runs the same checks on Linux,
  Windows and macOS, plus the Docker end-to-end job and the UI test.
- New behaviour has a test. A test that is skipped in CI needs a reason in its
  skip message.
- A new `NEURALSEARCH_*` setting is declared in `src/neuralsearch/settings.py`,
  has a row in the README settings table, and appears in `.env.example`
  (`python -m neuralsearch.settings --env-example > .env.example`). A test
  checks all three.
- A change that claims to be faster or better comes with the numbers: the
  command you ran, the machine, and the before and after. Results that go the
  wrong way are worth reporting too; the README keeps its negative results.

## Commits and pull requests

Keep one change per pull request. Describe what a reader would see before and
after the change, then how it works. Pull requests are squash-merged.

## Reporting a bug

Open an issue with the command or request you ran, what you expected, what
happened, and the version (`git rev-parse --short HEAD` or the release tag).
For security problems, follow [SECURITY.md](SECURITY.md) instead.

## Licence

By contributing you agree that your contribution is released under the
project's [licence](LICENSE), the Business Source License 1.1, and that the
Licensor, Rameshwor Poudel, may also offer it under a commercial licence.
