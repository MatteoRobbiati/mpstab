# Contributing to mpstab

Thanks for your interest in `mpstab`! Bug reports, feature requests, documentation fixes and
pull requests are all welcome.

By participating you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs and requesting features

- Search the [existing issues](https://github.com/MatteoRobbiati/mpstab/issues) first.
- Open a new issue using the **Bug report** or **Feature request** template.
- For a bug, include a minimal reproducible example, the full traceback, and the versions of
  `mpstab`, `qibo` and Python you are using.
- Questions and open-ended ideas fit better in
  [Discussions](https://github.com/MatteoRobbiati/mpstab/discussions).
- Security vulnerabilities must **not** be reported in public issues: see [SECURITY.md](SECURITY.md).

## Development setup

`mpstab` uses [uv](https://docs.astral.sh/uv/) to manage dependencies.

```bash
git clone https://github.com/MatteoRobbiati/mpstab.git && cd mpstab
uv sync --all-extras --all-groups
uv run pre-commit install        # black, isort, pyupgrade, pycln on every commit
```

## Running tests and building the docs

```bash
uv run pytest                                           # full test suite
uv run pytest --cov=mpstab --cov-report=html            # with coverage
uv run sphinx-build -b html docs docs/_build/html       # docs
```

Every `::` code block in `docs/**/*.rst` is executed as a test
(`uv run pytest tests/test_rst_code_blocks.py`), so each block needs its own imports and variables.

## Pull requests

1. Fork the repository and create a branch off `main`.
2. Keep each pull request focused on one change.
3. Make sure that:
   - every new feature or bug fix comes with tests, and the whole suite passes locally;
   - public functions and classes have Google-style docstrings;
   - the documentation is updated together with the API;
   - `pre-commit` hooks pass.
4. Open the pull request against `main` and fill in the template.

CI runs the tests on Linux and macOS. A pull request is merged after approval from one of the
core developers listed in [`.github/CODEOWNERS`](.github/CODEOWNERS).

## License

By contributing, you agree that your contributions will be licensed under the
[Apache 2.0 License](LICENSE).
