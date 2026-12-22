# Contributing

Bug reports and questions are welcome as issues. Please read this before you open a pull request: `master` takes
pull requests only, and two checks must pass first, one of which tests how every commit is named.

## Issues

For a bug, give the comfyui-video-denoise version (`comfyui-video-denoise --version`), the operating system, the first
line of `ffmpeg -version`, whether a CUDA GPU is used, the exact command or call, and the whole error. Please do not
attach private footage: a short synthetic clip that shows the problem is best.

Report a security problem privately instead, as [SECURITY.md](SECURITY.md) explains.

## Pull requests

1. **An issue first.** Every change starts with an issue that says why it is needed and what changes. For a larger
   change, wait for a go-ahead there before you write it.
2. **A branch** off `master`, named `<type>/<kebab-slug>` (`fix/`, `feat/`, `docs/`, `perf/`, `ops/`, ...) without the
   issue number, for example `fix/negative-step`.
3. **Commit subjects** read `Issue #N: <Capitalised imperative summary>`, where N is the issue the change belongs
   to, for example `Issue #12: Refuse a negative --step`. The `commit-convention` check tests that the subject of
   every commit in the pull request (merge commits aside) starts with `Issue #N:` and a space, and `master` takes
   only pull requests that pass it. To fix a subject, amend the commit or rebase your branch, and force-push it.
4. **Commit bodies** say what changed and why, and end with how you checked it.
5. **Checks.** Run `make dev` once, then `make check` before you push. They need [uv](https://docs.astral.sh/uv/)
   and ffmpeg 6.0 or newer, on Linux x86_64 or on macOS with Apple silicon (`uv.lock` leaves out Linux on aarch64).
   The package itself needs ffmpeg 5.1 or newer, but one test uses `-display_rotation`, which 6.0 added; the tests
   are run with ffmpeg 6.1 (as in CI), 7.1, 8.1 and 9.0 (7.1 and 9.0 next to ffprobe 8.1).
   `make dev` installs Python 3.13, every extra and the development tools (on Linux, torch is the CUDA build, a
   download of over 3 GB). `make check` runs ruff, the ruff format check, ty, bandit and the tests that need no GPU,
   as the `check` job in CI does on Ubuntu 24.04. Some tests skip, and say why, without ffmpeg's `drawtext` filter,
   the caption font or InsightFace's models; CI runs them. `make pytest-gpu`, which needs a CUDA GPU, is not asked of
   contributors.
6. **Code.**
   - Google-style docstrings, with the summary in the imperative mood, and full type hints, tests included (ruff
     checks both).
   - Warnings fail the tests.
   - A fix or a feature comes with a test.
   - A change to the metrics or the stabilizer that should not change their results must reproduce them exactly; one
     that does change them says in the pull request how the results before and after were compared.
   - Note the change in `CHANGELOG.md` under Unreleased, and keep `README.md` in step with the code. Leave the version
     in `pyproject.toml` and the changelog's headings as they are: the maintainer sets them in the pull request for a
     release ([Releasing](README.md#releasing) in the README).
   - Never commit video files.
7. **The pull request** is titled `Issue #N: <summary>`, without a trailing period. Its description gives a summary
   and how the change was checked, and ends with `Closes #N.`

CI on a pull request from an outside contributor waits until the maintainer approves the run. A pull request is merged
with a merge commit once its checks pass and the maintainer has reviewed it. By contributing, you agree that your
contribution is licensed under the project's licence, in [LICENSE](LICENSE).
