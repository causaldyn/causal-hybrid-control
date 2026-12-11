#!/usr/bin/env bash
# Build the documentation site into site/, exactly as CI and the Pages deploy do.
#
# Every result a page shows is printed here, by the committed notebook or script the page names: the
# notebooks are executed into docs/tutorials/ and each script's output is captured in docs/output/,
# which the pages include. Both are build artefacts, and git ignores them.
# Needs `uv sync --group docs --group notebooks`.
set -euo pipefail

cd "$(dirname "$0")/.."

# A change is written under `## [Unreleased]` as it lands, and a release renames that section and
# opens an empty one above it; a changelog whose first section is a release has lost the place.
first=$(grep -m 1 '^## \[' CHANGELOG.md || true)
[ "$first" = "## [Unreleased]" ] ||
  { echo "CHANGELOG.md's first section is '$first', not '## [Unreleased]'" >&2; exit 1; }

# The pages say which precision printed each number, so an x64 flag inherited from the caller's
# shell must not change it; and a pinned CPU keeps JAX's accelerator probe out of the outputs.
unset JAX_ENABLE_X64
export JAX_PLATFORMS=cpu

# Each notebook's .py is the source a reviewer reads, and its .ipynb holds the outputs GitHub shows.
# A pair edited on one side only drifts apart, so a pair that does not round-trip stops the build.
for notebook in notebooks/*.ipynb; do
  uv run --group notebooks jupytext --to py:percent -o - "$notebook" |
    diff -u "${notebook%.ipynb}.py" - ||
    { echo "$notebook and its .py differ; regenerate one from the other with jupytext" >&2; exit 1; }
done

timeout 3600 uv run --group notebooks jupyter nbconvert --to markdown --execute \
  --ExecutePreprocessor.timeout=1200 --output-dir docs/tutorials notebooks/*.ipynb

mkdir -p docs/output
timeout 1800 uv run python docs/quickstart.py >docs/output/quickstart.txt
timeout 1800 uv run python docs/expert_path.py >docs/output/expert_path.txt
for script in flagship_demo epidemic_demo mmm_demo pendulum_demo run_marketplace_demo spine_demo \
  zone_budget_demo run_dynamic_confounding_demo run_benchmark run_causal_bench; do
  timeout 1800 uv run python "scripts/$script.py" >"docs/output/$script.txt"
done

uv run --group docs mkdocs build --strict
