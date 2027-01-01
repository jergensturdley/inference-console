#!/usr/bin/env bash
# Print the tag the next release should get, or nothing when there is nothing to release.
# The commits since the last v* tag decide:
#   "feat!: ..." or a "BREAKING CHANGE:" line     -> major
#   "feat: ..."                                   -> minor
#   only docs, test, ci, chore, style, refactor   -> no release
#   anything else                                 -> patch
set -euo pipefail

last=$(git describe --tags --abbrev=0 --match 'v[0-9]*')
subjects=$(git log --no-merges --format=%s "$last..HEAD")
bodies=$(git log --no-merges --format=%b "$last..HEAD")
IFS=. read -r major minor patch <<<"${last#v}"

if grep -qE '^[a-z]+(\([^)]*\))?!:' <<<"$subjects" || grep -qE '^BREAKING[ -]CHANGE:' <<<"$bodies"; then
  echo "v$((major + 1)).0.0"
elif grep -qE '^feat(\([^)]*\))?:' <<<"$subjects"; then
  echo "v$major.$((minor + 1)).0"
elif grep -qvE '^((docs|test|ci|chore|style|refactor)(\([^)]*\))?:|$)' <<<"$subjects"; then
  echo "v$major.$minor.$((patch + 1))"
fi
