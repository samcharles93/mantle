#!/usr/bin/env bash
# Every mention of an architecture name in the tree, so nothing is forgotten.
#
# Usage: arch_switch_sites.sh <arch> [<arch> ...]
#   arch_switch_sites.sh lfm2_moe
#   arch_switch_sites.sh lfm2_moe lfm2moe Lfm2MoeForCausalLM
#
# Lower-case, underscore-free and class-name spellings are searched as well: the
# detection path matches substrings of `model_type` and `architectures`, so a spec
# can be reached by a name you did not think to grep for.
set -euo pipefail

[ $# -ge 1 ] || { echo "usage: $0 <arch> [<arch> ...]" >&2; exit 2; }

root="$(git rev-parse --show-toplevel)"
cd "$root"

# Files that are evidence rather than integration: the reference fixtures and the
# notes that quote them.
exclude=(
    ':!oracle/*'
    ':!research/*'
    ':!spike/*'
    ':!*.log'
)

for name in "$@"; do
    for pattern in "$name" "${name//_/}" "${name//-/}"; do
        printf '\n==> %s\n' "$pattern"
        # --heading groups by file; no match is not an error here.
        git grep -n --heading -F "$pattern" -- '*.rs' '*.md' '*.py' '*.jinja' "${exclude[@]}" \
            | sed 's/^/  /' || echo "  (no matches)"
    done
done

cat <<'EOF'

Read the output as a checklist: every file under model/, engine/, app/ and cuda/
that names the architecture should be one you meant to change. Anything else is
either a switch site you missed or a stale comment.
EOF
