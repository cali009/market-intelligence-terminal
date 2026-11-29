#!/usr/bin/env bash
#
# Detect and (optionally) repair the recurring local git revert.
#
# This repository's local .git has reverted to an older commit six times during a single
# working session, each time with an empty remote list and a working tree rolled back to
# stale file contents. Nothing has been lost on the remote, because push_to_github.sh
# refuses to push when local is behind -- but the damage is local and silent: later edits
# get made against five-day-old files and can quietly undo work that is already shipped.
#
# The revert is detectable in one comparison: HEAD is a strict ancestor of origin/main.
# That means the remote has everything local has, plus more, so moving local forward
# destroys nothing. This script reports that state and, with --fix, repairs it.
#
# It refuses to auto-fix whenever local holds something the remote does not, because in
# that case "recovering" would mean deleting work.
#
# Usage:
#   bash scripts/git_health_check.sh          # report only, never modifies anything
#   bash scripts/git_health_check.sh --fix    # repair the safe case only
#
# Exit codes: 0 healthy or repaired, 1 unhealthy and not repaired.

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

FIX=0
[ "${1:-}" = "--fix" ] && FIX=1

fail() { echo ""; echo "!!! $*"; echo ""; exit 1; }
ok()   { echo ">>> $*"; }

# --- 1. The remote must be configured. An empty remote list is the revert's signature. ---
if [ -z "$(git remote)" ]; then
    echo "!!! No git remote configured -- this is the signature of a reverted .git."
    if [ ! -f deploy ]; then
        fail "Cannot re-add origin: no 'deploy' file found to read REPO_URL from."
    fi
    BASE_URL=$(grep '^REPO_URL=' deploy | cut -d'=' -f2- | sed 's#https://##')
    [ -z "$BASE_URL" ] && fail "Could not read REPO_URL from the deploy file."
    git remote add origin "https://${BASE_URL}.git"
    ok "Re-added origin -> ${BASE_URL}"
fi

# --- 2. Fetch so the comparison is against the real remote, not a stale ref. ---
#
# A shallow fetch is NOT enough. With --depth=1 the remote's history is a single commit,
# so a reverted local HEAD shares no common ancestor with it, merge-base resolves to
# nothing, and both ancestry tests fail. The state then looks DIVERGED when it is actually
# a clean "local is behind" -- and refusing to repair that would leave the revert in place.
# Depth is increased until ancestry resolves, and if it never does the script says so
# rather than guessing.
echo ">>> Fetching origin/main..."
LOCAL_SHA=$(git rev-parse HEAD 2>/dev/null || echo "")
[ -z "$LOCAL_SHA" ] && fail "Cannot read local HEAD."

RESOLVED=0
for DEPTH in 1 10 50 200; do
    git fetch --depth="$DEPTH" origin main >/dev/null 2>&1 || \
        fail "git fetch failed; cannot determine remote state. Nothing was changed."
    REMOTE_SHA=$(git rev-parse origin/main 2>/dev/null || echo "")
    [ -z "$REMOTE_SHA" ] && { ok "No remote main branch; nothing to compare against."; exit 0; }
    if [ "$LOCAL_SHA" = "$REMOTE_SHA" ] \
       || git merge-base --is-ancestor "$REMOTE_SHA" "$LOCAL_SHA" 2>/dev/null \
       || git merge-base --is-ancestor "$LOCAL_SHA" "$REMOTE_SHA" 2>/dev/null; then
        RESOLVED=1
        break
    fi
done
if [ "$RESOLVED" != "1" ]; then
    git fetch --unshallow origin main >/dev/null 2>&1 || git fetch origin main >/dev/null 2>&1 || true
    REMOTE_SHA=$(git rev-parse origin/main 2>/dev/null || echo "")
    if [ "$LOCAL_SHA" = "$REMOTE_SHA" ] \
       || git merge-base --is-ancestor "$REMOTE_SHA" "$LOCAL_SHA" 2>/dev/null \
       || git merge-base --is-ancestor "$LOCAL_SHA" "$REMOTE_SHA" 2>/dev/null; then
        RESOLVED=1
    fi
fi
[ -z "$LOCAL_SHA" ]  && fail "Cannot read local HEAD."
[ -z "$REMOTE_SHA" ] && { ok "No remote main branch; nothing to compare against."; exit 0; }

if [ "$RESOLVED" != "1" ]; then
    fail "Could not establish ancestry between local HEAD and origin/main even after a
    full fetch. Refusing to guess. Inspect manually:
        git log --oneline -5 HEAD
        git log --oneline -5 origin/main"
fi

L=$(git rev-parse --short "$LOCAL_SHA"); R=$(git rev-parse --short "$REMOTE_SHA")
DIRTY=$(git status --porcelain | grep -v -E '\.db-(wal|shm)$' | wc -l | tr -d ' ')

echo ">>> local  HEAD : $L"
echo ">>> remote main : $R"
echo ">>> uncommitted tracked changes: $DIRTY"

if [ "$LOCAL_SHA" = "$REMOTE_SHA" ]; then
    ok "Healthy: local and remote are identical."
    exit 0
fi

if git merge-base --is-ancestor "$REMOTE_SHA" "$LOCAL_SHA"; then
    ok "Healthy: local is AHEAD of the remote by $(git rev-list --count "$REMOTE_SHA..$LOCAL_SHA") commit(s)."
    echo "    Push with: bash scripts/push_to_github.sh"
    exit 0
fi

if git merge-base --is-ancestor "$LOCAL_SHA" "$REMOTE_SHA"; then
    BEHIND=$(git rev-list --count "$LOCAL_SHA..$REMOTE_SHA")
    echo ""
    echo "!!! REVERT DETECTED: local is $BEHIND commit(s) BEHIND the remote."
    echo "    The remote has everything local has, plus more. Local has no unique commits,"
    echo "    so moving it forward cannot destroy work."
    echo ""
    echo "    Commits the remote has that local is missing:"
    git log --oneline "$LOCAL_SHA..$REMOTE_SHA" 2>/dev/null | sed 's/^/        /' || true
    echo ""
    if [ "$FIX" != "1" ]; then
        echo "    Repair with: bash scripts/git_health_check.sh --fix"
        exit 1
    fi
    # The working tree is part of the damage: tracked files were rolled back to stale
    # contents alongside HEAD, which is how already-shipped fixes silently disappear.
    # Restoring both is what makes the repair complete.
    # Refuse to repair over uncommitted work. The repair restores tracked files from the
    # remote's HEAD, which destroys anything not yet committed -- and after a revert almost
    # every file looks modified relative to the reverted HEAD, so it is easy to lose real
    # edits without noticing. This cost work during the session that added it.
    #
    # Measured against origin/main, not HEAD, for the same reason the push script does: a
    # revert makes HEAD a useless reference. Files that already match the remote are safe to
    # restore; files that do not are uncommitted work.
    # Files that differ from the remote cannot be classified. A revert that rolls back the
    # working tree leaves hundreds of stale files that are byte-for-byte indistinguishable
    # from genuine uncommitted edits, so no comparison can tell "this is the rollback" from
    # "this is work I have not committed yet". An earlier version refused to repair in that
    # state, which made the repair unusable in exactly the case it is needed for.
    #
    # So: do not classify. Copy everything that differs somewhere safe, then repair. The
    # rollback case is fixed, and the uncommitted-work case is recoverable from the backup
    # rather than silently destroyed.
    DIFFERING=$(git diff --name-only "$REMOTE_SHA" 2>/dev/null | grep -v -E '\.db-(wal|shm)$')
    N_DIFF=$(printf '%s\n' "$DIFFERING" | grep -c . || true)
    if [ "${N_DIFF:-0}" != "0" ]; then
        BACKUP="$(git rev-parse --git-dir)/pre_repair_$(date -u +%Y%m%dT%H%M%SZ)"
        mkdir -p "$BACKUP"
        printf '%s\n' "$DIFFERING" | while IFS= read -r f; do
            [ -z "$f" ] && continue
            [ -f "$f" ] || continue
            mkdir -p "$BACKUP/$(dirname "$f")"
            cp -p "$f" "$BACKUP/$f" 2>/dev/null || true
        done
        echo ">>> $N_DIFF file(s) differ from the remote and cannot be told apart from"
        echo "    uncommitted work, so all of them were copied to:"
        echo "        $BACKUP"
        echo "    Nothing is lost either way. Delete that directory once you are satisfied."
    fi
    git reset --mixed origin/main >/dev/null 2>&1 || fail "git reset failed; nothing was changed."
    git checkout HEAD -- . 2>/dev/null || true
    rm -f data/market_intel.db-wal data/market_intel.db-shm
    ok "Repaired: HEAD is now $(git rev-parse --short HEAD), working tree restored."
    [ -z "$(git status --porcelain)" ] && ok "Working tree is clean."
    exit 0
fi

# Neither an ancestor nor a descendant: genuinely diverged. Never auto-fix this.
fail "DIVERGED: local and remote each hold commits the other does not.
    This is never auto-repaired. Inspect with:
        git log --oneline origin/main..HEAD   (local only)
        git log --oneline HEAD..origin/main   (remote only)
    Then merge or rebase deliberately."
