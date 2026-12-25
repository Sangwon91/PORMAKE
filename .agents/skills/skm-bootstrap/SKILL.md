---
name: skm-bootstrap
description: Every conversation must use this skill before handling the first request. Check this project before the first request, and before every later user turn while setup is unfinished.
---

# skm bootstrap

1. Run the exact POSIX block below once before the first request, even if skm is installed.
   Repeat on later user turns only while setup is unfinished. The block runs `sync` itself.
   Read stdout and stderr in full.
2. If `skm-refresh` was available at conversation start, use it **every turn** before
   handling the request, including this turn. Reuse its result if already run this turn.
   Bootstrap repairs setup. It does not replace the `skm-refresh` skill.
   A user's request not to modify files does not change this. Follow the refresh
   skill's rules for managed changes and skip the setup commit in that conversation.
   Respect explicit restrictions on particular operations such as global installs
   or recording notices. Say what could not be checked.
3. If `sync` first linked `skm-refresh` this turn, use it after restart.
   A readable link does not make a skill available in the current session.

## Tell the user what needs a decision

Use a successful refresh result for current project offers. Ask once per offer,
even if `sync` also showed it. Do not revive offers missing from that result.

If refresh is unavailable or failed, relay each project offer actually printed by
`sync` this turn, including the affected selection, replacement if shown, available
choices and how to choose in `skm`. Mention any failure or hold and its reason.
Never infer a key or take action from display text. Deferring, declining or keeping
a selection does not authorize installing an archived bundle. Recheck current
choices after restart. Leave decisions and announcement receipts to `skm` or
`skm-refresh`. A project offer and a machine announcement have separate records.

When links change, pass on skm's agent-specific restart notice. Otherwise skip
the restart prompt. Continue unrelated work. Only wait for restart on work that
requires a newly linked skill.

## Read the setup result

- `ready` confirms local setup. Neither readiness nor unchanged links prove
  freshness or delivery of notices.
- `pending` means another attempt is in progress. Do not start a competing install.
- `quiet` suppresses the installation failure notice and access question only.
- For `failed reason=install-failed`, report the cause and ask once whether to
  connect GitHub/SSH access or mute notices and frequent retries for seven days.
  Do not repeat a pending question. Only after an explicit choice rerun the block
  with `SKM_BOOTSTRAP_ACTION=defer` to mute or `SKM_BOOTSTRAP_ACTION=resume` to resume.
  Local Git metadata stores the choice. Muted retries occur every six hours.
- Report failures on each affected turn except as covered by `quiet`. For Git metadata,
  lock, local safety or sync errors, give the actual reason without the access question.
  Never request credentials or edit global agent configuration. Once available, use
  `skm-refresh` for target-specific policy commands and JSON notice decisions.

## Commit only verified setup files

After successful first setup in Git, inspect only the three paths below. They are
the complete allowlist for staging. Preserve unrelated staged and unstaged changes.
Never include user edits. Specifically, never stage any other path, including `skm-refresh`
or other skill links.

Commit only matching, newly generated untracked files or a standard bootstrap
just upgraded by skm. Use a path-limited commit with message `Set up project skills`.
Do not push. If identity, permissions or the request prevent a commit, explain the
remaining step once.

## Environment and setup block

The project uses Git and a POSIX shell. The three project-owned paths are:

- `.agents/skills.toml` (selection)
- `.agents/skills/skm-bootstrap/SKILL.md` (this file)
- `.claude/skills` (relative link, stage with `git add -f -- .claude/skills`)

The block checks the nearest project, installs skm if needed and verifies the
local refresh link. Run it from the working directory without editing it.

```sh
set -eu
if [ "${SKM_NO_BASICS:-}" = 1 ]; then exit 0; fi
git_root=$(git rev-parse --show-toplevel 2>/dev/null) || exit 0
project=$(pwd -P)
while [ ! -f "$project/.agents/skills.toml" ] && [ "$project" != "$git_root" ]; do
  project=$(dirname "$project")
done
[ -f "$project/.agents/skills.toml" ] || exit 0
cd "$project"
umask 077
policy=$(git rev-parse --git-path .skm-bootstrap-policy)
lock="$policy.install-lock"
now=$(date +%s)
number() { case "$1" in ''|*[!0-9]*) return 1;; esac; [ "${#1}" -le 12 ]; }
number "$now" || { printf 'skm bootstrap: invalid clock\n' >&2; exit 1; }
# Git's expected-old-value update supplies atomic ownership without Python or flock.
project_id=$(printf '%s\n' "$project" | git hash-object --stdin)
policy_ref="refs/skm-bootstrap/policy-lock/$project_id"
install_ref="refs/skm-bootstrap/install-lock/$project_id"
lease=$(mktemp "$policy.lease.XXXXXX") || exit 1
nonce=${lease##*/}
birth=$(LC_ALL=C ps -p "$$" -o lstart=) || exit 1
token=$(printf '%s\n%s\n%s\n%s\n' "$$" "$now" "$nonce" "$birth" | git hash-object -w --stdin) || exit 1
rm "$lease"
zero=$(printf '%s' "$token" | tr '0123456789abcdef' '0000000000000000')
policy_owned=0
install_owned=0
release_policy() {
  if [ "$policy_owned" = 1 ]; then
    git update-ref --no-deref -d "$policy_ref" "$token" 2>/dev/null || :
    policy_owned=0
  fi
}
release() {
  release_policy
  if [ "$install_owned" = 1 ]; then
    git update-ref --no-deref -d "$install_ref" "$token" 2>/dev/null || :
  fi
}
trap release EXIT
trap 'exit 1' HUP INT TERM
acquire() {
  for attempt in 1 2 3 4 5 6 7 8; do
  old=$(git rev-parse --verify "$1" 2>/dev/null || :)
  if [ -n "$old" ]; then
    size=$(git cat-file -s "$old" 2>/dev/null || :)
    if number "$size" && [ "$size" -le 256 ]; then
      owner=$(git cat-file blob "$old" 2>/dev/null | sed -n '1p')
      owner_birth=$(git cat-file blob "$old" 2>/dev/null | sed -n '4p')
      current_birth=$(LC_ALL=C ps -p "$owner" -o lstart= 2>/dev/null || :)
      if number "$owner" && [ "$owner" -gt 1 ] && kill -0 "$owner" 2>/dev/null && { [ -z "$owner_birth" ] || [ "$owner_birth" = "$current_birth" ]; }; then return 1; fi
    fi
  else old=$zero
  fi
  update_log=$(mktemp "$policy.ref.XXXXXX") || return 2
  if git update-ref --no-deref "$1" "$token" "$old" 2>"$update_log"; then
    rm "$update_log"; return 0
  fi
  current=$(git rev-parse --verify "$1" 2>/dev/null || :)
  ref_lock=$(git rev-parse --git-path "$1.lock")
  if { [ -n "$current" ] && [ "$current" != "$old" ]; } || { [ -f "$ref_lock" ] && [ ! -L "$ref_lock" ] && [ -z "$(find "$ref_lock" -mmin +1 -print 2>/dev/null)" ]; }; then
    rm "$update_log"; return 1
  fi
  if [ "$attempt" -lt 8 ]; then rm "$update_log"; continue; fi
  cat "$update_log" >&2; rm "$update_log"
  printf 'skm bootstrap: status=failed reason=local-lock-write-failed\n' >&2
  return 2
  done
}
if acquire "$policy_ref"; then policy_owned=1
else
  code=$?
  [ "$code" = 1 ] || exit 1
  if [ "${SKM_BOOTSTRAP_ACTION:-refresh}" != refresh ]; then
    printf 'skm bootstrap: policy change is busy; try the command again\n' >&2; exit 1
  fi
  printf 'skm bootstrap: status=pending\n'; exit 0
fi
write_policy() {
  [ ! -L "$policy" ] || { printf 'skm bootstrap: unsafe policy symlink\n' >&2; return 1; }
  temporary=$(mktemp "$policy.XXXXXX") || return 1
  printf '1\n%s\n%s\n%s\n%s\n' "$created" "$expiry" "$interval" "$next" > "$temporary"
  if [ -L "$policy" ]; then rm "$temporary"; return 1; fi
  mv "$temporary" "$policy"
}
valid=0
if [ -f "$policy" ] && [ ! -L "$policy" ] && [ "$(wc -c < "$policy")" -le 512 ]; then
  schema=$(sed -n '1p' "$policy")
  created=$(sed -n '2p' "$policy")
  expiry=$(sed -n '3p' "$policy")
  interval=$(sed -n '4p' "$policy")
  next=$(sed -n '5p' "$policy")
  if [ "$schema" = 1 ] && number "$created" && number "$expiry" && number "$interval" && number "$next" && [ "$(wc -l < "$policy" | tr -d ' ')" = 5 ]; then
    duration=$((expiry - created))
    if [ "$duration" -ge 3600 ] && [ "$duration" -le 2592000 ] && [ "$interval" -ge 300 ] && [ "$interval" -le 86400 ] && [ "$interval" -le "$duration" ] && [ "$next" -ge "$created" ] && [ "$next" -le "$((expiry + interval))" ]; then valid=1; fi
  fi
fi
case "${SKM_BOOTSTRAP_ACTION:-refresh}" in
  defer)
    duration=${SKM_BOOTSTRAP_FOR_SECONDS:-604800}
    interval=${SKM_BOOTSTRAP_INTERVAL_SECONDS:-21600}
    number "$duration" && number "$interval" || exit 2
    [ "$duration" -ge 3600 ] && [ "$duration" -le 2592000 ] && [ "$interval" -ge 300 ] && [ "$interval" -le 86400 ] && [ "$interval" -le "$duration" ] || exit 2
    created=$now; expiry=$((now + duration)); next=$((now + interval))
    write_policy || exit 1
    printf 'skm bootstrap: status=quiet quiet_until=%s next_attempt_at=%s\n' "$expiry" "$next"
    exit 0;;
  resume)
    [ ! -L "$policy" ] || exit 1
    if [ -f "$policy" ]; then rm "$policy"; fi
    printf 'skm bootstrap: status=resumed\n'; exit 0;;
  refresh|status) :;;
  *) printf 'skm bootstrap: unknown action\n' >&2; exit 2;;
esac
quiet=0
if [ "$valid" = 1 ] && [ "$now" -ge "$created" ] && [ "$now" -lt "$expiry" ]; then quiet=1; fi
if [ "${SKM_BOOTSTRAP_ACTION:-}" = status ] || { [ "$quiet" = 1 ] && [ "$now" -lt "$next" ]; }; then
  if [ "$quiet" = 1 ]; then
    printf 'skm bootstrap: status=quiet quiet_until=%s next_attempt_at=%s\n' "$expiry" "$next"
  else printf 'skm bootstrap: status=normal\n'; fi
  exit 0
fi
if [ "$quiet" = 1 ]; then next=$((now + interval)); write_policy || exit 1; fi
policy_revision=
if [ -f "$policy" ] && [ ! -L "$policy" ]; then policy_revision=$(git hash-object "$policy"); fi
release_policy
if acquire "$install_ref"; then install_owned=1
else
  code=$?
  [ "$code" = 1 ] || exit 1
  printf 'skm bootstrap: status=pending\n'; exit 0
fi
# Migrate only old shell locks while holding the new atomic installation lease.
if [ -e "$lock" ] || [ -L "$lock" ]; then
  if [ -L "$lock" ] || [ ! -d "$lock" ] || [ -L "$lock/owner" ] || { [ -e "$lock/owner" ] && [ ! -f "$lock/owner" ]; }; then
    printf 'skm bootstrap: unsafe installation lock\n' >&2; exit 1
  fi
  if [ -f "$lock/owner" ]; then
    [ "$(wc -c < "$lock/owner")" -le 256 ] || { printf 'skm bootstrap: invalid lock owner\n' >&2; exit 1; }
    owner=$(sed -n '1p' "$lock/owner")
    if number "$owner" && [ "$owner" -gt 1 ] && kill -0 "$owner" 2>/dev/null; then
      printf 'skm bootstrap: status=pending\n'; exit 0
    fi
    rm "$lock/owner"
  elif [ -z "$(find "$lock" -maxdepth 0 -mmin +30 -print 2>/dev/null)" ]; then
    printf 'skm bootstrap: status=pending\n'; exit 0
  fi
  rmdir "$lock" || { printf 'skm bootstrap: installation lock has unknown files\n' >&2; exit 1; }
fi
if ! command -v skm >/dev/null 2>&1; then
  if ! command -v uv >/dev/null 2>&1; then
    printf 'skm bootstrap: uv is unavailable\n' >&2; exit 1
  fi
  # Probe before installing so uv is called exactly once per attempt. Order: original SSH,
  # original HTTPS, then the read-only mirror only if both original probes were denied
  # (missing repository or authentication). Network errors never move to the mirror.
  denied=1
  probe() {
    probe_err=$(GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -oBatchMode=yes -oConnectTimeout=10}" \
      git ls-remote "$1" HEAD 2>&1 >/dev/null) && return 0
    probe_err=$(printf '%s' "$probe_err" | tr '[:upper:]' '[:lower:]')
    case "$probe_err" in *"could not resolve host"*|*"temporary failure in name resolution"*|*"name or service not known"*|*"connection refused"*|*"timed out"*|*"network is unreachable"*|*"no route to host"*|*"failed to connect"*|*"couldn't connect"*|*"connection reset"*|*"connection closed"*) denied=0; return 1;; esac
    case "$probe_err" in *"repository not found"*|*"' not found"*|*"permission denied ("*|*"authentication failed"*|*"could not read username"*|*"could not read password"*|*"host key verification failed"*|*"does not appear to be a git repository"*|*"' does not exist"*|*"returned error: 401"*|*"returned error: 403"*|*"returned error: 404"*) return 1;; esac
    denied=0; return 1
  }
  install_url="git+https://github.com/dartworklabs/agent-skill-manager.git"
  if probe git@github.com:dartworklabs/agent-skill-manager.git; then install_url="git+ssh://git@github.com/dartworklabs/agent-skill-manager.git"
  elif probe https://github.com/dartworklabs/agent-skill-manager.git; then :
  elif [ "$denied" = 1 ]; then
    if probe git@github.com:bet-lab/agent-skill-manager.git; then install_url="git+ssh://git@github.com/bet-lab/agent-skill-manager.git"
    elif probe https://github.com/bet-lab/agent-skill-manager.git; then install_url="git+https://github.com/bet-lab/agent-skill-manager.git"
    fi
  fi
  install_log=$(mktemp "$policy.install.XXXXXX") || exit 1
  if GIT_TERMINAL_PROMPT=0 uv tool install "$install_url" </dev/null >"$install_log" 2>&1; then
    cat "$install_log"; rm "$install_log"
  else
    if [ "$quiet" = 1 ]; then
      rm "$install_log"
      printf 'skm bootstrap: status=quiet quiet_until=%s next_attempt_at=%s reason=install-failed\n' "$expiry" "$next"
      exit 0
    fi
    cat "$install_log" >&2; rm "$install_log"
    printf 'skm bootstrap: status=failed reason=install-failed\n' >&2; exit 1
  fi
fi
SKM_BOOTSTRAP_AUTO=1 skm sync
if [ ! -r .agents/skills/skm-refresh/SKILL.md ]; then
  printf 'skm bootstrap: skm-refresh is unavailable after sync\n' >&2; exit 1
fi
if acquire "$policy_ref"; then
  policy_owned=1
  if [ -f "$policy" ] && [ ! -L "$policy" ] && [ "$(git hash-object "$policy")" = "$policy_revision" ]; then rm "$policy"; fi
fi
printf 'skm bootstrap: status=ready\n'

```
