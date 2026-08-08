#!/usr/bin/env bash
#
# Solr lifecycle for local development.
#
# Runs a pinned Solr 9.x tarball from a project-local directory rather than Docker or
# Homebrew. Reasons: Homebrew only carries 9.x's neighbours (8.11 and 10.0), and Solr 9 is
# what essentially all documentation, tutorials, and production e-commerce search target.
# A tarball also means no install step, no daemon, and `make clean` genuinely cleans.
#
# Data lives in .solr/home (gitignored), separate from the extracted distribution, so you
# can wipe the index without re-downloading 200MB.
#
# Usage: scripts/solr.sh {install|start|stop|restart|status|create|recreate|delete|logs}

set -euo pipefail

SOLR_VERSION="${SOLR_VERSION:-9.10.1}"
SOLR_PORT="${SOLR_PORT:-8983}"
CORE="${SOLR_CORE:-prism_catalog}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOLR_BASE="$REPO_ROOT/.solr"
SOLR_DIST="$SOLR_BASE/solr-$SOLR_VERSION"
SOLR_HOME="$SOLR_BASE/home"
CONFIGSET="$REPO_ROOT/solr/configsets/$CORE"
MIRROR="https://archive.apache.org/dist/solr/solr/$SOLR_VERSION/solr-$SOLR_VERSION.tgz"

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m==>\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m==>\033[0m %s\n' "$*" >&2; exit 1; }

ensure_java() {
  if ! command -v java >/dev/null 2>&1; then
    if [[ -x /usr/libexec/java_home ]]; then
      JAVA_HOME="$(/usr/libexec/java_home -v 17 2>/dev/null || /usr/libexec/java_home)"
      export JAVA_HOME
      export PATH="$JAVA_HOME/bin:$PATH"
    fi
  fi
  command -v java >/dev/null 2>&1 || die "Java 11+ required and not found on PATH."
}

cmd_install() {
  if [[ -x "$SOLR_DIST/bin/solr" ]]; then
    log "Solr $SOLR_VERSION already installed at $SOLR_DIST"
    return
  fi
  mkdir -p "$SOLR_BASE"
  local tgz="$SOLR_BASE/solr-$SOLR_VERSION.tgz"
  if [[ ! -f "$tgz" ]]; then
    log "Downloading Solr $SOLR_VERSION (~200MB)"
    curl -fL --progress-bar -o "$tgz.partial" "$MIRROR"
    mv "$tgz.partial" "$tgz"
  fi
  log "Extracting"
  tar -xzf "$tgz" -C "$SOLR_BASE"
  [[ -x "$SOLR_DIST/bin/solr" ]] || die "Extraction did not produce $SOLR_DIST/bin/solr"
  log "Solr $SOLR_VERSION installed"
}

# A Solr home needs a solr.xml; cores are auto-discovered from any subdirectory containing
# core.properties. Creating cores on disk rather than via `bin/solr create` avoids the CLI
# flag churn between 9.x point releases.
ensure_home() {
  mkdir -p "$SOLR_HOME"
  if [[ ! -f "$SOLR_HOME/solr.xml" ]]; then
    cp "$SOLR_DIST/server/solr/solr.xml" "$SOLR_HOME/solr.xml"
  fi
}

# Is the core currently loaded by the running Solr? Distinct from "exists on disk": Solr
# only discovers core.properties at startup, so a core created on disk afterwards is
# unknown to the running instance and RELOAD on it fails.
core_loaded() {
  curl -sf --max-time 5 \
    "http://localhost:$SOLR_PORT/solr/admin/cores?action=STATUS&core=$CORE&wt=json" 2>/dev/null \
    | grep -q "\"instanceDir\""
}

cmd_create() {
  [[ -d "$CONFIGSET/conf" ]] || die "No configset at $CONFIGSET/conf"
  cmd_install
  ensure_home

  local core_dir="$SOLR_HOME/$CORE"
  mkdir -p "$core_dir/conf" "$core_dir/data"
  cp -R "$CONFIGSET/conf/." "$core_dir/conf/"
  log "Config synced from $CONFIGSET/conf"

  if ! is_running; then
    # Offline: core.properties is enough — Solr auto-discovers it on next start.
    [[ -f "$core_dir/core.properties" ]] || printf 'name=%s\n' "$CORE" > "$core_dir/core.properties"
    log "Core '$CORE' staged on disk; it loads when Solr starts"
    return
  fi

  if core_loaded; then
    log "Reloading core '$CORE' to pick up config changes"
    curl -sf "http://localhost:$SOLR_PORT/solr/admin/cores?action=RELOAD&core=$CORE" >/dev/null \
      && log "Reloaded" \
      || die "Reload failed — run 'scripts/solr.sh logs' (usually a schema.xml error)"
    return
  fi

  # Running but core not loaded. CoreAdmin CREATE refuses if core.properties already
  # exists, so let Solr write it.
  rm -f "$core_dir/core.properties"
  log "Registering core '$CORE' with the running Solr"
  local body
  body=$(curl -s "http://localhost:$SOLR_PORT/solr/admin/cores?action=CREATE&name=$CORE&instanceDir=$CORE&config=solrconfig.xml&schema=schema.xml&wt=json")
  if grep -q '"error"' <<<"$body"; then
    printf '%s\n' "$body" | head -c 900 >&2
    die "Core creation failed (usually a schema.xml error) — see above and 'scripts/solr.sh logs'"
  fi
  log "Core '$CORE' created"
}

cmd_recreate() {
  cmd_stop || true
  log "Wiping core '$CORE' data"
  rm -rf "${SOLR_HOME:?}/$CORE"
  cmd_create
  cmd_start
}

cmd_delete() {
  cmd_stop || true
  rm -rf "${SOLR_HOME:?}/$CORE"
  log "Core '$CORE' deleted"
}

is_running() {
  curl -sf --max-time 3 "http://localhost:$SOLR_PORT/solr/admin/info/system" >/dev/null 2>&1
}

cmd_start() {
  ensure_java
  cmd_install
  ensure_home
  if is_running; then
    log "Solr already running on port $SOLR_PORT"
    return
  fi
  log "Starting Solr on port $SOLR_PORT (home: $SOLR_HOME)"
  SOLR_HOME="$SOLR_HOME" "$SOLR_DIST/bin/solr" start -p "$SOLR_PORT" -Dsolr.modules=analysis-extras
  for _ in $(seq 1 30); do
    if is_running; then
      log "Solr up: http://localhost:$SOLR_PORT/solr/#/"
      return
    fi
    sleep 1
  done
  die "Solr did not come up within 30s — see 'scripts/solr.sh logs'"
}

cmd_stop() {
  ensure_java
  if [[ ! -x "$SOLR_DIST/bin/solr" ]]; then
    warn "Solr not installed; nothing to stop"
    return
  fi
  log "Stopping Solr on port $SOLR_PORT"
  "$SOLR_DIST/bin/solr" stop -p "$SOLR_PORT" || true
}

cmd_status() {
  if is_running; then
    local n
    n=$(curl -sf "http://localhost:$SOLR_PORT/solr/$CORE/select?q=*:*&rows=0&wt=json" 2>/dev/null \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["response"]["numFound"])' 2>/dev/null || echo "core not found")
    log "Solr running on :$SOLR_PORT — core '$CORE' docs: $n"
  else
    warn "Solr not running on :$SOLR_PORT"
    return 1
  fi
}

cmd_logs() {
  local f="$SOLR_DIST/server/logs/solr.log"
  [[ -f "$f" ]] || die "No log file at $f"
  tail -n "${LINES:-100}" -f "$f"
}

case "${1:-}" in
  install)  cmd_install ;;
  start)    cmd_start ;;
  stop)     cmd_stop ;;
  restart)  cmd_stop; cmd_start ;;
  status)   cmd_status ;;
  create)   cmd_create ;;
  recreate) cmd_recreate ;;
  delete)   cmd_delete ;;
  logs)     cmd_logs ;;
  *)        die "Usage: $0 {install|start|stop|restart|status|create|recreate|delete|logs}" ;;
esac
