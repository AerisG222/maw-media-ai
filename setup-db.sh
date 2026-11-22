#!/usr/bin/env bash
# =============================================================================
# setup-db.sh
# Starts a Postgres + pgvector container via Podman and applies the schema.
#
# Usage:
#   ./setup-db.sh            # start container + apply schema
#   ./setup-db.sh start      # start an already-created container
#   ./setup-db.sh stop       # stop the container (data is preserved)
#   ./setup-db.sh destroy    # stop + delete container AND volume (all data lost)
#   ./setup-db.sh logs       # tail container logs
#   ./setup-db.sh psql       # open an interactive psql session
#   ./setup-db.sh backup     # dump the database to a timestamped .dump file
#                            # Override output dir: BACKUP_DIR=/path ./setup-db.sh backup
#   ./setup-db.sh upgrade 19 # move the data to a new Postgres major version
#   ./setup-db.sh upgrade-rollback  # undo an upgrade, back to the old container
#   ./setup-db.sh upgrade-cleanup   # delete the old container + old data dir
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration — edit these or override via environment variables
# ---------------------------------------------------------------------------
CONTAINER_NAME="${CONTAINER_NAME:-face_scanner_db}"
VOLUME_NAME="${VOLUME_NAME:-face_scanner_pgdata}"
PG_MAJOR="${PG_MAJOR:-19}"         # major version for NEW containers (see `upgrade`)
PG_IMAGE_REPO="${PG_IMAGE_REPO:-docker.io/pgvector/pgvector}"
PG_IMAGE_SUFFIX="${PG_IMAGE_SUFFIX:-trixie}"
PG_IMAGE="${PG_IMAGE:-${PG_IMAGE_REPO}:pg${PG_MAJOR}-${PG_IMAGE_SUFFIX}}"
PG_PORT="${PG_PORT:-5433}"          # host port — 5433 avoids conflict with any local pg
PG_DB="${PG_DB:-face_scanner}"
PG_USER="${PG_USER:-face_scanner}"
PG_PASSWORD="${PG_PASSWORD:-face_scanner_secret}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCHEMA_FILE="${SCRIPT_DIR}/schema.sql"

DSN="postgresql://${PG_USER}:${PG_PASSWORD}@localhost:${PG_PORT}/${PG_DB}"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
info()  { echo "  [INFO]  $*"; }
ok()    { echo "  [OK]    $*"; }
err()   { echo "  [ERROR] $*" >&2; exit 1; }

require_podman() {
    command -v podman &>/dev/null || err "podman is not installed or not in PATH."
}

require_psql() {
    command -v psql &>/dev/null || {
        echo ""
        echo "  [WARN]  psql not found. Schema will not be applied automatically."
        echo "          Install it with:  sudo apt install postgresql-client"
        echo "          Then run manually: psql '${DSN}' -f schema.sql"
        echo ""
        return 1
    }
    return 0
}

container_exists() {
    podman container exists "${CONTAINER_NAME}" 2>/dev/null
}

container_running() {
    [[ "$(podman inspect --format '{{.State.Status}}' "${CONTAINER_NAME}" 2>/dev/null)" == "running" ]]
}

wait_for_postgres() {
    local container="${1:-${CONTAINER_NAME}}"
    local attempts=30
    info "Waiting for Postgres to be ready…"
    for i in $(seq 1 $attempts); do
        # -h 127.0.0.1: on first start the entrypoint runs a temporary,
        # socket-only server while it initialises, then restarts. Probing over
        # TCP only succeeds once the real server is up.
        if podman exec "${container}" pg_isready -h 127.0.0.1 -U "${PG_USER}" -d "${PG_DB}" &>/dev/null; then
            ok "Postgres is ready."
            return 0
        fi
        sleep 1
    done
    err "Postgres did not become ready after ${attempts}s. Check logs: $0 logs"
}

create_container() {
    local image="$1"
    info "Creating container '${CONTAINER_NAME}' from ${image}…"
    podman run -d \
        --name "${CONTAINER_NAME}" \
        --volume "${VOLUME_NAME}:/var/lib/postgresql:Z" \
        --publish "127.0.0.1:${PG_PORT}:5432" \
        --env "POSTGRES_DB=${PG_DB}" \
        --env "POSTGRES_USER=${PG_USER}" \
        --env "POSTGRES_PASSWORD=${PG_PASSWORD}" \
        --restart unless-stopped \
        "${image}"
}

# PG_MAJOR baked into a container's (or image's) environment.
pg_major_of() {
    podman inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$1" \
        | sed -n 's/^PG_MAJOR=//p'
}

# Run SQL in the main container; unaligned, tuples only.
psql_exec() {
    podman exec "${CONTAINER_NAME}" \
        psql -U "${PG_USER}" -d "${PG_DB}" -X -At -v ON_ERROR_STOP=1 -c "$1"
}

# Exact row count of every table, one "schema.table count" per line.
table_counts() {
    psql_exec "
        SELECT table_schema || '.' || table_name || ' ' ||
               (xpath('/row/c/text()', query_to_xml(
                   format('SELECT count(*) AS c FROM %I.%I', table_schema, table_name),
                   false, true, '')))[1]::text
        FROM information_schema.tables
        WHERE table_type = 'BASE TABLE'
          AND table_schema NOT IN ('pg_catalog', 'information_schema')
        ORDER BY 1"
}

# Non-system roles with their attributes and memberships, one per line.
role_list() {
    psql_exec "
        SELECT r.rolname || ' ' || concat_ws(',',
                   CASE WHEN r.rolsuper      THEN 'super'       END,
                   CASE WHEN r.rolcanlogin   THEN 'login'       END,
                   CASE WHEN r.rolcreaterole THEN 'createrole'  END,
                   CASE WHEN r.rolcreatedb   THEN 'createdb'    END,
                   CASE WHEN r.rolreplication THEN 'replication' END,
                   CASE WHEN r.rolbypassrls  THEN 'bypassrls'   END) ||
               ' in:' || coalesce((SELECT string_agg(g.rolname, ',' ORDER BY g.rolname)
                                   FROM pg_auth_members m JOIN pg_roles g ON g.oid = m.roleid
                                   WHERE m.member = r.oid), '')
        FROM pg_roles r
        WHERE r.rolname !~ '^pg_'
        ORDER BY 1"
}

# Containers left behind by `upgrade`, named <CONTAINER_NAME>_pg<major>.
old_containers() {
    podman ps -a --format '{{.Names}}' | grep -E "^${CONTAINER_NAME}_pg[0-9]+$" || true
}

# Create an empty Postgres <major> cluster at /var/lib/postgresql/<major>/docker
# in the volume. The 18+ entrypoint refuses to initdb when it can see another
# major's data beside it (/var/lib/postgresql/*/docker), which is exactly the
# layout during an upgrade. So initialise in a throwaway container that mounts
# only the <major> subdirectory; once PG_VERSION exists the entrypoint skips
# that check, and the real container can mount the whole volume as usual.
init_cluster() {
    local major="$1" image="$2"
    local helper="${CONTAINER_NAME}_init"
    info "Initialising an empty Postgres ${major} cluster in volume '${VOLUME_NAME}'…"
    podman run --rm --user root --security-opt label=disable \
        --volume "${VOLUME_NAME}:/var/lib/postgresql" \
        --entrypoint mkdir "${image}" -p "/var/lib/postgresql/${major}"
    podman rm -f "${helper}" &>/dev/null || true
    podman run -d --name "${helper}" --security-opt label=disable \
        --mount "type=volume,source=${VOLUME_NAME},destination=/var/lib/postgresql/${major},subpath=${major}" \
        --env "POSTGRES_DB=${PG_DB}" \
        --env "POSTGRES_USER=${PG_USER}" \
        --env "POSTGRES_PASSWORD=${PG_PASSWORD}" \
        "${image}" >/dev/null
    wait_for_postgres "${helper}"
    podman stop "${helper}" >/dev/null
    podman rm "${helper}" >/dev/null
}

# Delete /var/lib/postgresql/<major> from the volume. Uses a throwaway
# container with SELinux labelling disabled, so the volume's label (owned by
# whichever container last mounted it with :Z) is left alone.
remove_major_dir() {
    local major="$1" image="$2"
    [[ "${major}" =~ ^[0-9]+$ ]] || err "remove_major_dir: bad major '${major}'"
    info "Removing /var/lib/postgresql/${major} from volume '${VOLUME_NAME}'…"
    podman run --rm --user root --security-opt label=disable \
        --volume "${VOLUME_NAME}:/var/lib/postgresql" \
        --entrypoint rm "${image}" -rf "/var/lib/postgresql/${major}"
}

# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

cmd_start() {
    require_podman

    if container_running; then
        ok "Container '${CONTAINER_NAME}' is already running."
        print_env
        return
    fi

    if container_exists; then
        info "Starting existing container '${CONTAINER_NAME}'…"
        podman start "${CONTAINER_NAME}"
        wait_for_postgres
        print_env
        return
    fi

    info "Pulling image ${PG_IMAGE}…"
    podman pull "${PG_IMAGE}"

    info "Creating volume '${VOLUME_NAME}'…"
    podman volume create "${VOLUME_NAME}" &>/dev/null || true

    create_container "${PG_IMAGE}"

    wait_for_postgres
    apply_schema
    print_env
}

cmd_stop() {
    require_podman
    if container_exists; then
        info "Stopping container '${CONTAINER_NAME}'…"
        podman stop "${CONTAINER_NAME}"
        ok "Container stopped. Data is preserved in volume '${VOLUME_NAME}'."
    else
        info "Container '${CONTAINER_NAME}' does not exist."
    fi
}

cmd_destroy() {
    require_podman
    echo ""
    echo "  WARNING: This will permanently delete the container AND all data."
    read -rp "  Type 'yes' to confirm: " confirm
    [[ "${confirm}" == "yes" ]] || { info "Aborted."; exit 0; }

    podman stop "${CONTAINER_NAME}" 2>/dev/null || true
    podman rm   "${CONTAINER_NAME}" 2>/dev/null || true
    podman volume rm "${VOLUME_NAME}" 2>/dev/null || true
    ok "Container and volume deleted."
}

cmd_logs() {
    require_podman
    podman logs -f "${CONTAINER_NAME}"
}

cmd_psql() {
    require_podman
    container_running || err "Container '${CONTAINER_NAME}' is not running. Run: $0 start"
    podman exec -it "${CONTAINER_NAME}" \
        psql -U "${PG_USER}" -d "${PG_DB}"
}

cmd_backup() {
    require_podman
    container_running || err "Container '${CONTAINER_NAME}' is not running. Run: $0 start"

    local backup_dir="${BACKUP_DIR:-${SCRIPT_DIR}/backups}"
    mkdir -p "${backup_dir}"

    local timestamp
    timestamp="$(date +%Y%m%d_%H%M%S)"
    local backup_file="${backup_dir}/${PG_DB}_${timestamp}.dump"

    info "Backing up '${PG_DB}' to ${backup_file}…"
    podman exec "${CONTAINER_NAME}" \
        pg_dump -U "${PG_USER}" -d "${PG_DB}" --format=custom \
        > "${backup_file}"

    LAST_BACKUP_FILE="${backup_file}"
    local size
    size="$(du -h "${backup_file}" | cut -f1)"
    ok "Backup complete: ${backup_file} (${size})"
    echo ""
    echo "  To restore:"
    echo "    podman exec -i ${CONTAINER_NAME} pg_restore -U ${PG_USER} -d ${PG_DB} --clean < ${backup_file}"
    echo ""
}

# ---------------------------------------------------------------------------
# Major-version upgrade
#
# Strategy: dump + restore into a fresh cluster on the new image, rather than
# pg_upgrade. pg_upgrade needs the old AND new server binaries (plus pgvector
# for both) in one container, which no published image provides; dump/restore
# needs nothing extra, rebuilds every index from scratch, and at this database's
# size (a few GB) takes minutes.
#
# The images keep each major's cluster in its own subdirectory of the volume
# (PGDATA=/var/lib/postgresql/<major>/docker), so the new cluster sits beside
# the old one and the old data is never modified:
#
#   1. pull the new image (before touching anything)
#   2. record exact row counts, then take a normal `backup` dump, plus the
#      roles (pg_dumpall --globals-only) since those are cluster-wide
#   3. stop the container and rename it <name>_pg<old>   (kept for rollback)
#   4. create <name> from the new image on the same volume and port
#   5. replay the roles, pg_restore the dump, ANALYZE, then compare roles and
#      row counts against step 2
#
# Afterwards: `upgrade-rollback` returns to the old container, or
# `upgrade-cleanup` deletes the old container and its data directory.
# ---------------------------------------------------------------------------

upgrade_failed_hint() {
    local rc=$?
    if [[ ${rc} -ne 0 && -n "${UPGRADE_OLD_CONTAINER:-}" ]]; then
        echo "" >&2
        echo "  The upgrade did not finish. The old data is untouched in" >&2
        echo "  container '${UPGRADE_OLD_CONTAINER}'. To go back to it:" >&2
        echo "      $0 upgrade-rollback" >&2
        echo "" >&2
    fi
}

cmd_upgrade() {
    local new_major="${1:-}"
    [[ "${new_major}" =~ ^[0-9]+$ ]] || err "Usage: $0 upgrade <new-major-version>   e.g. $0 upgrade 19"
    require_podman
    container_exists || err "Container '${CONTAINER_NAME}' does not exist. Nothing to upgrade."

    local leftover
    leftover="$(old_containers)"
    [[ -z "${leftover}" ]] || err "A previous upgrade's container still exists (${leftover//$'\n'/, }). Run '$0 upgrade-cleanup' (keep the new version) or '$0 upgrade-rollback' first."

    local old_major old_image new_image
    old_major="$(pg_major_of "${CONTAINER_NAME}")"
    old_image="$(podman inspect --format '{{.ImageName}}' "${CONTAINER_NAME}")"
    [[ -n "${old_major}" ]] || err "Could not read PG_MAJOR from container '${CONTAINER_NAME}'."
    (( new_major > old_major )) || err "Container is already on Postgres ${old_major}; target ${new_major} is not newer."
    new_image="${PG_IMAGE_REPO}:pg${new_major}-${PG_IMAGE_SUFFIX}"

    echo ""
    echo "  Upgrade '${CONTAINER_NAME}': Postgres ${old_major} -> ${new_major}"
    echo "      from ${old_image}"
    echo "      to   ${new_image}"
    echo ""

    info "Pulling ${new_image}…"
    podman pull "${new_image}" >/dev/null || err "Could not pull ${new_image}. Is Postgres ${new_major} published for pgvector yet?"
    [[ "$(pg_major_of "${new_image}")" == "${new_major}" ]] \
        || err "${new_image} does not report PG_MAJOR=${new_major}."

    if ! container_running; then
        info "Starting '${CONTAINER_NAME}' to take the dump…"
        podman start "${CONTAINER_NAME}" >/dev/null
        wait_for_postgres
    fi

    local counts_before counts_after
    info "Recording row counts…"
    counts_before="$(table_counts)"

    cmd_backup
    local dump="${LAST_BACKUP_FILE}"

    # Roles are cluster-wide, so pg_dump doesn't include them; carry them over
    # separately. The file holds password hashes, hence 0600.
    local globals="${dump%.dump}_globals.sql" roles_before roles_after
    roles_before="$(role_list)"
    (umask 077; podman exec "${CONTAINER_NAME}" pg_dumpall -U "${PG_USER}" --globals-only > "${globals}")

    local old_container="${CONTAINER_NAME}_pg${old_major}"
    info "Stopping '${CONTAINER_NAME}' and keeping it as '${old_container}'…"
    podman stop "${CONTAINER_NAME}" >/dev/null
    podman rename "${CONTAINER_NAME}" "${old_container}"
    UPGRADE_OLD_CONTAINER="${old_container}"
    trap upgrade_failed_hint EXIT

    init_cluster "${new_major}" "${new_image}"
    create_container "${new_image}" >/dev/null
    wait_for_postgres

    # If <new>/docker already held a cluster (an earlier attempt), the
    # entrypoint reused it instead of running initdb. Refuse to restore on top.
    [[ "$(psql_exec "SELECT count(*) FROM pg_class WHERE relnamespace = 'public'::regnamespace")" == "0" ]] \
        || err "The new Postgres ${new_major} database is not empty (left over from an earlier attempt?). Not restoring over it."

    # The entrypoint already created PG_USER; everything else (other roles,
    # memberships, PG_USER's attributes and password hash) is replayed.
    info "Restoring roles…"
    grep -vxF "CREATE ROLE ${PG_USER};" "${globals}" \
        | podman exec -i "${CONTAINER_NAME}" \
            psql -U "${PG_USER}" -d postgres -X -q -v ON_ERROR_STOP=1 >/dev/null
    roles_after="$(role_list)"
    if [[ "${roles_before}" != "${roles_after}" ]]; then
        diff <(echo "${roles_before}") <(echo "${roles_after}") >&2 || true
        err "Roles differ after restore (old < , new >)."
    fi

    local jobs
    jobs="$(( $(nproc) < 8 ? $(nproc) : 8 ))"
    info "Restoring ${dump##*/} into Postgres ${new_major} (${jobs} jobs)…"
    podman cp "${dump}" "${CONTAINER_NAME}:/tmp/upgrade.dump"
    # Extra maintenance_work_mem makes the index builds (incl. the ivfflat
    # embedding index) much faster than the 64MB default.
    podman exec --env PGOPTIONS="-c maintenance_work_mem=1GB" "${CONTAINER_NAME}" \
        pg_restore -U "${PG_USER}" -d "${PG_DB}" --exit-on-error --jobs "${jobs}" /tmp/upgrade.dump
    podman exec "${CONTAINER_NAME}" rm -f /tmp/upgrade.dump

    info "Analyzing…"
    podman exec "${CONTAINER_NAME}" vacuumdb -U "${PG_USER}" -d "${PG_DB}" --analyze-only --jobs "${jobs}" --quiet

    info "Comparing row counts…"
    counts_after="$(table_counts)"
    if [[ "${counts_before}" != "${counts_after}" ]]; then
        diff <(echo "${counts_before}") <(echo "${counts_after}") >&2 || true
        err "Row counts differ after restore (old < , new >)."
    fi
    ok "All $(wc -l <<<"${counts_after}") tables match: $(awk '{n+=$2} END {print n}' <<<"${counts_after}") rows."

    trap - EXIT
    echo ""
    ok "Now running $(psql_exec "SHOW server_version")."
    echo ""
    echo "  The old container '${old_container}' and its data are kept for now."
    echo "    Problems?      $0 upgrade-rollback"
    echo "    All good?      $0 upgrade-cleanup"
    echo ""
    if [[ "${PG_MAJOR}" != "${new_major}" ]]; then
        echo "  Also bump PG_MAJOR to ${new_major} at the top of $0 so a fresh"
        echo "  setup starts on the same version."
        echo ""
    fi
}

cmd_upgrade_rollback() {
    require_podman
    local old_container
    old_container="$(old_containers)"
    [[ -n "${old_container}" ]] || err "No previous-version container (${CONTAINER_NAME}_pg<N>) found. Nothing to roll back to."
    [[ "$(wc -l <<<"${old_container}")" == "1" ]] || err "More than one old container found: ${old_container//$'\n'/, }"

    local old_major new_major="" new_image=""
    old_major="${old_container##*_pg}"
    if container_exists; then
        new_major="$(pg_major_of "${CONTAINER_NAME}")"
        new_image="$(podman inspect --format '{{.ImageName}}' "${CONTAINER_NAME}")"
    fi

    echo ""
    echo "  Roll back to '${old_container}' (Postgres ${old_major})."
    if [[ -n "${new_major}" ]]; then
        echo "  This DELETES container '${CONTAINER_NAME}' (Postgres ${new_major}) and its data"
        echo "  directory /var/lib/postgresql/${new_major}. Changes made since the upgrade are lost."
    fi
    read -rp "  Type 'yes' to confirm: " confirm
    [[ "${confirm}" == "yes" ]] || { info "Aborted."; exit 0; }

    if [[ -n "${new_major}" ]]; then
        podman stop "${CONTAINER_NAME}" >/dev/null 2>&1 || true
        podman rm "${CONTAINER_NAME}" >/dev/null
        # new_major can't equal old_major (upgrade refuses that), but never
        # delete the directory the old container is about to use.
        [[ "${new_major}" != "${old_major}" ]] && remove_major_dir "${new_major}" "${new_image}"
    fi

    podman rename "${old_container}" "${CONTAINER_NAME}"
    info "Starting '${CONTAINER_NAME}'…"
    podman start "${CONTAINER_NAME}" >/dev/null
    wait_for_postgres
    ok "Rolled back to $(psql_exec "SHOW server_version")."
}

cmd_upgrade_cleanup() {
    require_podman
    container_exists || err "Container '${CONTAINER_NAME}' does not exist."
    local current_major image
    current_major="$(pg_major_of "${CONTAINER_NAME}")"
    image="$(podman inspect --format '{{.ImageName}}' "${CONTAINER_NAME}")"

    # Old major dirs in the volume, regardless of whether a container remains.
    local dirs
    dirs="$(podman run --rm --security-opt label=disable \
                --volume "${VOLUME_NAME}:/var/lib/postgresql" \
                --entrypoint ls "${image}" /var/lib/postgresql \
            | grep -E '^[0-9]+$' | grep -vx "${current_major}" || true)"
    local olds
    olds="$(old_containers)"

    if [[ -z "${dirs}" && -z "${olds}" ]]; then
        ok "Nothing to clean up; only Postgres ${current_major} data present."
        return
    fi

    echo ""
    echo "  Current: '${CONTAINER_NAME}' on Postgres ${current_major}. This permanently deletes:"
    local c d
    for c in ${olds}; do echo "    container  ${c}"; done
    for d in ${dirs}; do echo "    data dir   /var/lib/postgresql/${d}  (in volume '${VOLUME_NAME}')"; done
    read -rp "  Type 'yes' to confirm: " confirm
    [[ "${confirm}" == "yes" ]] || { info "Aborted."; exit 0; }

    for c in ${olds}; do
        podman rm "${c}" >/dev/null
        ok "Removed container ${c}."
    done
    for d in ${dirs}; do
        remove_major_dir "${d}" "${image}"
    done
    ok "Cleanup complete. Old images can be removed with 'podman image prune -a' or 'podman rmi <image>'."
}

apply_schema() {
    if [[ ! -f "${SCHEMA_FILE}" ]]; then
        echo "  [WARN]  schema.sql not found at ${SCHEMA_FILE} — skipping."
        return
    fi

    if require_psql; then
        info "Applying schema from ${SCHEMA_FILE}…"
        PGPASSWORD="${PG_PASSWORD}" psql \
            -h localhost -p "${PG_PORT}" \
            -U "${PG_USER}" -d "${PG_DB}" \
            -f "${SCHEMA_FILE}"
        ok "Schema applied."
    fi
}

print_env() {
    echo ""
    echo "  ┌─────────────────────────────────────────────────────────────┐"
    echo "  │  Postgres is running                                        │"
    echo "  │                                                             │"
    echo "  │  Host port : ${PG_PORT}                                          │"
    echo "  │  Database  : ${PG_DB}                                 │"
    echo "  │  User      : ${PG_USER}                               │"
    echo "  │                                                             │"
    echo "  │  DSN for scan_faces.py:                                     │"
    printf "  │  %-59s │\n" "FACE_SCANNER_DSN=\"${DSN}\""
    echo "  └─────────────────────────────────────────────────────────────┘"
    echo ""
    echo "  export FACE_SCANNER_DSN=\"${DSN}\""
    echo ""
}

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
case "${1:-}" in
    ""| start)  cmd_start   ;;
    stop)       cmd_stop    ;;
    destroy)    cmd_destroy ;;
    logs)       cmd_logs    ;;
    psql)       cmd_psql    ;;
    backup)     cmd_backup  ;;
    upgrade)    cmd_upgrade "${2:-}" ;;
    upgrade-rollback) cmd_upgrade_rollback ;;
    upgrade-cleanup)  cmd_upgrade_cleanup ;;
    *)
        echo "Usage: $0 [start|stop|destroy|logs|psql|backup|upgrade <major>|upgrade-rollback|upgrade-cleanup]"
        exit 1
        ;;
esac
