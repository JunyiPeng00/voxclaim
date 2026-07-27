#!/usr/bin/env bash
set -euo pipefail

RECIPE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd -- "$RECIPE_DIR/../../.." && pwd -P)

stage=0
stop_stage=0
config_root="$REPO_ROOT/configs"
output_root="$REPO_ROOT/outputs"
dry_run=0

usage() {
    printf '%s\n' \
        "Usage: ${BASH_SOURCE[0]} [OPTIONS]" \
        "" \
        "  --stage INTEGER            First stage to include (default: 0)" \
        "  --stop-stage INTEGER       Last stage to include (default: 0)" \
        "  --dry-run                  Print commands without executing them" \
        "  --config-root ABSOLUTE     Configuration root" \
        "  --output-root ABSOLUTE     Output root" \
        "  -h, --help                 Show this help"
}

fail_usage() {
    printf 'run.sh: %s\n' "$1" >&2
    exit 2
}

require_value() {
    if (( $# < 2 )); then
        fail_usage "missing value for $1"
    fi
}

while (( $# > 0 )); do
    case "$1" in
        --stage)
            require_value "$@"
            [[ "$2" =~ ^-?[0-9]+$ ]] || fail_usage "--stage requires an integer"
            stage=$2
            shift 2
            ;;
        --stop-stage)
            require_value "$@"
            [[ "$2" =~ ^-?[0-9]+$ ]] || fail_usage "--stop-stage requires an integer"
            stop_stage=$2
            shift 2
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        --config-root)
            require_value "$@"
            [[ "$2" == /* ]] || fail_usage "--config-root requires an absolute path"
            config_root=$2
            shift 2
            ;;
        --output-root)
            require_value "$@"
            [[ "$2" == /* ]] || fail_usage "--output-root requires an absolute path"
            output_root=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            fail_usage "unknown option: $1"
            ;;
    esac
done

if (( stage > stop_stage )); then
    fail_usage "--stage must not be greater than --stop-stage"
fi

if (( dry_run )); then
    printf 'RECIPE_DIR=%s\n' "$RECIPE_DIR"
    printf 'REPO_ROOT=%s\n' "$REPO_ROOT"
    printf 'CONFIG_ROOT=%s\n' "$config_root"
    printf 'OUTPUT_ROOT=%s\n' "$output_root"
fi

if (( stage <= 0 && stop_stage >= 0 )); then
    if (( dry_run )); then
        printf 'STAGE 0: python %s/scripts/check_missing.py\n' "$REPO_ROOT"
    else
        python "$REPO_ROOT/scripts/check_missing.py"
    fi
fi
