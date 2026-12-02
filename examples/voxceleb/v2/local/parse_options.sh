#!/usr/bin/env bash
# Kaldi / WeSpeaker-style command-line option parser (`--flag value` or `--flag=value`).

while true; do
  [ -z "${1:-}" ] && break
  case "$1" in
    --help|-h)
      if [ -n "${help_message:-}" ]; then
        printf '%s\n' "$help_message" >&2
      else
        printf 'Usage: %s [--stage N] [--stop-stage N] [--dry-run true|false] ...\n' "$0" >&2
      fi
      exit 0
      ;;
    --*=*)
      name="${1%%=*}"
      val="${1#*=}"
      name="${name#--}"
      name="${name//-/_}"
      if [ -z "${!name+x}" ]; then
        printf '%s: invalid option %s\n' "$0" "$1" >&2
        exit 2
      fi
      eval "$name=\"\$val\""
      shift
      ;;
    --*)
      name="${1#--}"
      name="${name//-/_}"
      if [ -z "${!name+x}" ]; then
        printf '%s: invalid option %s\n' "$0" "$1" >&2
        exit 2
      fi
      if [ $# -lt 2 ]; then
        printf '%s: missing value for %s\n' "$0" "$1" >&2
        exit 2
      fi
      eval "$name=\"\$2\""
      shift 2
      ;;
    *)
      break
      ;;
  esac
done
