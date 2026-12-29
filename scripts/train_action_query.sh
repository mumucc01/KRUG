#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/train.sh" action_query
