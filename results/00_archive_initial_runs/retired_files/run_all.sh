#!/bin/bash
# Compatibility entry point; run_final.sh owns the experiment settings.
set -e
exec bash "$(dirname "$0")/run_final.sh" ablations
