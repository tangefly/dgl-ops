#!/bin/bash
# Build the op package, install it into a private vendor dir, build the torch
# extension and run the correctness tests.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
PROJ=$(dirname "$HERE")

if [ -z "$ASCEND_HOME_PATH" ] && [ -f /home/ma-user/work/env.sh ]; then
    source /home/ma-user/work/env.sh
fi

OPP_RUN=${PROJ}/build_out/custom_opp_hce_aarch64.run
if [ ! -f "$OPP_RUN" ]; then
    (cd "$PROJ" && bash build.sh)
fi

VENDOR=${HERE}/vendor
chmod -R u+w "$VENDOR" 2>/dev/null || true
rm -rf "$VENDOR"
mkdir -p "$VENDOR"
bash "$OPP_RUN" --quiet --install-path="$VENDOR"
source "$VENDOR/vendors/customize/bin/set_env.bash"
export LD_LIBRARY_PATH="${VENDOR}/vendors/customize/op_api/lib:${LD_LIBRARY_PATH}"

cd "$HERE"
python3 setup.py build_ext --inplace
python3 test_ops.py
