#!/usr/bin/env bash
# Starts Gazebo and PX4 with the Starscream drone, leaving the PX4 checkout untouched.
# HEADLESS=1 skips the Gazebo window. PX4_DIR points at a checkout built with "make px4_sitl".
set -euo pipefail

package=$(cd "$(dirname "$0")/.." && pwd)
px4=${PX4_DIR:-$HOME/PX4-Autopilot}
build=$px4/build/px4_sitl_default
run=${STARSCREAM_RUN_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/starscream/px4}

if [ ! -x "$build/bin/px4" ]; then
	echo "No PX4 SITL build in $build. Run 'make px4_sitl' in $px4 first, or set PX4_DIR." >&2
	exit 1
fi

# Start from the airframe file every time, not from parameters saved by the last flight.
mkdir -p "$run"
rm -rf "$run/etc" "$run"/parameters*.bson
cp -r "$build/etc" "$run/etc"
install -m 755 "$package/px4/22001_gz_starscream" "$run/etc/init.d-posix/airframes/"

# PX4 sources this file before it starts Gazebo.
cat "$build/rootfs/gz_env.sh" - > "$run/gz_env.sh" <<EOF
export PX4_GZ_MODELS="$package/models"
export GZ_SIM_RESOURCE_PATH="\$GZ_SIM_RESOURCE_PATH:$package/models"
EOF

if [ -n "${HEADLESS:-}" ]; then
	# Gazebo then renders the cameras without a display, which can hang when there is no window to show.
	unset DISPLAY
fi

export PX4_SIM_MODEL=gz_starscream
exec "$build/bin/px4" -w "$run" "$@"
