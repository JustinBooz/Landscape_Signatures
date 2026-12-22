#!/bin/bash
set -u
trap 'systemctl --user kill --signal=SIGCONT multilevel-atlas-examples-20261009' EXIT
while [ ! -f /media/jubooz/DISK_4/multilevel_maps_500m_20261009/aggregate.done.json ]; do
 systemctl --user is-active --quiet multilevel-maps-500m-20261009 || exit 0
 sleep 30
done
