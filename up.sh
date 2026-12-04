#!/bin/bash
# Drop the page cache (so stale model pages on the wrong NUMA node don't linger),
# then recreate the container. Needs sudo for drop_caches.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[ "$(cat /proc/sys/kernel/numa_balancing)" = "0" ] || echo "WARN: kernel.numa_balancing is on: sudo sysctl kernel.numa_balancing=0"
docker compose down
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
docker compose up -d --force-recreate
echo "Loading (a few minutes). Follow with: docker compose logs -f vlm"
