#!/usr/bin/env bash
# Run the viewer directly on this machine, without Docker or ROS: enough for the
# robots received over Zenoh and for the demo. Robots with a ROS source need
# ./start.sh instead.
#   ./run_local.sh                      robots.json, on its port
#   ./run_local.sh robots.demo.json     the demo
#   ./run_local.sh robots.demo.car.json the demo with car-like robots (Hybrid A*, reverse)
#   ./run_local.sh robots.camp.json     demo 2: rounds around a tent in a forest
#   PORT=8091 ./run_local.sh            another port
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
native=perception/native
if [[ ! -f $native.so || $native.cpp -nt $native.so ]]; then
    g++ -std=c++17 -O3 -fPIC -shared -pthread -fopenmp $native.cpp -o $native.so.new
    mv $native.so.new $native.so
fi
# Nothing is fetched once the wheels of this machine are in vendor/.
python3 tools/install_dependencies.py
exec env PYTHONDONTWRITEBYTECODE=1 python3 -m viewer.server "$@"
