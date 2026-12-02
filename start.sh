#!/usr/bin/env bash
# Run the viewer in the ROS 2 container, for the robots received by local ROS
# (and the Zenoh ones). The project is mounted read-only; the container is
# separate from the robot's own services and is not started at boot.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
container_name=calvin-lidar-viewer
native="$project_dir/perception/native"
if [[ ! -f "$native.so" || "$native.cpp" -nt "$native.so" ]]; then
    g++ -std=c++17 -O3 -fPIC -shared -pthread -fopenmp "$native.cpp" -o "$native.so.new"
    mv "$native.so.new" "$native.so"
fi
# A container created before the code was split into packages still runs the
# old entry point: replace it.
if docker container inspect "$container_name" >/dev/null 2>&1 &&
   ! docker container inspect -f '{{join .Args " "}}' "$container_name" | grep -q 'viewer.server'; then
    docker rm -f "$container_name" >/dev/null
fi
if docker container inspect "$container_name" >/dev/null 2>&1; then
    docker start "$container_name" >/dev/null
else
    docker run -d --name "$container_name" --network host \
        --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
        -e ROS_DOMAIN_ID=0 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
        -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_LOG_DIR=/tmp/ros-log \
        -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$project_dir:/viewer:ro" --entrypoint /bin/bash \
        mnt_evaluation-ouster -lc \
        'source /opt/ros/jazzy/setup.bash; cd /viewer; exec python3 -m viewer.server'
fi
printf 'Visualisation : http://localhost:8090\n'
