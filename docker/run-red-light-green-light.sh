#!/usr/bin/env bash

set -e

cd /jetson-inference
python3 python/games/red_light_green_light/app.py "$@"
