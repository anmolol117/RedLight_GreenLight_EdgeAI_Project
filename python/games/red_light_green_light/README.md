# Red Light, Green Light

This app uses `poseNet` on each frame from a Jetson camera feed, tracks each detected person across frames, and eliminates players that move too much during red-light phases. A local Flask dashboard serves the latest annotated frame, player list, event log, and browser audio cues for green/red transitions.

## Run inside the container

```bash
cd /jetson-inference
python3 python/games/red_light_green_light/app.py --input=/dev/video0 --port=8050
```

Then open `http://<jetson-ip>:8050` from the Jetson browser or another device on the same network.

## Useful flags

```bash
python3 python/games/red_light_green_light/app.py \
  --input=/dev/video0 \
  --movement-threshold=0.055 \
  --green-min-seconds=8 --green-max-seconds=8 \
  --red-min-seconds=5 --red-max-seconds=5 \
  --red-grace-period=0.55 \
  --round-limit=180
```

If the camera is noisy, increase `--movement-threshold`. If fast movers are not caught, reduce it slightly.
