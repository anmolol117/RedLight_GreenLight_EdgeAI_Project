#!/usr/bin/env python3

import argparse
import os

import flask

try:
    from .game import GameController
except ImportError:
    from game import GameController


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Red Light, Green Light game for Jetson pose estimation.")
    parser.add_argument("--input", default="/dev/video0", type=str, help="Camera or stream URI.")
    parser.add_argument("--input-width", default=0, type=int, help="Optional input width hint for the camera.")
    parser.add_argument("--host", default="0.0.0.0", type=str, help="Web server host.")
    parser.add_argument("--port", default=8050, type=int, help="Web server port.")
    parser.add_argument("--network", default="resnet18-body", type=str, help="poseNet model to load.")
    parser.add_argument("--overlay", default="links,keypoints", type=str, help="pose overlay flags.")
    parser.add_argument("--threshold", default=0.15, type=float, help="Pose confidence threshold.")
    parser.add_argument("--movement-threshold", default=0.055, type=float, help="Normalized movement score that triggers elimination.")
    parser.add_argument("--movement-smoothing", default=0.55, type=float, help="EMA smoothing factor for movement score.")
    parser.add_argument("--match-distance-px", default=120.0, type=float, help="Minimum pixel distance allowed for track matching.")
    parser.add_argument("--match-scale-factor", default=0.85, type=float, help="Scale-based distance multiplier used for track matching.")
    parser.add_argument("--max-missing-frames", default=20, type=int, help="Frames before a missing player drops from the board.")
    parser.add_argument("--min-frames-before-elimination", default=6, type=int, help="Minimum observed frames before a player can be eliminated.")
    parser.add_argument("--start-delay", default=3.0, type=float, help="Delay before the first green light.")
    parser.add_argument("--green-min-seconds", default=8.0, type=float, help="Minimum green-light duration.")
    parser.add_argument("--green-max-seconds", default=8.0, type=float, help="Maximum green-light duration.")
    parser.add_argument("--red-min-seconds", default=5.0, type=float, help="Minimum red-light duration.")
    parser.add_argument("--red-max-seconds", default=5.0, type=float, help="Maximum red-light duration.")
    parser.add_argument("--red-grace-period", default=0.55, type=float, help="Grace period after switching to red.")
    parser.add_argument("--round-limit", default=180.0, type=float, help="Maximum round duration in seconds. Use 0 for no timer.")
    return parser


args = build_parser().parse_args()
APP_DIR = os.path.dirname(os.path.abspath(__file__))
app = flask.Flask(
    __name__,
    template_folder=os.path.join(APP_DIR, "templates"),
)
game = GameController(args)
game.start()


@app.route("/")
def index():
    return flask.render_template(
        "index.html",
        input_uri=args.input,
        port=args.port,
    )


@app.route("/api/state")
def api_state():
    return flask.jsonify(game.snapshot())


@app.route("/api/frame.jpg")
def api_frame():
    frame = game.latest_frame()
    if not frame:
        return ("", 503)
    return flask.Response(frame, mimetype="image/jpeg")


@app.route("/api/restart", methods=["POST"])
def api_restart():
    game.restart()
    return flask.jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
