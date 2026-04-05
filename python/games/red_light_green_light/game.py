#!/usr/bin/env python3

import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from jetson_inference import poseNet
from jetson_utils import cudaToNumpy, videoSource


MOVEMENT_KEYPOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def point_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return math.sqrt((dx * dx) + (dy * dy))


@dataclass
class Track:
    id: int
    label: str
    center: Tuple[float, float]
    scale: float
    bbox: Tuple[int, int, int, int]
    keypoints: Dict[str, Tuple[float, float]]
    movement_score: float = 0.0
    last_delta: float = 0.0
    missing_frames: int = 0
    frames_seen: int = 1
    eliminated: bool = False
    eliminated_at: Optional[float] = None
    elimination_reason: str = ""
    last_seen: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "label": self.label,
            "center": {"x": round(self.center[0], 1), "y": round(self.center[1], 1)},
            "bbox": {
                "left": self.bbox[0],
                "top": self.bbox[1],
                "right": self.bbox[2],
                "bottom": self.bbox[3],
            },
            "movement_score": round(self.movement_score, 3),
            "last_delta": round(self.last_delta, 3),
            "frames_seen": self.frames_seen,
            "missing_frames": self.missing_frames,
            "eliminated": self.eliminated,
            "eliminated_at": self.eliminated_at,
            "elimination_reason": self.elimination_reason,
        }


class GameController:
    def __init__(self, args):
        self.args = args
        self.net = poseNet(args.network, [], args.threshold)
        self.camera = videoSource(args.input, argv=["--input-width={}".format(args.input_width)] if args.input_width else [])
        self.state_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.stop_event = threading.Event()

        self.frame_jpeg: Optional[bytes] = None
        self.frame_width = 0
        self.frame_height = 0
        self.frame_counter = 0
        self.fps = 0.0
        self.last_fps_time = time.time()

        self.next_track_id = 1
        self.tracks: Dict[int, Track] = {}
        self.events: Deque[Dict[str, object]] = deque(maxlen=25)
        self.state = "waiting"
        self.phase_deadline = time.time() + args.start_delay
        self.phase_started_at = time.time()
        self.red_started_at: Optional[float] = None
        self.round_started_at = time.time()
        self.round_finished_at: Optional[float] = None
        self.summary = "Waiting for the round to start"

    def start(self):
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        if hasattr(self, "worker"):
            self.worker.join(timeout=2.0)

    def restart(self):
        with self.state_lock:
            self.next_track_id = 1
            self.tracks = {}
            self.events.clear()
            self.state = "waiting"
            self.phase_started_at = time.time()
            self.phase_deadline = self.phase_started_at + self.args.start_delay
            self.red_started_at = None
            self.round_started_at = self.phase_started_at
            self.round_finished_at = None
            self.summary = "Waiting for the round to start"
            self._push_event("Round reset", "Players can step into view before the first green light.")

    def snapshot(self) -> Dict[str, object]:
        with self.state_lock:
            now = time.time()
            active = [track.to_dict() for track in self.tracks.values() if not track.eliminated and track.missing_frames <= self.args.max_missing_frames]
            eliminated = [track.to_dict() for track in self.tracks.values() if track.eliminated]
            return {
                "phase": self.state,
                "summary": self.summary,
                "phase_seconds_left": max(0.0, self.phase_deadline - now),
                "red_grace_left": max(0.0, (self.phase_started_at + self.args.red_grace_period) - now) if self.state == "red" else 0.0,
                "fps": round(self.fps, 2),
                "frame_counter": self.frame_counter,
                "movement_threshold": self.args.movement_threshold,
                "active_players": len(active),
                "eliminated_players": len(eliminated),
                "round_seconds_elapsed": round(now - self.round_started_at, 1),
                "round_limit_seconds": self.args.round_limit,
                "players": sorted(active, key=lambda item: item["id"]),
                "eliminated": sorted(eliminated, key=lambda item: item["id"]),
                "events": list(self.events),
                "winner_labels": [track.label for track in self._survivors()],
            }

    def latest_frame(self) -> Optional[bytes]:
        with self.frame_lock:
            return self.frame_jpeg

    def run(self):
        self._push_event("System ready", "Pose tracking is live. Waiting for the round to begin.")

        while not self.stop_event.is_set():
            image = self.camera.Capture()

            if image is None:
                continue

            poses = self.net.Process(image, overlay=self.args.overlay)
            frame_rgba = np.array(cudaToNumpy(image), copy=True)
            frame_bgr = self._to_bgr(frame_rgba)
            now = time.time()

            with self.state_lock:
                self._advance_phase(now)
                self._update_tracks(poses, now)
                self._draw_overlay(frame_bgr, now)

            ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                with self.frame_lock:
                    self.frame_jpeg = encoded.tobytes()

            self.frame_height, self.frame_width = frame_bgr.shape[:2]
            self.frame_counter += 1
            elapsed = now - self.last_fps_time
            if elapsed >= 1.0:
                self.fps = self.frame_counter / max(1.0, now - self.round_started_at)
                self.last_fps_time = now

    def _advance_phase(self, now: float):
        if self.state == "finished":
            return

        if self.args.round_limit > 0 and now - self.round_started_at >= self.args.round_limit:
            self._expire_round(now)
            return

        if self.state == "waiting" and now >= self.phase_deadline:
            self._set_phase("green", now, self._rand_duration(self.args.green_min_seconds, self.args.green_max_seconds))
            return

        if self.state == "green" and now >= self.phase_deadline:
            self._set_phase("red", now, self._rand_duration(self.args.red_min_seconds, self.args.red_max_seconds))
            return

        if self.state == "red" and now >= self.phase_deadline:
            self._set_phase("green", now, self._rand_duration(self.args.green_min_seconds, self.args.green_max_seconds))

    def _set_phase(self, phase: str, now: float, duration: float):
        self.state = phase
        self.phase_started_at = now
        self.phase_deadline = now + duration
        self.red_started_at = now if phase == "red" else None

        if phase == "green":
            self.summary = "Green light: movement is allowed."
            self._push_event("GREEN LIGHT", "Players can move safely.")
        elif phase == "red":
            self.summary = "Red light: hold still or be eliminated."
            self._push_event("RED LIGHT", "Movement beyond the threshold triggers elimination.")

    def _finish_round(self, summary: str):
        self.state = "finished"
        self.round_finished_at = time.time()
        self.phase_deadline = self.round_finished_at
        self.summary = summary
        self._push_event("Round finished", summary)

    def _expire_round(self, now: float):
        survivors = self._survivors()
        for track in survivors:
            track.eliminated = True
            track.eliminated_at = now
            track.elimination_reason = "Still in frame when the 3-minute timer expired"
            self._push_event("Timer elimination", "{} was still in frame when time expired.".format(track.label))

        self._finish_round("3-minute timer expired. Everyone remaining in frame was eliminated.")

    def _update_tracks(self, poses, now: float):
        detections = [self._pose_to_detection(pose) for pose in poses]
        detections = [item for item in detections if item is not None]

        active_tracks = [track for track in self.tracks.values() if track.missing_frames <= self.args.max_missing_frames]
        unmatched_tracks = {track.id: track for track in active_tracks}
        unmatched_detections = set(range(len(detections)))

        pairs = []
        for track in active_tracks:
            for index, detection in enumerate(detections):
                distance = point_distance(track.center, detection["center"])
                max_distance = max(self.args.match_distance_px, max(track.scale, detection["scale"]) * self.args.match_scale_factor)
                if distance <= max_distance:
                    pairs.append((distance, track.id, index))

        for _, track_id, detection_index in sorted(pairs, key=lambda item: item[0]):
            if track_id not in unmatched_tracks or detection_index not in unmatched_detections:
                continue
            self._apply_detection(unmatched_tracks.pop(track_id), detections[detection_index], now)
            unmatched_detections.remove(detection_index)

        for track in unmatched_tracks.values():
            track.missing_frames += 1

        for detection_index in sorted(unmatched_detections):
            detection = detections[detection_index]
            track = Track(
                id=self.next_track_id,
                label="P{}".format(self.next_track_id),
                center=detection["center"],
                scale=detection["scale"],
                bbox=detection["bbox"],
                keypoints=detection["keypoints"],
                last_seen=now,
            )
            self.tracks[track.id] = track
            self.next_track_id += 1
            self._push_event("Player detected", "{} entered the scene.".format(track.label))

        survivors = self._survivors()
        if self.state != "finished" and self.tracks and not survivors:
            self._finish_round("All tracked players were eliminated.")

    def _apply_detection(self, track: Track, detection: Dict[str, object], now: float):
        delta = self._movement_delta(track.keypoints, detection["keypoints"], track.scale, detection["scale"])
        track.last_delta = delta
        track.movement_score = (self.args.movement_smoothing * track.movement_score) + ((1.0 - self.args.movement_smoothing) * delta)
        track.center = detection["center"]
        track.scale = detection["scale"]
        track.bbox = detection["bbox"]
        track.keypoints = detection["keypoints"]
        track.missing_frames = 0
        track.frames_seen += 1
        track.last_seen = now

        if track.eliminated or self.state != "red":
            return

        if now - self.phase_started_at < self.args.red_grace_period:
            return

        if track.movement_score >= self.args.movement_threshold and track.frames_seen >= self.args.min_frames_before_elimination:
            track.eliminated = True
            track.eliminated_at = now
            track.elimination_reason = "Moved {:.3f} during red light".format(track.movement_score)
            self._push_event("Eliminated", "{} moved during red light.".format(track.label))

    def _pose_to_detection(self, pose) -> Optional[Dict[str, object]]:
        keypoints = {}
        for keypoint in pose.Keypoints:
            name = self.net.GetKeypointName(keypoint.ID).lower()
            keypoints[name] = (float(keypoint.x), float(keypoint.y))

        if not keypoints:
            return None

        xs = [point[0] for point in keypoints.values()]
        ys = [point[1] for point in keypoints.values()]
        center = (sum(xs) / len(xs), sum(ys) / len(ys))
        bbox = (
            int(clamp(pose.Left, 0, 100000)),
            int(clamp(pose.Top, 0, 100000)),
            int(clamp(pose.Right, 0, 100000)),
            int(clamp(pose.Bottom, 0, 100000)),
        )
        scale = max(40.0, math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        return {"center": center, "scale": scale, "bbox": bbox, "keypoints": keypoints}

    def _movement_delta(
        self,
        previous: Dict[str, Tuple[float, float]],
        current: Dict[str, Tuple[float, float]],
        previous_scale: float,
        current_scale: float,
    ) -> float:
        distances = []
        for name in MOVEMENT_KEYPOINTS:
            if name not in previous or name not in current:
                continue
            distances.append(point_distance(previous[name], current[name]))

        if not distances:
            return 0.0

        normalization = max(1.0, previous_scale, current_scale)
        ranked = sorted(distances)
        top = ranked[max(0, len(ranked) // 2 - 1):]
        return float(sum(top) / len(top) / normalization)

    def _survivors(self) -> List[Track]:
        return [
            track
            for track in self.tracks.values()
            if not track.eliminated and track.missing_frames <= self.args.max_missing_frames
        ]

    def _push_event(self, title: str, detail: str):
        self.events.appendleft(
            {
                "title": title,
                "detail": detail,
                "timestamp": time.strftime("%H:%M:%S"),
            }
        )

    def _draw_overlay(self, frame: np.ndarray, now: float):
        phase_color = {
            "waiting": (80, 80, 80),
            "green": (33, 166, 96),
            "red": (32, 32, 220),
            "finished": (45, 45, 45),
        }.get(self.state, (60, 60, 60))

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 86), phase_color, -1)
        cv2.putText(frame, "RED LIGHT / GREEN LIGHT", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(frame, self.summary, (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)

        countdown = max(0.0, self.phase_deadline - now)
        cv2.putText(frame, "{:.1f}s".format(countdown), (frame.shape[1] - 130, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        y = 110
        for track in sorted(self.tracks.values(), key=lambda item: item.id):
            if track.missing_frames > self.args.max_missing_frames:
                continue
            color = (0, 0, 255) if track.eliminated else (0, 255, 0)
            x1, y1, x2, y2 = track.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = "{} {:.3f}".format(track.label, track.movement_score)
            if track.eliminated:
                label += " ELIMINATED"
            cv2.putText(frame, label, (x1, max(100, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            if y < frame.shape[0] - 20:
                status = "{}: movement {:.3f}".format(track.label, track.movement_score)
                if track.eliminated:
                    status += " x"
                cv2.putText(frame, status, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
                y += 24

    @staticmethod
    def _rand_duration(lower: float, upper: float) -> float:
        return random.uniform(lower, upper)

    @staticmethod
    def _to_bgr(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        if frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return frame.copy()
