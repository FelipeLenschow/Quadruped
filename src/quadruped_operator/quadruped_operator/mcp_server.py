"""MCP server - the robot's tools for an LLM, over HTTP (MCP's streamable HTTP transport: JSON responses, and for
a tool call from a client that accepts it, an event stream, so go_to_place's photo with its points comes before the
walk; see NOTES).

An LLM host (Claude Code, an Ollama loop, ...) on another machine connects to http://<robot>:<port>/mcp.
Only what the tools allow reaches the robot: skills through /skill and Nav2 goals (move too: a short goal from
where the robot stands), so Nav2's costmap keeps it off walls. The one velocity command is visit's last step,
from where Nav2 stopped to the trick's pose beside the object (slow, short, on /cmd_vel/llm, twist_mux's lowest
priority). Every motion ends inside its call.

Without the mcp package (the Jetson image is Python 3.8; the mcp package needs 3.10). config.yaml's mcp:.
Set QUADRUPED_MCP_TOKEN (or --token) to require "Authorization: Bearer <token>".
"""

import argparse
import base64
import contextlib
import json
import re
import math
import os
import signal
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from quadruped_common.config_loader import load_config
from quadruped_common.map_files import FREE, OCCUPIED, origin_yaw, trinary
from quadruped_common.paths import config as config_path
from quadruped_interfaces.srv import Skill
from quadruped_perception.camera_lidar_check import pixel_ray, project, xyz
from quadruped_perception.lidar_filter import rotation

PROTOCOL_VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
# The running tool call's way to send a notification before its result (notifications/message, its data a text and
# an image for the person): set by Handler._stream for the thread it runs in, absent with a JSON response.
NOTES = threading.local()
# go_to_map_place's vision question starts with this: without it, Qwen3-VL 8B pointed right at 4 of 12 places on
# see_map drawings (often "none", or the robot), with it 11 of 12 (4B 11, 2B 10; 2026-11-19).
MAP_NOTE = ("This is a map seen from above: white is free floor, black is walls, grey is not seen yet. The red arrow "
            "is the robot, facing up; the green circle is where it started; the blue line is the way it walked. ")
DETERMINERS = ("the ", "a ", "an ", "this ", "that ", "these ", "those ", "my ", "your ", "his ", "her ", "its ",
               "our ", "their ")
SKILLS = ["walk", "stand", "sit", "lie", "wiggle", "localize"]
VISIT_SKILLS = ["sniff", "pee_left", "pee_right", "wiggle"]
SIDE = {"pee_left": 1.0, "pee_right": -1.0}
NAV_STATUS = {4: "arrived", 5: "canceled", 6: "aborted: no path or stuck"}
BOX = re.compile(r"\[\s*" + r"\s*,\s*".join([r"(\d+(?:\.\d+)?)"] * 4) + r"\s*\]")  # bbox_2d: [x1, y1, x2, y2]
POINT = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]")  # point_2d: [x, y]
CLUSTER_M = 0.3  # locate: lidar points this far past the nearest ones still belong to the object (object_mapper's)

INSTRUCTIONS = """You control a robot dog. Positions are metres in the map frame; yaw and bearings are
radians/degrees, counter-clockwise, 0 along the map's x axis. Call skill('walk') before moving. Motions block until
done and report the result. A human with a joystick or the phone app can always take over. The tricks are harmless dog
poses for fun: sniff points the nose at an object, pee_left / pee_right lift a hind leg beside it (nothing is
released), wiggle wags the body. Move with the map, find with the camera: every walk through the building (out of a
room, along a corridor, through an opening, to a turn) is go_to_map_place, to a place on see_map's drawing, by its
mark's number when it has one. The photo is for finding: what is there, which way a corridor goes, the sign or room you look for. go_to_place is only the last
steps up to a thing you found in a photo (a sign, a room's door, an object). For a trick at a thing: find_something by
its name, then visit the x, y that it gives. move is not for going somewhere. After each walk, call look and see_map
together: the photo shows what is there, the map shows where the corridors and openings go, also beside and behind
you, where the camera does not see. Give each walk its task: what you are doing now, in a sentence. A watcher checks
the camera while it walks, and stops it when what it sees matters for that task."""
# Not "to go to something you see: find_something, then visit or go_to the x, y": with that, and look's result naming
# only find_something, the 27B agent went to a door with find_something and go_to, and Nav2 aborted (the x, y is the
# lidar on the door: an obstacle), on the way to a room in the corridor (2026-11-18).
# Not "choose where to go from what you see, not from see_map" (that was for run _13's mark-hopping with go_to, which
# the agent no longer has): with it, the 27B walked through the crossing its task turned left at, again and again,
# with the side corridor on the map but out of the camera's view (new_qwen3-8-27b_20, _26, _28, _32; 2026-11-19).


def boxed(image_b64, box, label):
    """The JPEG with the box (thousandths of its width and height) drawn, as an MCP image for the person only
    (audience user): the app's chat shows it, and llm_host does not give it to the model."""
    img = cv2.imdecode(np.frombuffer(base64.b64decode(image_b64), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v * s / 1000.0)) for v, s in zip(box, (w, h, w, h)))
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 2)
    cv2.putText(img, label, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
    return for_user(img)


def pointed(image_b64, marks, arrow=None):
    """The JPEG with each (point in thousandths, label) of marks marked, and arrow (start and end in thousandths:
    where it stops and the way it faces there) drawn, for the person only, as boxed."""
    img = cv2.imdecode(np.frombuffer(base64.b64decode(image_b64), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    for (px, py), label in marks:
        x, y = int(round(px * w / 1000.0)), int(round(py * h / 1000.0))
        cv2.drawMarker(img, (x, y), (0, 220, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(img, label, (min(x + 10, w - 120), max(14, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255),
                    1, cv2.LINE_AA)
    if arrow:
        (x1, y1), (x2, y2) = ((int(round(a * w / 1000.0)), int(round(b * h / 1000.0))) for a, b in arrow)
        cv2.circle(img, (x1, y1), 6, (80, 255, 80), 2)
        cv2.arrowedLine(img, (x1, y1), (x2, y2), (80, 255, 80), 2, cv2.LINE_AA, tipLength=0.25)
    return for_user(img)


def for_user(img):
    data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return {"type": "image", "data": base64.b64encode(data).decode(), "mimeType": "image/jpeg",
            "annotations": {"audience": ["user"]}}


MAP_GREY = 150  # not seen yet; free floor is white, walls black
MARK_COLORS = {"start": (60, 170, 60), "thing": (0, 140, 255), "unexplored": (215, 120, 0)}  # BGR


def draw_map(grid, pose, radius, size, marks, trail, words=True):
    """grid: OccupancyGrid; pose: (x, y, yaw) on it. The map radius m around the robot, size x size px, turned so the
    robot is at the centre facing up; marks (dicts with n, kind, x, y and for a thing label) as numbered circles,
    trail (x, y points) as a line; words: "ahead", "left", "right" at the edges and the scale bar's length. Returns
    (the BGR image, the marks drawn)."""
    info = grid.info
    res, w, h = info.resolution, info.width, info.height
    scale = size / 2.0 / radius  # px per m
    c, s = math.cos(pose[2]), math.sin(pose[2])

    def px(x, y):
        dx, dy = x - pose[0], y - pose[1]
        # left (-s dx + c dy) is -u, forward (c dx + s dy) is -v
        return size / 2.0 + scale * (s * dx - c * dy), size / 2.0 - scale * (c * dx + s * dy)

    oyaw, o = origin_yaw(info), info.origin.position
    oc, os_ = math.cos(oyaw), math.sin(oyaw)

    def cell(j, i):  # a cell's centre (column j, row i) on the map
        u, v = (j + 0.5) * res, (i + 0.5) * res
        return o.x + oc * u - os_ * v, o.y + os_ * u + oc * v

    tri = trinary(np.asarray(grid.data, np.int8).reshape(h, w))
    gray = np.full(tri.shape, MAP_GREY, np.uint8)
    gray[tri == FREE] = 255
    # Wider walls when a cell is less than a pixel: nearest-neighbour sampling would drop most 5 cm walls.
    k = int(math.ceil(1.0 / (res * scale)))
    walls = (tri == OCCUPIED).astype(np.uint8)
    if k > 1:
        walls = cv2.dilate(walls, np.ones((k, k), np.uint8))
    gray[walls > 0] = 0
    src = np.float32([[0, 0], [1, 0], [0, 1]])
    dst = np.float32([px(*cell(j, i)) for j, i in src])
    img = cv2.warpAffine(gray, cv2.getAffineTransform(src, dst), (size, size), flags=cv2.INTER_NEAREST,
                         borderValue=MAP_GREY)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if len(trail) > 1:
        pts = np.int32([px(x, y) for x, y in trail]).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, (230, 170, 80), 2, cv2.LINE_AA)
    m = size / 2.0  # the robot: a red arrow facing up
    cv2.fillPoly(img, [np.int32([[m, m - 14], [m - 8, m + 8], [m, m + 3], [m + 8, m + 8]])], (0, 0, 230), cv2.LINE_AA)

    font, drawn = cv2.FONT_HERSHEY_SIMPLEX, []
    for mk in marks:
        u, v = px(mk["x"], mk["y"])
        if not (8 <= u <= size - 8 and 8 <= v <= size - 8):
            continue
        u, v = int(round(u)), int(round(v))
        cv2.circle(img, (u, v), 12, MARK_COLORS[mk["kind"]], -1, cv2.LINE_AA)
        cv2.circle(img, (u, v), 12, (255, 255, 255), 1, cv2.LINE_AA)
        n = str(mk["n"])
        (tw, th), _ = cv2.getTextSize(n, font, 0.55, 2)
        cv2.putText(img, n, (u - tw // 2, v + th // 2), font, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        if mk.get("label"):
            for color, width in (((255, 255, 255), 4), ((0, 0, 0), 1)):
                cv2.putText(img, mk["label"], (u + 15, v + 5), font, 0.45, color, width, cv2.LINE_AA)
        drawn.append(mk["n"])

    def tag(t, x, y):
        for color, width in (((255, 255, 255), 4), ((0, 0, 230), 1)):
            cv2.putText(img, t, (x, y), font, 0.5, color, width, cv2.LINE_AA)
    if words:
        tag("ahead", size // 2 - 22, 16)
        tag("left", 4, size // 2 + 5)
        tag("right", size - 44, size // 2 + 5)
    bar = next((b for b in (0.5, 1, 2, 5, 10) if b * scale >= 40), 10)
    x0, y0 = 10, size - 12
    cv2.line(img, (x0, y0), (x0 + int(bar * scale), y0), (0, 0, 230), 3)
    if words:
        tag(f"{bar:g} m", x0, y0 - 8)
    return img, drawn


def inside_map(grid, start, goal, margin=0.3):
    """goal (map x, y), or, when it is off the grid (or nearer its edge than margin m), the last point back along the
    line to start that is on it: Nav2 refuses a goal outside the global costmap ("Goal Coordinates ... was outside
    bounds"), and two go_to_map_place walks to "ahead" and "right", the drawing's edge 5 m out with SLAM just started,
    ended at once with the robot where it was (new_qwen3-5-9b_7). None when start is off the grid too."""
    info = grid.info
    res, w, h = info.resolution, info.width, info.height
    oyaw, o = origin_yaw(info), info.origin.position
    c, s = math.cos(oyaw), math.sin(oyaw)

    def on(x, y):
        dx, dy = x - o.x, y - o.y
        u, v = c * dx + s * dy, -s * dx + c * dy  # along the grid's columns and rows, m
        return margin <= u <= w * res - margin and margin <= v <= h * res - margin

    if on(*goal):
        return goal
    d = math.hypot(goal[0] - start[0], goal[1] - start[1])
    steps = int(d / (res / 2))
    for k in range(steps, -1, -1):
        t = k / steps if steps else 0.0
        x, y = start[0] + (goal[0] - start[0]) * t, start[1] + (goal[1] - start[1]) * t
        if on(x, y):
            return float(x), float(y)
    return None


def stand_near(grid, start, target, approach, room_m):
    """(x, y, metres from target) of where to stand to face target: a free cell with room_m to the nearest wall,
    reachable from start (the robot) through such cells, as near approach m from target as there is; when nothing
    near target is mapped yet, the reachable cell nearest it. None with no such cell near start. Not approach m
    back along the line from the robot: for the OM2780 sign on a side wall, seen 8 m down a corridor at a shallow
    angle, that point was against the wall where the map was not seen yet; Nav2 found no plan and drove the robot
    back to the lab door (new_qwen3-8-27b-think_20)."""
    info = grid.info
    res, w, h = info.resolution, info.width, info.height
    oyaw, o = origin_yaw(info), info.origin.position
    c, s = math.cos(oyaw), math.sin(oyaw)
    cells = np.asarray(grid.data, np.int8).reshape(h, w)
    room = cv2.distanceTransform((cells < 65).astype(np.uint8), cv2.DIST_L2, 3) * res
    ok = ((cells >= 0) & (cells < 25) & (room >= room_m)).astype(np.uint8)
    n, labels = cv2.connectedComponents(ok, connectivity=8)
    ii, jj = np.nonzero(ok)
    if not len(ii):
        return None
    xs = o.x + c * (jj + 0.5) * res - s * (ii + 0.5) * res  # each ok cell's centre on the map
    ys = o.y + s * (jj + 0.5) * res + c * (ii + 0.5) * res
    to_robot = np.hypot(xs - start[0], ys - start[1])
    k = int(np.argmin(to_robot))
    if to_robot[k] > 1.0:  # the robot is not near free floor with room
        return None
    mine = labels[ii, jj] == labels[ii[k], jj[k]]
    xs, ys, to_robot = xs[mine], ys[mine], to_robot[mine]
    to_target = np.hypot(xs - target[0], ys - target[1])
    near = (to_target >= approach - 0.05) & (to_target <= approach + 1.0)
    k = int(np.argmin(np.abs(to_target - approach) + 0.05 * to_robot + np.where(near, 0.0, 1e3))) if near.any() \
        else int(np.argmin(to_target))
    return float(xs[k]), float(ys[k]), float(to_target[k])


def reachable_goal(grid, start, goal, clearance):
    """goal (map x, y), or, when it is in a wall or nearer one than clearance m, the first point back along the line
    to start (the robot) that is not: in front of the wall, on the robot's side. Free floor and space not seen yet
    are left to Nav2 (it plans through the unknown: that is how the robot explores). None when the whole line is
    against walls. A goal in a wall otherwise went to Nav2, whose planner tolerance (0.5 m) took the free cell behind
    the wall: from the corridor, the robot walked back into the lab (trial new_qwen3-8-27b_15, 2026-11-19). Not
    "only floor connected to the robot": with SLAM just started, the door 2 m ahead was not seen yet, and every
    go_to_place to it was refused (new_qwen3-8-27b_18 and _19)."""
    info = grid.info
    res, w, h = info.resolution, info.width, info.height
    oyaw, o = origin_yaw(info), info.origin.position
    c, s = math.cos(oyaw), math.sin(oyaw)
    cells = np.asarray(grid.data, np.int8).reshape(h, w)
    walls = (cells >= 65).astype(np.uint8)
    room = cv2.distanceTransform(1 - walls, cv2.DIST_L2, 3) * res  # m to the nearest wall cell

    def clear(x, y):
        dx, dy = x - o.x, y - o.y
        j, i = int(math.floor((c * dx + s * dy) / res)), int(math.floor((-s * dx + c * dy) / res))
        return not (0 <= i < h and 0 <= j < w) or room[i, j] >= clearance

    gx, gy = goal
    if clear(gx, gy):
        return goal
    d = math.hypot(start[0] - gx, start[1] - gy)
    for k in range(1, int(d / (res / 2)) + 1):
        t = k * (res / 2) / d
        x, y = gx + (start[0] - gx) * t, gy + (start[1] - gy) * t
        if clear(x, y):
            return float(x), float(y)
    return None


def direction(bearing_deg):
    """A bearing (deg, + is left) in words. The 27B read mark 3's bearing 113 (behind on the left) as "on the left",
    walked on to find it ahead, and passed the turn of its task (new_qwen3-8-27b_26, 2026-11-19)."""
    b = abs(bearing_deg)
    side = "left" if bearing_deg > 0 else "right"
    if b <= 22.5:
        return "ahead"
    if b <= 67.5:
        return f"ahead-{side}"
    if b <= 112.5:
        return side
    if b <= 157.5:
        return f"behind-{side}"
    return "behind"


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def text(msg, error=False):
    return {"content": [{"type": "text", "text": msg}], "isError": error}


class Robot(Node):
    def __init__(self, cfg):
        super().__init__("mcp_server")
        self.cfg = cfg
        self.state = None
        self.state_time = 0.0
        self.objects = []
        self.visits = {}
        self.motion = threading.Lock()
        self.map_error = ""
        self.stopping = threading.Event()
        self.goal = None
        # TF only around tool calls: a Python TF listener decodes every /tf message (100/s on the robot, 20% of
        # an Orin Nano core with nothing asked of it). Opened by tf_in_use, closed tf_idle_s after the last call.
        self.tf_buffer = Buffer()
        self.tf_listener = None
        self.tf_lock = threading.Lock()
        self.tf_users = 0
        self.tf_opened = 0.0
        self.tf_last = 0.0
        self.create_timer(5.0, self._tf_close_idle)
        # locate: what the last look saw, and object_mapper's lidar settings.
        self.seen = None
        # look's subscriptions, made and destroyed in the HTTP thread while the executor runs. The executor thread, when
        # it is about to read one as it is destroyed, raises before its group's ending_execution: in the node's default (mutually
        # exclusive) group, that group then stayed busy and no callback of the node ran again (no /robot_state, no
        # camera; 2026-11-04). A reentrant group keeps no such state. The TF listener has its own reentrant group.
        self.look_group = ReentrantCallbackGroup()
        # What find_something found, on /objects for the app's map while object_mapper does not publish there.
        self.found = []
        om = load_config().get("object_mapper") or {}
        self.cloud_topic = om.get("cloud", "/lidar/points_filtered")
        self.floor_z = float(om.get("floor_z", 0.0))
        self.floor_margin = float(om.get("floor_margin", 0.12))
        self.max_shift = float(om.get("max_depth_shift", 0.3))
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/robot_state", self._state_cb, 10)
        self.create_subscription(String, "/objects", self._objects_cb, latched)
        self.found_pub = self.create_publisher(String, "/objects", latched)
        self.create_subscription(String, "/objects/clear", self._clear_cb, 1)
        # /map_open (map_open: /map with the space ahead the lidar sees open, as the app shows it), else /map.
        self.raw_grid, self.open_grid = None, None
        self.create_subscription(OccupancyGrid, "/map", self._map_cb, latched)
        self.create_subscription(OccupancyGrid, "/map_open", self._map_open_cb, latched)
        # see_map: where the robot started (the first position on the map) and the way it walked since, read only
        # while TF is open for a tool call (the robot moves only in one). /objects/clear (thor_trial sends it) starts
        # them again.
        self.start = None
        self.trail = []
        # Every mark given a number in this run (_numbered): a mark keeps its number while it stays about in place.
        self.mark_book = []
        self.create_timer(0.5, self._track)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel/llm", 10)
        self.skill_client = self.create_client(Skill, "/skill")
        try:
            from nav2_msgs.action import NavigateToPose
            from rclpy.action import ActionClient
            self.NavigateToPose = NavigateToPose
            self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        except ImportError:
            self.nav = None

    def _state_cb(self, msg):
        self.state = json.loads(msg.data)
        self.state_time = time.monotonic()

    def _map_cb(self, msg):
        self.raw_grid = msg

    def _map_open_cb(self, msg):
        self.open_grid = msg

    @property
    def grid(self):
        return self.open_grid if self.open_grid is not None else self.raw_grid

    def _objects_cb(self, msg):
        self.objects = json.loads(msg.data).get("objects", [])
        ids = {o["id"] for o in self.objects}
        self.visits = {k: v for k, v in self.visits.items() if k in ids}

    def _clear_cb(self, msg):
        self.start, self.trail, self.mark_book = None, [], []
        self.open_grid = None  # a new trial's SLAM starts a new map (and map_open with it)
        if self.found:
            self.found = []
            self._publish_found()

    def _track(self):
        if self.tf_listener is None:
            return
        p = self._pose()
        if p is None or p[3] != "map":
            return
        if self.start is None:
            self.start = p[:3]
        if not self.trail or math.hypot(p[0] - self.trail[-1][0], p[1] - self.trail[-1][1]) > 0.1:
            self.trail.append(p[:2])

    def mapper_on(self):
        """object_mapper publishes /objects (this node's own publisher, for find_something, does not count)."""
        return any(i.node_name != self.get_name() for i in self.get_publishers_info_by_topic("/objects"))

    def objects_on(self):
        """config.yaml mcp.objects: true, false, or auto (on while object_mapper publishes /objects)."""
        mode = self.cfg.get("objects", "auto")
        if mode == "auto":
            return self.mapper_on()
        return bool(mode)

    @staticmethod
    def _label(what):
        """'my shoe', 'the shoe' and 'Shoe' are all 'shoe'."""
        return re.sub(r"^((the|a|an|my|your|his|her|their|our|this|that)\s+)+", "", what.strip().lower())

    def _add_found(self, what, x, y):
        """The same name found again within 1 m is the same thing, moved to the new point."""
        label = self._label(what)
        f = next((f for f in self.found if f["label"] == label and math.hypot(f["x"] - x, f["y"] - y) < 1.0), None)
        if f is None:
            f = {"id": max((f["id"] for f in self.found), default=0) + 1, "label": label, "sightings": 0}
            self.found.append(f)
        f.update(x=x, y=y, sightings=f["sightings"] + 1, last_seen=round(time.time(), 2))
        self._publish_found()

    def _publish_found(self):
        if self.mapper_on():
            return
        objects = [dict(f, z=0.0, labels={f["label"]: f["sightings"]}) for f in self.found]
        self.found_pub.publish(String(data=json.dumps({"frame": "map", "objects": objects})))

    def fresh(self):
        if self.state is None or time.monotonic() - self.state_time > 1.0:
            return None
        return self.state

    @contextlib.contextmanager
    def tf_in_use(self):
        with self.tf_lock:
            if self.tf_listener is None:
                self.tf_buffer = Buffer()  # new: the old one stopped being filled when it closed
                self.tf_listener = TransformListener(self.tf_buffer, self)
                self.tf_opened = time.monotonic()
            self.tf_users += 1
        try:
            yield
        finally:
            with self.tf_lock:
                self.tf_users -= 1
                self.tf_last = time.monotonic()

    def _tf_close_idle(self):
        with self.tf_lock:
            if (self.tf_listener is not None and self.tf_users == 0
                    and time.monotonic() - self.tf_last > float(self.cfg.get("tf_idle_s", 30.0))):
                self.tf_listener.unregister()
                self.tf_listener = None

    def pose(self):
        """(x, y, yaw, frame) of base_footprint: map when Nav2/SLAM runs, else odom. Just after tf_in_use opened
        the listener, waits up to a second for the first transforms."""
        end = self.tf_opened + 1.0
        while True:
            p = self._pose()
            if (p is not None and p[3] == "map") or time.monotonic() >= end:
                return p
            time.sleep(0.02)

    def _pose(self):
        for frame in ("map", "odom"):
            try:
                t = self.tf_buffer.lookup_transform(frame, "base_footprint", Time())
            except TransformException as e:
                if frame == "map":
                    self.map_error = str(e).splitlines()[0][:200]
                continue
            p = t.transform.translation
            return p.x, p.y, yaw_of(t.transform.rotation), frame
        return None

    def wait(self, future, timeout):
        end = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > end:
                return False
            time.sleep(0.02)
        return True

    # --- tools ---

    def get_state(self):
        s = self.fresh()
        if s is None:
            return text("no /robot_state: is the driver running?", True)
        out = {k: s.get(k) for k in ("mode", "posture", "policy", "estop", "safety_blocked", "trip_reason",
                                     "numb", "torque_on", "tilt_deg", "velocity")}
        p = self.pose()
        out["position"] = None if p is None else {"x": round(p[0], 2), "y": round(p[1], 2),
                                                  "yaw_deg": round(math.degrees(p[2])), "frame": p[3]}
        out["navigating"] = self.goal is not None
        out["busy"] = self.motion.locked()
        out["battery_pct"] = (s.get("battery") or {}).get("soc")
        out["hottest_motor"] = s.get("hottest")
        return text(json.dumps(out))

    def list_objects(self, label=""):
        p = self.pose()
        out = []
        for o in self.objects:
            if label and label.lower() not in o["label"].lower():
                continue
            item = {"id": o["id"], "label": o["label"], "x": o["x"], "y": o["y"], "sightings": o["sightings"],
                    "done": self.visits.get(o["id"], [])}
            if p is not None:
                dx, dy = o["x"] - p[0], o["y"] - p[1]
                bearing = math.atan2(dy, dx) - p[2]
                item["distance_m"] = round(math.hypot(dx, dy), 2)
                item["bearing_deg"] = round(math.degrees(math.atan2(math.sin(bearing), math.cos(bearing))))
            out.append(item)
        out.sort(key=lambda o: o.get("distance_m", 0.0))
        if not out:
            return text("no objects mapped yet" + (f" matching '{label}'" if label else "")
                        + " (is object_mapper running?)")
        return text(json.dumps(out))

    def frontiers(self):
        g = self.grid
        if g is None:
            return text("no /map yet: is navigation (SLAM) running?", True)
        p = self.pose()
        out, explored = self._frontiers(g, p if p is not None and p[3] == "map" else None)
        if not out:
            return text(f"no frontiers: the map is closed ({explored} m2 explored)")
        return text(json.dumps({"explored_m2": explored,
                                "frontiers": [{k: v for k, v in f.items() if k != "parts"} for f in out]}))

    def _frontiers(self, g, p, keep=0):
        """(the frontiers, nearest first, at most frontiers_max (keep=None: all); the m2 explored). p: the pose on g,
        or None."""
        w, h, res = g.info.width, g.info.height, g.info.resolution
        ox, oy = g.info.origin.position.x, g.info.origin.position.y
        d = g.data
        clear = max(1, int(round(float(self.cfg.get("frontier_clearance", 0.2)) / res)))

        def free(i):
            return 0 <= d[i] < 25

        def near_wall(i):
            x, y = i % w, i // w
            for yy in range(max(0, y - clear), min(h, y + clear + 1)):
                row = yy * w
                for xx in range(max(0, x - clear), min(w, x + clear + 1)):
                    if d[row + xx] >= 65:
                        return True
            return False

        # Free space narrower than the robot counts as unknown here: one beam's strip of free cells through a doorway
        # (map_open, SLAM) made an "unexplored" mark at its end, which the agent took for the opening to turn left
        # at, 2 m before the crossing (new_qwen3-8-27b-think_11). Not dropped alone: then a corridor ending in
        # separate beam stripes lost its mark ahead, its edge cut into pieces under frontier_min_m between the stripes
        # (new_qwen3-8-27b-think_12). Wide: what a frontier_width_m disc covers (morphological opening), after
        # unknown gaps up to frontier_gap_m inside free space are closed: a corridor seen ahead, split along by one
        # missing beam, was two strips too narrow each (_12 too).
        k = max(1, int(round(float(self.cfg.get("frontier_width_m", 0.6)) / res))) | 1
        kg = max(1, int(round(float(self.cfg.get("frontier_gap_m", 0.25)) / res))) | 1
        cells = np.asarray(d, np.int8).reshape(h, w)
        free_ = ((cells >= 0) & (cells < 25)).astype(np.uint8)
        closed = cv2.morphologyEx(free_, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg)))
        closed[cells >= 65] = 0  # never through a wall
        wide = cv2.morphologyEx(closed, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).ravel().tolist()

        def beyond(n):  # unknown, or free but not wide: never a wall
            return not wide[n] and d[n] < 65

        edge = set()
        for i in range(w, w * (h - 1)):
            x = i % w
            if 0 < x < w - 1 and wide[i] and (beyond(i - 1) or beyond(i + 1) or beyond(i - w) or beyond(i + w)) \
                    and not near_wall(i):
                edge.add(i)
        min_cells = float(self.cfg.get("frontier_min_m", 0.6)) / res
        out = []
        while edge:
            todo, cells = [edge.pop()], []
            while todo:
                i = todo.pop()
                cells.append(i)
                for n in (i - 1, i + 1, i - w, i + w, i - w - 1, i - w + 1, i + w - 1, i + w + 1):
                    if n in edge:
                        edge.remove(n)
                        todo.append(n)
            if len(cells) < min_cells:
                continue
            cx = sum(i % w for i in cells) / len(cells)
            cy = sum(i // w for i in cells) / len(cells)
            c = min(cells, key=lambda i: (i % w - cx) ** 2 + (i // w - cy) ** 2)
            item = {"x": round(ox + (c % w + 0.5) * res, 2), "y": round(oy + (c // w + 0.5) * res, 2),
                    "size_m": round(len(cells) * res, 1)}
            if p is not None:
                dx, dy = item["x"] - p[0], item["y"] - p[1]
                b = math.atan2(dy, dx) - p[2]
                item["distance_m"] = round(math.hypot(dx, dy), 1)
                item["bearing_deg"] = round(math.degrees(math.atan2(math.sin(b), math.cos(b))))
                item["direction"] = direction(item["bearing_deg"])
                # Its parts by direction (_openings): a crossing is one edge, centred ahead, that goes left and right.
                parts = {}
                blind = float(self.cfg.get("openings_blind_m", 0.8))  # the floor the lidar does not see around it
                for i in cells:
                    ex, ey = ox + (i % w + 0.5) * res - p[0], oy + (i // w + 0.5) * res - p[1]
                    if math.hypot(ex, ey) < blind:
                        continue
                    eb = math.degrees(math.atan2(ey, ex) - p[2])
                    part = parts.setdefault(direction(math.degrees(math.atan2(math.sin(math.radians(eb)),
                                                                              math.cos(math.radians(eb))))), [0, 99.0])
                    part[0] += 1
                    part[1] = min(part[1], math.hypot(ex, ey))
                item["parts"] = [{"direction": k, "size_m": round(n * res, 1), "distance_m": round(dist, 1)}
                                 for k, (n, dist) in parts.items()]
            out.append(item)
        out.sort(key=lambda o: o.get("distance_m", -o["size_m"]))
        explored = round(sum(1 for v in d if v >= 0) * res * res)
        return (out if keep is None else out[:int(self.cfg.get("frontiers_max", 8))]), explored

    def see_map(self):
        g = self.grid
        if g is None:
            return text("no /map yet: is navigation (SLAM) running?", True)
        p = self.pose()
        if p is None or p[3] != "map":
            return text(f"robot position on the map unknown ({self.map_error}): is navigation running?", True)
        data, out, _ = self._map_view(g, p)
        return {"content": [{"type": "image", "data": base64.b64encode(data).decode(), "mimeType": "image/jpeg"},
                            {"type": "text", "text": json.dumps(out)}], "isError": False}

    def _map_view(self, g, p, words=True):
        """see_map's drawing of g around pose p: (the JPEG, its text as a dict, (radius m, size px)); words: draw_map's.
        """
        if self.start is None:  # _track records it only 0.5 s after TF opens; a first call can come before that
            self.start = p[:3]
        frontiers, explored = self._frontiers(g, p)
        marks = []
        if self.start is not None:
            marks.append({"kind": "start", "x": self.start[0], "y": self.start[1]})
        # find_something's things; object_mapper's too when it runs (then /objects is its, and found is apart).
        for o in self.found + (self.objects if self.mapper_on() else []):
            marks.append({"kind": "thing", "label": o["label"], "x": o["x"], "y": o["y"]})
        for f in frontiers:
            marks.append({"kind": "unexplored", "x": f["x"], "y": f["y"], "size_m": f["size_m"]})
        self._numbered(marks)
        for mk in marks:
            dx, dy = mk["x"] - p[0], mk["y"] - p[1]
            b = math.atan2(dy, dx) - p[2]
            mk.update(x=round(mk["x"], 2), y=round(mk["y"], 2), distance_m=round(math.hypot(dx, dy), 1),
                      bearing_deg=round(math.degrees(math.atan2(math.sin(b), math.cos(b)))))
            mk["direction"] = direction(mk["bearing_deg"])
            # Under the robot (the start, before it walks): its bearing is noise. The start mark said -25 deg,
            # "ahead-right", and the 9B asked for "the corridor going ahead (ahead-right from current position)"; the
            # vision model put it in the lab, not at the corridor's marks 3 and 4 (new_qwen3-5-9b_18).
            if mk["distance_m"] < float(self.cfg.get("mark_here_m", 0.3)):
                del mk["bearing_deg"]
                mk["direction"] = "here"
        # As far out as the marks and the mapped floor go, so the whole known map shows while it is small.
        info = g.info
        cells = np.asarray(g.data, np.int8).reshape(info.height, info.width)
        rows, cols = np.nonzero(cells >= 0)
        far = 0.0
        if len(rows):
            oyaw, o = origin_yaw(info), info.origin.position
            u, v = (cols + 0.5) * info.resolution, (rows + 0.5) * info.resolution
            x = o.x + math.cos(oyaw) * u - math.sin(oyaw) * v
            y = o.y + math.sin(oyaw) * u + math.cos(oyaw) * v
            far = float(np.max(np.maximum(np.abs(x - p[0]), np.abs(y - p[1]))))
        far = max([far] + [mk["distance_m"] for mk in marks])
        radius = min(max(far + 0.5, float(self.cfg.get("map_view_min_m", 3.0))),
                     float(self.cfg.get("map_view_max_m", 15.0)))
        size = int(self.cfg.get("map_image_px", 512))
        img, drawn = draw_map(g, p, radius, size, marks, self.trail + [p[:2]], words)
        for mk in marks:
            if mk["n"] not in drawn:
                mk["in_view"] = False
        data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        # "not north": the 27B wrote "I'm facing roughly north (the arrow points up)" and lost left and right over
        # two long answers (54 s), as its marks moved between calls (new_qwen3-8-27b_20).
        out = {"view": f"the robot is the red arrow at the centre; up is the way it faces now, not north: the drawing "
                       f"turns with the robot, so after a turn the marks are elsewhere (their direction says where: "
                       f"behind means you passed it); each mark keeps its number while it is there; "
                       f"{2 * radius:.0f} m across",
               "explored_m2": explored, "marks": marks}
        if not frontiers:
            out["note"] = "no unexplored edges: the map is closed"
        return data, out, (radius, size)

    def _numbered(self, marks):
        """Each mark's n: the start 1; another its number from before (mark_book) when one of its kind (a thing: and
        label) was within mark_match_m, else a new one. Numbered again on each call, the marks after a walk were
        other places: the 9B asked for "mark 3 (ahead, according to the earlier map view)", that number from before
        the walk, and walked back 1 m toward the lab (new_qwen3-5-9b_19). A mark that is gone keeps its number
        unused."""
        near = float(self.cfg.get("mark_match_m", 1.0))
        taken = set()
        for mk in marks:
            if mk["kind"] == "start":
                mk["n"] = 1
                continue
            same = [b for b in self.mark_book if b["kind"] == mk["kind"] and b.get("label") == mk.get("label")
                    and b["n"] not in taken and math.hypot(b["x"] - mk["x"], b["y"] - mk["y"]) <= near]
            if same:
                b = min(same, key=lambda b: math.hypot(b["x"] - mk["x"], b["y"] - mk["y"]))
                b.update(x=mk["x"], y=mk["y"])
            else:
                b = {"n": max([1] + [b["n"] for b in self.mark_book]) + 1, "kind": mk["kind"],
                     "label": mk.get("label"), "x": mk["x"], "y": mk["y"]}
                self.mark_book.append(b)
            mk["n"] = b["n"]
            taken.add(b["n"])

    def go_to_map_place(self, where, task=""):
        """The vision model's point for `where` on see_map's drawing (its own call, as go_to_place's: the agent's own
        points miss), or a mark's number, then Nav2 there (_go_to moves it out of a wall)."""
        where = str(where).strip()
        if not where:
            return text("say where: the place on the map, in words, or a mark's number", True)
        g = self.grid
        if g is None:
            return text("no /map yet: is navigation (SLAM) running?", True)
        p = self.pose()
        if p is None or p[3] != "map":
            return text(f"robot position on the map unknown ({self.map_error}): is navigation running?", True)
        # Without its words: asked for "ahead" and "right", the vision model pointed at those words on the drawing's
        # edges, past the map (new_qwen3-5-9b_7).
        data, view, (radius, size) = self._map_view(g, p, words=False)
        image = base64.b64encode(data).decode()
        # "mark 3" or "#3" anywhere, or the number alone: the 27B wrote "the large unexplored area to the upper right,
        # mark 3", the vision model then pointed into grey 13.5 m away, not at mark 3 (3.6 m; new_qwen3-8-27b_20).
        # "marks 3 and 4": the first (the 9B saw the corridor as marks 3 and 4, new_qwen3-5-9b_18).
        number = (re.search(r"(?:\bmarks?\s*(?:number\s*)?|#)(\d+)\b", where, re.I)
                  or re.fullmatch(r"(?:the\s+)?(?:number\s*)?(\d+)", where, re.I))
        if number:
            # The marks now (numbers kept from see_map's, _numbered): a mark that has moved a little is where it is now.
            mk = next((mk for mk in view["marks"] if mk["n"] == int(number.group(1))), None)
            if mk is None:
                now = ", ".join(str(mk["n"]) for mk in view["marks"])
                return text(f"no mark {number.group(1)} now (that edge is explored, or gone from the map); the marks "
                            f"now: {now}; call see_map to see them", True)
            gx, gy = mk["x"], mk["y"]
            m = size / 2.0 / radius  # its point in the drawing, for the person
            c, s_ = math.cos(p[2]), math.sin(p[2])
            dx, dy = gx - p[0], gy - p[1]
            point = [(size / 2.0 + m * (s_ * dx - c * dy)) * 1000.0 / size,
                     (size / 2.0 - m * (c * dx + s_ * dy)) * 1000.0 / size]
            if mk["kind"] == "thing":  # the thing itself: stop in front of it, as go_to_place does
                stop, d = float(self.cfg.get("approach", 0.6)), math.hypot(dx, dy)
                gx, gy = (gx - stop * dx / d, gy - stop * dy / d) if d > stop else (p[0], p[1])
        else:
            try:
                point, said = self._point(image, where, MAP_NOTE)
            except RuntimeError as e:
                return text(str(e), True)
            if point is None:
                return text(f"{where} not found on the map (the vision model said: {said}); say it another way, "
                            "or call see_map", True)
            # Thousandths of the drawing to the map: draw_map's px() turned back.
            a = (point[0] / 1000.0 * size - size / 2.0) * 2.0 * radius / size
            b = (size / 2.0 - point[1] / 1000.0 * size) * 2.0 * radius / size
            c, s_ = math.cos(p[2]), math.sin(p[2])
            gx, gy = p[0] + s_ * a + c * b, p[1] - c * a + s_ * b
        at = {"x": round(gx, 2), "y": round(gy, 2), "point_thousandths": [round(v) for v in point],
              "distance_m": round(math.hypot(gx - p[0], gy - p[1]), 1)}
        shown = self._note(json.dumps(at) + "; walking there", pointed(image, [(point, where)]))
        moved, spotted = self._walk(task, "go_to_map_place", self._go_to_open, gx, gy, at)
        if spotted:
            return self._spotted(json.dumps(at), spotted)
        out = text(json.dumps(at) + "; " + moved["content"][0]["text"]
                   + ("" if moved["isError"] else "; look to see where you are") + self._openings(), moved["isError"])
        if not shown:
            out["content"].append(pointed(image, [(point, where)]))
        return out

    def go_to(self, x, y, yaw_deg=None):
        return self._motion("go_to", self._go_to, float(x), float(y), yaw_deg)

    def go_to_object(self, id, distance=None):
        o = next((o for o in self.objects if o["id"] == int(id)), None)
        if o is None:
            return text(f"no object {id}; call list_objects", True)
        p = self.pose()
        if p is None or p[3] != "map":
            return text(f"robot position on the map unknown ({self.map_error}): is navigation running?", True)
        d = float(distance if distance is not None else self.cfg.get("approach", 0.6))
        dx, dy = o["x"] - p[0], o["y"] - p[1]
        dist = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        gx, gy = (p[0], p[1]) if dist <= d else (o["x"] - d * dx / dist, o["y"] - d * dy / dist)
        return self._motion("go_to_object", self._go_to, gx, gy, math.degrees(yaw), o)

    def skill(self, name, seconds=0.0):
        name = str(name).strip().lower()
        if name in VISIT_SKILLS and name not in SKILLS:
            return text(f"{name} is done at an object: call visit('{name}', id) or visit('{name}', x=, y=)", True)
        if name not in SKILLS:
            return text(f"unknown skill '{name}'; one of {', '.join(SKILLS)}", True)
        return self._motion(name, self._skill, name, float(seconds or 0.0))

    def visit(self, trick, id=None, x=None, y=None):
        trick = str(trick).strip().lower()
        if trick not in VISIT_SKILLS:
            return text(f"unknown trick '{trick}'; one of {', '.join(VISIT_SKILLS)}", True)
        if id is None:
            if x is None or y is None:
                return text("give the object's id, or its x and y on the map", True)
            x, y = float(x), float(y)
            # The 2B agent gave its own position after go_to stopped 0.65 m short of the trash can find_something
            # found, and peed with no object beside it, facing the can (2026-11-04). A known object near x, y is
            # the one meant; with none there, the robot's own position is no object.
            near = min(self.objects, key=lambda o: math.hypot(o["x"] - x, o["y"] - y), default=None)
            radius = float(self.cfg.get("visit_radius", 1.0))
            if near is not None and math.hypot(near["x"] - x, near["y"] - y) <= radius:
                return self._motion("visit", self._visit, near, trick)
            p = self.pose()
            if p is not None and math.hypot(x - p[0], y - p[1]) < 0.4:
                return text(f"({x:.2f}, {y:.2f}) is where the robot stands, not an object: give the thing's x, y "
                            "(find_something gives it)", True)
            return self._motion("visit", self._visit, {"x": x, "y": y}, trick)
        o = next((o for o in self.objects if o["id"] == int(id)), None)
        if o is None:
            return text(f"no object {id}; call list_objects", True)
        return self._motion("visit", self._visit, o, trick)

    def move(self, forward=0.0, sideways=0.0, turn_left=0.0, turn_right=0.0):
        turn = float(turn_left or 0.0) - float(turn_right or 0.0)
        return self._motion("move", self._move, float(forward or 0.0), float(sideways or 0.0), turn)

    def stop(self):
        self.stopping.set()
        goal = self.goal
        if goal is not None:
            self.wait(goal.cancel_goal_async(), 2.0)
            return text("stopped: navigation canceled")
        self.cmd_pub.publish(Twist())
        if self.motion.locked():
            return text("a skill is running; it ends on its own (the joystick or app can take over)")
        return text("stopped")

    def look(self, boxes=False):
        cam = self.cfg.get("camera") or "front"
        topic = f"/camera/{cam}/detections/image/compressed" if boxes else f"/camera/{cam}/image_raw/compressed"
        got, infos, clouds = [], [], []
        g = self.look_group
        subs = [self.create_subscription(CompressedImage, topic, got.append, qos_profile_sensor_data, callback_group=g),
                self.create_subscription(CameraInfo, f"/camera/{cam}/camera_info", infos.append, 2, callback_group=g),
                self.create_subscription(PointCloud2, self.cloud_topic, clouds.append, qos_profile_sensor_data,
                                         callback_group=g)]
        try:
            end = time.monotonic() + 3.0
            while not got and time.monotonic() < end:
                time.sleep(0.02)
            # For locate: camera_info and a few lidar clouds (the filtered cloud comes at about 15 Hz), and TF open
            # long enough that the newest photo and clouds are inside its buffer (it starts empty at each open).
            end = time.monotonic() + 1.5
            while got and (not infos or len(clouds) < 3 or time.monotonic() < self.tf_opened + 0.5) \
                    and time.monotonic() < end:
                time.sleep(0.02)
        finally:
            for sub in subs:
                self.destroy_subscription(sub)
        if not got:
            what = "object_detector" if boxes else "camera_bridge (launcher [I])"
            return text(f"no image on {topic} in 3 s: is {what} running?", True)
        image = got[-1]
        data, mime, sent = self._shrink(bytes(image.data), image.format)
        why = self._keep_for_locate(image, infos[-1] if infos else None, clouds, sent)
        size = f"photo {sent[0]} x {sent[1]} px" if sent else "photo"
        note = (f"{size}; find_something cannot use it: {why}" if why
                else f"{size}; go_to_place walks to a thing or place in it, find_something maps a thing for visit")
        return {"content": [{"type": "image", "data": base64.b64encode(data).decode(), "mimeType": mime},
                            {"type": "text", "text": note}], "isError": False}

    def find_something(self, what):
        """look, the vision model's box for `what` in that photo (asked on its own: inside the agent's context the
        2B model's boxes missed 5 times out of 5, alone 0 out of 5), then locate."""
        what = str(what).strip()
        if not what:
            return text("say what to find: the thing's name", True)
        # Already on /objects (found before, or object_mapper's): its place on the map, with no photo, so it is found
        # while out of view too (and ~5 s faster). Of several, the nearest.
        known = [dict(o, **self._toward(o["x"], o["y"])) for o in self.objects if o["label"] == self._label(what)]
        if known:
            o = min(known, key=lambda o: o.get("distance_m", 0.0))
            out = {"x": o["x"], "y": o["y"], "from": "on the map (found before; no photo taken)"}
            return text(json.dumps(dict(out, **{k: o[k] for k in ("distance_m", "bearing_deg") if k in o})))
        seen = self.look()
        if seen["isError"]:
            return seen
        if self.seen is None:
            return text(seen["content"][-1]["text"], True)
        image = next(c["data"] for c in seen["content"] if c["type"] == "image")
        check = bool(self.cfg.get("vlm_check", True))
        ask = (f'Is there any "{what}" in this image? If not, answer only: none. If yes, output its bbox_2d in JSON '
               "format." if check else f"Locate {what} in this image. Output its bbox_2d in JSON format.")
        try:
            said = self._vision(image, ask)
            box = BOX.search(said)
            if box is None:
                return text(f"{what} not found in the photo (the vision model said: {' '.join(said.split())[:150]}); "
                            "name another thing you can see, or turn and try again", True)
            box = [float(v) for v in box.groups()]
            if check:
                ok, said = self._confirm(image, box, what)
                if not ok:
                    return text(f"{what} not found in the photo (the vision model's box, shown alone, is not one: "
                                f"{said}); name another thing you can see, or turn and try again", True)
        except RuntimeError as e:
            return text(str(e), True)
        res = self.locate(box=box, thousandths=True)
        if res["isError"]:
            return res
        out = json.loads(res["content"][0]["text"])
        out["box_thousandths"] = [round(v) for v in box]
        self._add_found(what, out["x"], out["y"])
        res = text(json.dumps(out))
        res["content"].append(boxed(image, box, self._label(what)))
        return res

    def go_to_place(self, where, facing="", task=""):
        """look, the vision model's point for `where` in that photo, then Nav2 there (see _seen_point), arriving
        turned toward the point for `facing` when given, else toward the most open way there (_open_heading). Each
        point is asked on its own, as find_something's box: in the agent's own tool call the 2B model's points for
        "the floor below the flag" landed on the wall above it (2026-11-03), and asked for both in one call, the 2B
        gave one point for both 6 times in 9 (2026-11-04)."""
        where, facing = str(where).strip(), str(facing or "").strip()
        if not where:
            return text("say where: the place, in words", True)
        seen = self.look()
        if seen["isError"]:
            return seen
        if self.seen is None:
            return text(seen["content"][-1]["text"], True)
        image = next(c["data"] for c in seen["content"] if c["type"] == "image")
        p = self.pose()
        try:
            point, said = self._point(image, where)
            if point is None:
                return text(f"{where} not found in the photo (the vision model said: {said}); say it another way, "
                            "name a thing near it, or turn and try again", True)
            at, stop = self._seen_point(point, p)
            gx, gy = at["x"], at["y"]
            tx, ty = gx, gy  # what it goes to, before stopping short of it
            if stop and p is not None:  # a thing or a wall: in front of it, not into it
                d = math.hypot(gx - p[0], gy - p[1])
                gx, gy = (gx - stop * (gx - p[0]) / d, gy - stop * (gy - p[1]) / d) if d > stop else (p[0], p[1])
            # At most place_max_m toward it, then the agent looks again. A floor point near the horizon is metres
            # per pixel: "the middle of the corridor ahead" was 9.6 m, at the far end, past the junction the task
            # turned at (new_qwen3-8-27b_20).
            far = float(self.cfg.get("place_max_m", 4.0))
            d = math.hypot(gx - p[0], gy - p[1]) if p is not None else 0.0
            if d > far:
                gx, gy = p[0] + (gx - p[0]) * far / d, p[1] + (gy - p[1]) * far / d
                at["walks"] = f"{far:g} m of the {d:.1f} m toward it: look again there"
            at["point_thousandths"] = [round(c) for c in point]
            marks, yaw_deg, why = [(point, where)], None, ""
            if facing:
                face, _ = self._point(image, facing)
                if face is None:
                    why = f"{facing} not found in the photo"
                else:
                    fat, _ = self._seen_point(face, p)
                    marks.append((face, f"facing: {facing}"))
                    if math.hypot(fat["x"] - gx, fat["y"] - gy) < 0.2:
                        why = f"{facing} is where it stops"
                    elif p is not None and math.hypot(gx - p[0], gy - p[1]) > 0.3 \
                            and (fat["x"] - gx) * (gx - p[0]) + (fat["y"] - gy) * (gy - p[1]) < 0:
                        # Behind the end of the walk: never a thing to face there. "The corridor stretching ahead"
                        # was the floor near the robot; faced on arrival, 4 m into the corridor, it turned the robot
                        # back, and the agent walked back to the lab (new_qwen3-8-27b_31).
                        why = f"{facing} is behind where it stops"
                    else:
                        yaw_deg = math.degrees(math.atan2(fat["y"] - gy, fat["x"] - gx))
                        at["facing"] = {"what": facing, "x": fat["x"], "y": fat["y"], "from": fat["from"]}
            # Without facing: the most open way, chosen on arrival (_go_to_open). Facing the way it walked, at a
            # corridor's side it faced the wall and move forward went into it (2026-11-04): "corridor" was the far
            # wall seen through its door ("lidar, 22 points"), so facing what the point is on failed too. With
            # facing required, the 2B agent called go_to_place first 0 times in 10, against 10 in 10. Things go
            # through find_something, or facing.
            if yaw_deg is None and why:
                at["facing"] = why
        except RuntimeError as e:
            return text(str(e), True)
        arrow = self._heading_arrow(gx, gy, math.radians(yaw_deg)) if yaw_deg is not None else None
        # The photo with its points before the walk: with the result, the app showed where it went only on arrival.
        shown = self._note(json.dumps(at) + "; walking there", pointed(image, marks, arrow))
        if yaw_deg is None and (stop or "walks" in at):
            # A thing or a wall, or not there yet: face it. Turned to the most open way, the robot 1.5 m from the
            # 2780 sign (4 m of 8, then -50 deg down the corridor) had it at the edge of its next photo
            # (new_qwen3-8-27b_27).
            yaw_deg = math.degrees(math.atan2(ty - gy, tx - gx)) if math.hypot(tx - gx, ty - gy) > 0.05 else None
            at["facing"] = (why + ": " if why else "") + "toward it"
            moved, spotted = self._walk(task, "go_to_place", self._go_to, gx, gy, yaw_deg)
        elif yaw_deg is None:
            moved, spotted = self._walk(task, "go_to_place", self._go_to_open, gx, gy, at)
        else:
            moved, spotted = self._walk(task, "go_to_place", self._go_to, gx, gy, yaw_deg)
        if spotted:
            return self._spotted(json.dumps(at), spotted)
        out = text(json.dumps(at) + "; " + moved["content"][0]["text"] + self._openings(), moved["isError"])
        if not shown:
            out["content"].append(pointed(image, marks, arrow))
        return out

    def _openings(self):
        """"; openings near: left 1.5 m (6 m wide), ..." from /map where the robot stands now: the widest unexplored
        edges within openings_m, at most openings_max, nearest first; "" with none or no map. The camera sees only
        ahead, and the agent seldom calls see_map while it walks: three times it walked through the crossing its task
        turned left at, with the side corridor on the map (new_qwen3-8-27b_20, _26, _28)."""
        g = self.grid
        p = self.pose()
        if g is None or p is None or p[3] != "map":
            return ""
        edges, _ = self._frontiers(g, p, keep=None)
        # Each edge by its parts in each direction: the crossing at the middle of a corridor was "ahead 1.8 m (26.4 m
        # wide)", its centre; the agent turned left at once, into a wall, 2 m short of it (new_qwen3-8-27b_32).
        near = [part for f in edges for part in f.get("parts", [])
                if part["distance_m"] <= float(self.cfg.get("openings_m", 6.0))
                and part["size_m"] >= float(self.cfg.get("openings_min_m", 1.0))]
        near = sorted(near, key=lambda f: -f["size_m"])[:int(self.cfg.get("openings_max", 3))]
        if not near:
            return ""
        near.sort(key=lambda f: f["distance_m"])
        return "; openings near: " + ", ".join(f"{f['direction']} {f['distance_m']:g} m ({f['size_m']:g} m wide)"
                                               for f in near)

    def _go_to_open(self, x, y, at):
        """_go_to (x, y) facing the way it walks; there, only with a wall ahead nearer than arrive_clear_m, a turn to
        the most open way on /map (_open_heading), written into at["facing"]. Chosen before the walk, the place was
        mostly not mapped yet: every way scored about the same (rays through unknown count half and pass unmapped
        walls), and +40 deg won by 2%, into the corridor's wall (new_qwen3-8-27b_20, 2026-11-19); on arrival the walls
        around are mapped. Not always the most open way: at a crossing every way is open, it turned +90 into a side
        corridor, the agent then turned left by its task as if still facing along the corridor, and walked back
        (new_qwen3-8-27b_34). "Ahead" stays the way it was going."""
        moved = self._go_to(x, y, None)
        if moved["isError"] or self.stopping.is_set():
            return moved
        p = self.pose()
        if p is None or p[3] != "map":
            return moved
        clear = self._clear_ahead(p, float(self.cfg.get("arrive_clear_m", 1.5)))
        if clear is None:
            at["facing"] = "the way it walked"
            return moved
        yaw = self._open_heading(p[0], p[1], p[2])
        if yaw is None:
            return moved
        turn = math.degrees(math.atan2(math.sin(yaw - p[2]), math.cos(yaw - p[2])))
        if abs(turn) < 15.0:
            at["facing"] = "the way it walked: the most open way there"
            return moved
        turned = self._go_to(p[0], p[1], math.degrees(yaw))
        at["facing"] = f"a wall {clear:.1f} m ahead: the most open way there, {turn:+.0f} deg from the way it walked"
        if turned["isError"]:
            return text(moved["content"][0]["text"] + "; the turn there failed: " + turned["content"][0]["text"],
                        True)
        return text(moved["content"][0]["text"] + f"; then turned {turn:+.0f} deg there (a wall {clear:.1f} m ahead), "
                    "to the most open way")

    def _clear_ahead(self, p, reach):
        """Metres to the first wall on /map straight ahead of pose p, over the robot's width (three rays, 0.15 m
        apart), or None with none within reach (unknown is not a wall)."""
        g = self.grid
        if g is None:
            return None
        w, h, res = g.info.width, g.info.height, g.info.resolution
        ox, oy = g.info.origin.position.x, g.info.origin.position.y
        c, s = math.cos(p[2]), math.sin(p[2])
        nearest = None
        for side in (-0.15, 0.0, 0.15):
            x0, y0 = p[0] - s * side, p[1] + c * side
            d = 0.0
            while d < reach:
                d += res / 2
                i, j = int((x0 + d * c - ox) / res), int((y0 + d * s - oy) / res)
                if 0 <= i < w and 0 <= j < h and g.data[j * w + i] >= 65:
                    nearest = d if nearest is None else min(nearest, d)
                    break
        return nearest

    def _heading_arrow(self, x, y, yaw):
        """Where go_to_place stops and the way it faces there, as an arrow in look's last photo: the floor from
        (x, y) to 1.5 m along yaw, projected, cut where it leaves the view (thousandths); None when under 2 points
        are in it. The open way comes from the map, so the photo showed nothing of it (2026-11-04)."""
        s = self.seen
        if s is None:
            return None
        t = np.linspace(0.0, 1.5, 31)
        pts = np.stack([x + t * math.cos(yaw), y + t * math.sin(yaw), np.full_like(t, self.floor_z)], axis=1)
        rot, tr = s["to_cam"]
        uv = project(s["info"], pts @ rot.T + tr)
        inside = ~np.isnan(uv[:, 0])
        if np.count_nonzero(inside) < 2:
            return None
        uv = uv[inside]
        scale = np.array([1000.0 / s["info"].width, 1000.0 / s["info"].height])
        return [tuple(uv[0] * scale), tuple(uv[-1] * scale)]

    def _note(self, msg, image=None):
        """A notification to the client before the tool's result, when it gets an event stream; whether it went."""
        send = getattr(NOTES, "send", None)
        if send is None:
            return False
        try:
            send({"text": msg, **({"image": image} if image else {})})
            return True
        except OSError:
            return False

    def _point(self, image, what, context=""):
        """(the vision model's point in thousandths for `what` in the photo, a box's centre for a box, or None when it
        gives neither; what it said)."""
        # Lower case, with an article: from the lab door, the robot's 2B said "There are none." to "corridor" and to
        # "Corridor", and pointed into the doorway for "the corridor" (2026-11-04).
        name = what[:1].lower() + what[1:]
        if not name.lower().startswith(DETERMINERS):
            name = "the " + name
        none = " If it is not in the image, answer only: none." if self.cfg.get("vlm_check", True) else ""
        said = self._vision(image, f"{context}Point to {name} in this image.{none} Output its point_2d in JSON format.")
        found = POINT.search(said) or BOX.search(said)
        if found is None:
            return None, " ".join(said.split())[:150]
        v = [float(g) for g in found.groups()]
        return (v if len(v) == 2 else [(v[0] + v[2]) / 2, (v[1] + v[3]) / 2]), said

    def _confirm(self, image, box, what):
        """(whether the vision model, shown only the box (thousandths) cut from the photo, says it is `what`; what it
        said). Asked for a box, Qwen-VL boxes something else when the thing is not in view."""
        img = cv2.imdecode(np.frombuffer(base64.b64decode(image), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        x1, y1, x2, y2 = (v * s / 1000.0 for v, s in zip(box, (w, h, w, h)))
        mx, my = 0.15 * abs(x2 - x1) + 8, 0.15 * abs(y2 - y1) + 8
        crop = img[max(0, int(min(y1, y2) - my)):min(h, int(max(y1, y2) + my)),
                   max(0, int(min(x1, x2) - mx)):min(w, int(max(x1, x2) + mx))]
        if crop.size == 0:
            return False, "an empty box"
        if min(crop.shape[:2]) < 64:
            f = 64.0 / min(crop.shape[:2])
            crop = cv2.resize(crop, (round(crop.shape[1] * f), round(crop.shape[0] * f)), interpolation=cv2.INTER_CUBIC)
        _, buf = cv2.imencode(".jpg", crop)
        said = self._vision(base64.b64encode(buf.tobytes()).decode(),
                            f'Does this image show "{what}"? Answer only yes or no.')
        return re.match(r"\W*yes\b", said, re.I) is not None, " ".join(said.split())[:80]

    def _seen_point(self, point, p):
        """(map point dict as locate's, metres to stop before it) for a point in look's last photo: locate's (lidar:
        a thing or wall, stop approach m before it; floor: on it). With neither (above the floor, where the L1 sees
        little: a whiteboard, the end of a corridor), along its direction on /map to the first wall (stop approach m
        before it) or to the end of the mapped floor; with no map, max_move_m that way. RuntimeError without a map
        pose."""
        res = self.locate(x=point[0], y=point[1], thousandths=True)
        approach = float(self.cfg.get("approach", 0.6))
        if not res["isError"]:
            at = json.loads(res["content"][0]["text"])
            return at, approach if at["from"].startswith("lidar") else 0.0
        if p is None or p[3] != "map":
            raise RuntimeError(f"robot position on the map unknown ({self.map_error}): is navigation running?")
        info = self.seen["info"]
        ray = self.seen["cam_rot"] @ pixel_ray(info, point[0] * info.width / 1000, point[1] * info.height / 1000)
        yaw = math.atan2(ray[1], ray[0])
        # From the camera where the photo was taken, as the ray's direction is: from the robot now, the walk watcher's
        # line started some metres further on (it checks a frame while the robot walks), passed beside the 2780
        # pillar about 4 m away and found a wall at 8.1 m (new_qwen3-8-27b-think_20).
        cx, cy = float(self.seen["origin"][0]), float(self.seen["origin"][1])
        hit = self._map_ray(cx, cy, yaw)
        stop = 0.0
        if hit is None:
            # Before 2026-11-04 refused ("above the floor where the lidar sees nothing"): "the end of the corridor".
            step = float(self.cfg.get("max_move_m", 2.0))
            x, y = cx + step * math.cos(yaw), cy + step * math.sin(yaw)
            source = f"too far for the lidar and no map that way: {step:.1f} m toward it; call again to go on"
        else:
            x, y, wall = hit
            if wall:
                stop, source = approach, "no lidar there: the first wall that way on the map"
            else:
                source = "no lidar there: as far as the map goes that way; call again to go on"
        at = {"x": round(x, 2), "y": round(y, 2), "from": source}
        return dict(at, **self._toward(x, y)), stop

    def _open_heading(self, x, y, yaw0):
        """The heading at (x, y) toward the most open space on /map within 90 deg of yaw0, or None with no map. Each
        ray scores its length to the first wall (at most open_ray_m), its unknown cells at half: probably open (a
        corridor not mapped yet), not a wall. Scores are summed over +-15 deg, so a gap narrower than the robot does
        not win; yaw0 itself unless another way scores 15% more."""
        g = self.grid
        if g is None:
            return None
        w, h, res = g.info.width, g.info.height, g.info.resolution
        ox, oy = g.info.origin.position.x, g.info.origin.position.y
        reach = float(self.cfg.get("open_ray_m", 5.0))
        angles = range(-105, 106, 5)  # past 90: the sum at 90 needs its window too
        scores = []
        for a in angles:
            c, s = math.cos(yaw0 + math.radians(a)), math.sin(yaw0 + math.radians(a))
            score, d = 0.0, 0.0
            while d < reach:
                d += res
                i, j = int((x + d * c - ox) / res), int((y + d * s - oy) / res)
                v = g.data[j * w + i] if 0 <= i < w and 0 <= j < h else -1
                if v >= 65:
                    break
                score += res if v >= 0 else res / 2
            scores.append(score)
        window = {angles[k]: sum(scores[max(0, k - 3):k + 4]) for k in range(len(angles)) if abs(angles[k]) <= 90}
        best = max(window, key=lambda a: window[a] - 0.002 * abs(a))
        # Ahead, unless another way is clearly more open: of nearly equal ways, a turn is a guess.
        if window[best] < 1.15 * window[0]:
            best = 0
        return yaw0 + math.radians(best)

    def _map_ray(self, x, y, yaw):
        """(x, y, wall) where the line from (x, y) along yaw on /map meets the first wall (wall True), or leaves the
        mapped floor or map_ray_m (False); None with no /map, or when that is under 1 m away (nothing to go by)."""
        g = self.grid
        if g is None:
            return None
        w, h, res = g.info.width, g.info.height, g.info.resolution
        ox, oy = g.info.origin.position.x, g.info.origin.position.y
        c, s = math.cos(yaw), math.sin(yaw)
        last, d = (x, y), 0.0
        while d < float(self.cfg.get("map_ray_m", 15.0)):
            d += res / 2
            px, py = x + d * c, y + d * s
            i, j = int((px - ox) / res), int((py - oy) / res)
            v = g.data[j * w + i] if 0 <= i < w and 0 <= j < h else -1
            if v >= 65:
                return px, py, True
            if v < 0:
                break
            last = (px, py)
        return (*last, False) if math.hypot(last[0] - x, last[1] - y) >= 1.0 else None

    def _vision(self, image, prompt, schema=None, until_go_on=False):
        """The vision model's answer about the photo alone (its own call: in the agent's context its boxes and
        points miss), held to a JSON schema when given (Ollama's structured output); until_go_on: streamed, and cut
        at '"stop": false' (watch_stream). RuntimeError when Ollama does not answer."""
        # think false: a thinking model (qwen3.8:27b) otherwise thinks first, inside num_predict: 18 s, and the
        # point cut off at '{"point_2d": [540,' (go_to_place failed, trial new_qwen3-8-27b_14); without, 1.8 s and the
        # point. A model that cannot think takes it too (qwen3-vl:2b-instruct, Ollama 0.40.16).
        body = {"model": self.cfg.get("vlm_model", "qwen3vl-2b-gpu"), "stream": False, "think": False,
                "options": {"num_ctx": int(self.cfg.get("vlm_ctx", 8192)), "temperature": 0, "num_predict": 200},
                "messages": [{"role": "user", "images": [image], "content": prompt}]}
        if schema is not None:
            body["format"] = schema
        url = self.cfg.get("ollama", "http://localhost:11434").rstrip("/") + "/api/chat"
        if until_go_on:
            return watch_stream(url, body)
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["message"]["content"]
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            raise RuntimeError(f"the vision model at {url} did not answer ({e}): is Ollama running?")

    def locate(self, box=None, x=None, y=None, thousandths=False):
        s = self.seen
        if s is None:
            return text("nothing to locate in: call look first (its text says why locate cannot use a photo)", True)
        info = s["info"]
        w, h = (1000.0, 1000.0) if thousandths else s["sent"]
        fx, fy = info.width / w, info.height / h
        if box is not None:
            if len(box) != 4:
                return text("box is [x1, y1, x2, y2]", True)
            x1, y1, x2, y2 = (float(v) for v in box)
        elif x is not None and y is not None:
            x1, x2, y1, y2 = float(x) - 0.02 * w, float(x) + 0.02 * w, float(y) - 0.02 * h, float(y) + 0.02 * h
        else:
            return text("give box [x1, y1, x2, y2], or x and y", True)
        x1, x2 = sorted((max(0.0, x1 * fx), min(info.width, x2 * fx)))
        y1, y2 = sorted((max(0.0, y1 * fy), min(info.height, y2 * fy)))
        rot, t = s["to_cam"]
        cam = s["pts"] @ rot.T + t
        uv = project(info, cam) if len(cam) else np.zeros((0, 2))  # NaN outside the view: never inside
        inside = (uv[:, 0] >= x1) & (uv[:, 0] < x2) & (uv[:, 1] >= y1) & (uv[:, 1] < y2)
        if box is not None:
            # The middle of the box first: at its edge, a nearer thing in the same line of sight (the lidar is lower
            # and more forward than the camera) won the nearest cluster. The 2780 sign's box touched the corner of
            # the corridor in front of it: 5.5 m, while the sign was at ~8.5 m, where go_to_place's point at the
            # box's middle put it (new_qwen3-8-27b_27, 2026-11-19).
            mx, my = (x2 - x1) / 4, (y2 - y1) * 0.15
            middle = (inside & (uv[:, 0] >= x1 + mx) & (uv[:, 0] < x2 - mx)
                      & (uv[:, 1] >= y1 + my) & (uv[:, 1] < y2 - my))
            if np.count_nonzero(middle) >= 3:
                inside = middle
        origin, cam_rot = s["origin"], s["cam_rot"]
        if np.count_nonzero(inside) >= 3:
            # The nearest cluster in the box, so the wall behind the object does not count (as object_mapper).
            near = np.linalg.norm(cam[inside], axis=1)
            hits = s["pts"][inside][near <= np.percentile(near, 20) + CLUSTER_M]
            p = np.median(hits, axis=0)
            if box is not None:  # the lidar sees the object's front: its centre is half its width further
                p = self._behind(p, origin, np.ptp(np.percentile(hits[:, :2] @ self._across(p, origin), [5, 95])) / 2)
            source = f"lidar, {len(hits)} points"
        else:
            # No lidar there (the L1 sees little above the camera): where the box's bottom meets the floor.
            u, v = (x1 + x2) / 2, (y2 if box is not None else (y1 + y2) / 2)
            ray = cam_rot @ pixel_ray(info, u, v)
            if ray[2] > -1e-3:
                return text("no lidar points in the box, and its bottom is not on the floor: give a box that reaches "
                            "the object's foot, or move closer and look again", True)
            p = origin + (self.floor_z - origin[2]) / ray[2] * ray
            if box is not None:
                p = self._behind(p, origin, (x2 - x1) / info.k[0] * np.linalg.norm(p - origin) / 2)
            source = "floor under the box (no lidar points in it)"
        out = {"x": round(float(p[0]), 2), "y": round(float(p[1]), 2), "from": source,
               "photo_age_s": round(time.monotonic() - s["time"], 1)}
        return text(json.dumps(dict(out, **self._toward(p[0], p[1]))))

    def _toward(self, x, y):
        """distance_m and bearing_deg from the robot to map point (x, y); {} without a map pose."""
        r = self.pose()
        if r is None or r[3] != "map":
            return {}
        b = math.atan2(y - r[1], x - r[0]) - r[2]
        return {"distance_m": round(math.hypot(x - r[0], y - r[1]), 2),
                "bearing_deg": round(math.degrees(math.atan2(math.sin(b), math.cos(b))))}

    # --- helpers ---

    def _transform(self, target, source, stamp):
        """(R, t) from source to target at stamp, or at the latest transform; None, with map_error set."""
        for when in (stamp, Time()):
            try:
                tf = self.tf_buffer.lookup_transform(target, source, when, timeout=Duration(seconds=0.3)).transform
            except TransformException as e:
                self.map_error = str(e).splitlines()[0][:200]
                continue
            return rotation(tf.rotation), np.array([tf.translation.x, tf.translation.y, tf.translation.z])
        return None

    def _keep_for_locate(self, image, info, clouds, sent):
        """Stores what locate needs from this look, in the map frame (so the robot may move after); '' or why not."""
        self.seen = None
        if info is None or not any(info.k):
            return "no camera_info (is the camera calibrated?)"
        if not clouds:
            return f"no lidar on {self.cloud_topic}"
        frame, stamp = image.header.frame_id, Time.from_msg(image.header.stamp)
        to_cam, to_map = self._transform(frame, "map", stamp), self._transform("map", frame, stamp)
        if to_cam is None or to_map is None:
            return f"no map -> {frame} transform ({self.map_error})"
        pts = []
        for c in clouds:
            tf = self._transform("map", c.header.frame_id, Time.from_msg(c.header.stamp))
            if tf is not None:
                pts.append(xyz(c) @ tf[0].T + tf[1])
        if not pts:
            return f"no transform for the lidar ({self.map_error})"
        pts = np.vstack(pts)
        self.seen = {"info": info, "sent": sent or (info.width, info.height), "to_cam": to_cam,
                     "cam_rot": to_map[0], "origin": to_map[1], "time": time.monotonic(),
                     "pts": pts[pts[:, 2] > self.floor_z + self.floor_margin]}  # not the floor in front of it
        return ""

    def _across(self, p, origin):
        d = (p[:2] - origin[:2]) / max(float(np.linalg.norm(p[:2] - origin[:2])), 1e-6)
        return np.array([-d[1], d[0]])

    def _behind(self, p, origin, shift):
        """p pushed away from the camera along the floor by shift, at most max_depth_shift."""
        d = (p[:2] - origin[:2]) / max(float(np.linalg.norm(p[:2] - origin[:2])), 1e-6)
        out = np.array(p, float)
        out[:2] += d * min(float(shift), self.max_shift)
        return out

    def _walk(self, task, what, fn, *args):
        """(_motion's result, what _watch saw or None): with the agent's task, a watcher (the vision model, no
        thinking) checks the camera while Nav2 walks, and stops the walk when what it sees matters for the task. The
        agent thinks between walks; looking only after each, the 27B passed the OM2780 sign it was sent to find
        (new_qwen3-8-27b_36)."""
        task = str(task or "").strip()
        if not task:
            return self._motion(what, fn, *args), None
        done, box = threading.Event(), {}
        # Each answer as a note, kind watcher, with the frame it checked: the host logs them (log.md, map_video's
        # watcher cell), not the app. NOTES is this HTTP thread's.
        send = getattr(NOTES, "send", None)

        def said(msg, frame_b64=None):
            if send is not None:
                note = {"text": msg, "kind": "watcher"}
                if frame_b64:
                    note["image"] = {"data": frame_b64, "mimeType": "image/jpeg"}
                with contextlib.suppress(OSError):
                    send(note)
        box["say"] = said
        t = threading.Thread(target=self._watch, args=(task, done, box), daemon=True)
        t.start()
        try:
            moved = self._motion(what, fn, *args)
        finally:
            done.set()
            t.join(10.0)
        if "seen" not in box and "frames" in box:
            moved = text(moved["content"][0]["text"] + f"; the watcher saw nothing to stop for ({box['frames']} camera "
                         "frames checked)" + (f"; {box['error']}" if "error" in box else ""), moved["isError"])
        return moved, box.get("seen")

    def _watch(self, what, done, box):
        """While done is not set and a Nav2 goal runs: the newest frame, small, to the vision model with the agent's
        task (`what`): should the robot stop for what it shows (the task done, what it looks for, going wrong)? A
        stop is asked again on the full frame (a door sign's digits are a few pixels in the small one); then its
        point goes on the map (as go_to_place's) and the goal is canceled. Into box: frames, and seen (why, the point
        or None, its map place, the frame) or error."""
        cam = self.cfg.get("camera") or "front"
        width = int(self.cfg.get("watch_width", 384))
        got, infos, clouds = deque(maxlen=1), deque(maxlen=1), deque(maxlen=3)
        g = self.look_group
        box["frames"], subs = 0, []
        try:
            # Lambdas, not deque.append: Jazzy's rclpy reads the callback's signature, a deque method has none, and
            # the watcher died here on every walk of new_qwen3-8-27b-think_3 (its traceback only in the terminal).
            subs = [self.create_subscription(CompressedImage, f"/camera/{cam}/image_raw/compressed",
                                             lambda m: got.append(m), qos_profile_sensor_data, callback_group=g),
                    self.create_subscription(CameraInfo, f"/camera/{cam}/camera_info", lambda m: infos.append(m), 2,
                                             callback_group=g),
                    self.create_subscription(PointCloud2, self.cloud_topic, lambda m: clouds.append(m),
                                             qos_profile_sensor_data, callback_group=g)]
            while not done.is_set():
                if self.goal is None or not got:
                    time.sleep(0.05)
                    continue
                image = got.pop()
                info, near = (infos[-1] if infos else None), list(clouds)
                img = cv2.imdecode(np.frombuffer(bytes(image.data), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                small = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])),
                                   interpolation=cv2.INTER_AREA) if img.shape[1] > width else img
                small_b64 = base64.b64encode(cv2.imencode(".jpg", small)[1].tobytes()).decode()
                try:
                    said = self._vision(small_b64, WATCH_ASK.format(task=what), WATCH_SCHEMA, until_go_on=True)
                    box["frames"] += 1
                    box["say"](f"frame {box['frames']}: " + " ".join(said.split())[:100], small_b64)
                    stop, why, point, kind = watch_answer(said)
                    if not stop or done.is_set():
                        continue
                    # The claim checked, not the question asked again: the 9B without thinking answered the same
                    # question on the 640 px frame like a coin, and let the OM2780 pillar it saw go by
                    # (new_qwen3-5-9b_4). With a point: is what it said there, on the camera's full frame cut around
                    # it (_confirm; a sign's digits are a few pixels in the small frame). Without one ("the middle point
                    # reached"): the same yes/no about the frame at look's width.
                    claim = " ".join(why.split())[:150] or "what the task looks for"
                    if point:
                        full_b64 = base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()
                        near_box = [max(0.0, point[0] - 150), max(0.0, point[1] - 150),
                                    min(1000.0, point[0] + 150), min(1000.0, point[1] + 150)]
                        ok, again = self._confirm(full_b64, near_box, claim)
                    else:
                        full = int(self.cfg.get("image_width", 640))
                        big = cv2.resize(img, (full, round(img.shape[0] * full / img.shape[1])),
                                         interpolation=cv2.INTER_AREA) if img.shape[1] > full else img
                        again = self._vision(base64.b64encode(cv2.imencode(".jpg", big)[1].tobytes()).decode(),
                                             f'Does this photo show this: "{claim}"? Answer only yes or no.')
                        ok = re.match(r"\W*yes\b", again, re.I) is not None
                    box["say"](f"frame {box['frames']} checked, \"{claim[:60]}\": " + " ".join(again.split())[:40])
                except RuntimeError as e:
                    box["error"] = str(e)
                    return
                if not ok or done.is_set():
                    continue
                p = self.pose()
                data, mime, sent = self._shrink(bytes(image.data), image.format)
                at = None
                if point and not self._keep_for_locate(image, info, near, sent):
                    try:
                        at, _ = self._seen_point(point, p)
                    except RuntimeError:
                        at = None
                box["seen"] = {"what": what, "said": " ".join(why.split())[:150], "kind": kind, "point": point,
                               "at": at, "frames": box["frames"],
                               "image": base64.b64encode(data).decode()}
                self.stopping.set()
                goal = self.goal
                if goal is not None:
                    self.wait(goal.cancel_goal_async(), 2.0)
                return
        except Exception as e:  # said in the result: a watcher that died in silence looks like one that saw nothing
            box["error"] = f"the watcher failed: {type(e).__name__}: {e}"
            self.get_logger().error(f"walk watcher: {traceback.format_exc()}")
        finally:
            for sub in subs:
                self.destroy_subscription(sub)

    def _spotted(self, at_text, s):
        """The result of a walk the watcher stopped: why, where what it pointed at is from here, and the frame that
        stopped it (its point drawn). For the task done or its target, placed on the map: first walked up to it,
        approach m in front, facing it. Stopped 5 m from the OM2780 sign it saw, the agent took "found" for done and
        never went to the room (new_qwen3-8-27b-think_14)."""
        what, at = s["what"], s["at"]
        marked = pointed(s["image"], [(s["point"], s["said"][:40])] if s["point"] else [])  # for the person
        shown = self._note(f"the watcher stopped the walk: {s['said']}", marked)
        msg = f"{at_text}; stopped by the watcher: {s['said'].rstrip('.') or 'no reason given'}"
        p = self.pose()
        stop = float(self.cfg.get("approach", 0.6))
        # "task done" too: on the OM2780 frame of _14 the 27B gave that kind, 5 m from the sign (Thor, 2026-11-20).
        if s.get("kind") in ("task done", "target in view") and at is not None and p is not None \
                and math.hypot(at["x"] - p[0], at["y"] - p[1]) > stop + 0.3:
            g = self.grid
            spot = stand_near(g, p[:2], (at["x"], at["y"]), stop, float(self.cfg.get("stand_room_m", 0.3))) \
                if g is not None else None
            if spot is None:
                msg += "; not walked up to it: no free floor with room for the robot near it on the map"
            else:
                sx, sy, left = spot
                moved = self._motion("go to what the watcher saw", self._go_to, sx, sy,
                                     math.degrees(math.atan2(at["y"] - sy, at["x"] - sx)))
                if moved["isError"]:
                    msg += "; walking up to it failed: " + moved["content"][0]["text"]
                elif left > stop + 0.5:
                    msg += (f"; walked toward it as far as the mapped floor goes, {left:.1f} m from it, facing it: "
                            "look again there")
                else:
                    msg += f"; walked up to it, {left:.1f} m in front, facing it"
            p = self.pose()
        if at is not None and p is not None:
            d = math.hypot(at["x"] - p[0], at["y"] - p[1])
            b = math.degrees(math.atan2(at["y"] - p[1], at["x"] - p[0]) - p[2])
            b = (b + 180.0) % 360.0 - 180.0
            msg += f", {direction(b)} {d:.1f} m from here (x={at['x']:.2f} y={at['y']:.2f}; {at.get('from', '')})"
        if p is not None:
            msg += f"; now at x={p[0]:.2f} y={p[1]:.2f}"
        msg += "; the photo is the camera frame that stopped it" + self._openings()
        if "walked up to it" in msg or "walked toward it" in msg:
            msg = msg.replace("the photo is the camera frame that stopped it",
                              "the first photo is the camera frame that stopped it, the second what it sees now")
            now = self.look()
            out = text(msg)
            out["content"] = [c for c in now["content"] if c["type"] == "image"] + out["content"]
        else:
            out = text(msg)
        out["content"].insert(0, {"type": "image", "data": s["image"], "mimeType": "image/jpeg"})
        if not shown:
            out["content"].append(marked)
        return out

    def _motion(self, what, fn, *args):
        if not self.motion.acquire(blocking=False):
            return text("busy with another motion; wait or call stop", True)
        self.stopping.clear()
        try:
            return fn(*args)
        except Exception as e:
            return text(f"{what} failed: {e}", True)
        finally:
            self.motion.release()

    def _ready(self):
        s = self.fresh()
        if s is None:
            return "no /robot_state: is the driver running?"
        if s["estop"]:
            return "e-stop is latched"
        if s["mode"] != "policy":
            return "not walking; call skill('walk') first"
        return None

    def _go_to(self, x, y, yaw_deg, obj=None):
        why = self._ready()
        if why:
            return text(why, True)
        if self.nav is None:
            return text("nav2_msgs is not installed here", True)
        if not self.nav.wait_for_server(timeout_sec=2.0):
            return text("Nav2 is not running (launcher [N])", True)
        p = self.pose()
        moved_note = ""
        if p is not None and p[3] == "map" and self.grid is not None:
            edge = inside_map(self.grid, p[:2], (x, y))
            if edge is not None and math.hypot(edge[0] - x, edge[1] - y) > 0.05:
                moved_note = (f" ({x:.2f}, {y:.2f}) was past the edge of the map: went to ({edge[0]:.2f}, "
                              f"{edge[1]:.2f}), as far as the map goes that way;")
                x, y = edge
            reach = reachable_goal(self.grid, p[:2], (x, y), float(self.cfg.get("goal_clearance", 0.15)))
            if reach is None:
                return text(f"({x:.2f}, {y:.2f}) is in a wall, and so is the way there from the robot", True)
            if math.hypot(reach[0] - x, reach[1] - y) > float(self.cfg.get("goal_snap_m", 1.0)):
                return text(f"({x:.2f}, {y:.2f}) is in a wall: the first point in front of it, toward the robot, is "
                            f"{math.hypot(reach[0] - x, reach[1] - y):.1f} m back; go to a place you can see", True)
            if math.hypot(reach[0] - x, reach[1] - y) > 0.05:
                moved_note += (f" ({x:.2f}, {y:.2f}) was in a wall: went to ({reach[0]:.2f}, {reach[1]:.2f}) in "
                               "front of it;")
                x, y = reach
        if yaw_deg is None:
            yaw = math.atan2(y - p[1], x - p[0]) if p else 0.0
        else:
            yaw = math.radians(float(yaw_deg))
        goal = self.NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        # Nav2's default tree without Spin, Wait and BackUp (config/nav_to_pose_agent.xml says why); Jazzy's
        # BT.CPP 4 only, so on Humble the default tree.
        tree = self.cfg.get("nav_tree", "nav_to_pose_agent.xml")
        if tree and os.environ.get("ROS_DISTRO", "humble") != "humble":
            goal.behavior_tree = config_path(tree)
        sent = self.nav.send_goal_async(goal)
        if not self.wait(sent, 5.0) or not sent.result().accepted:
            return text("Nav2 refused the goal", True)
        self.goal = sent.result()
        try:
            result = self.goal.get_result_async()
            timeout = float(self.cfg.get("goal_timeout", 120.0))
            if not self.wait(result, timeout):
                self.wait(self.goal.cancel_goal_async(), 2.0)
                return text(f"not there after {timeout:.0f} s; canceled", True)
            status = result.result().status
        finally:
            self.goal = None
        p = self.pose()
        where = f" now at x={p[0]:.2f} y={p[1]:.2f}" if p else ""
        target = f"{obj['label']} {obj['id']}" if obj else f"({x:.2f}, {y:.2f})"
        if status == 4:
            # The planner's tolerance ends the path at the nearest free cell when the goal is in an obstacle, and Nav2
            # succeeds there: say so, or the LLM believes it arrived and keeps walking into the obstacle.
            short = math.hypot(x - p[0], y - p[1]) if p and obj is None else 0.0
            if short > float(self.cfg.get("arrive_tolerance", 0.3)):
                return text(f"stopped {short:.2f} m short of {target}: it is in or against an obstacle, the nearest "
                            "free spot is as far as Nav2 goes, and a new goal there stops here again;"
                            f"{moved_note}{where}")
            return text(f"arrived at {target};{moved_note}{where}")
        return text(f"{target}: {NAV_STATUS.get(status, f'status {status}')};{moved_note}{where}", True)

    def _visit(self, o, trick):
        p = self.pose()
        if p is None or p[3] != "map":
            return text(f"robot position on the map unknown ({self.map_error}): is navigation running?", True)
        dx, dy = p[0] - o["x"], p[1] - o["y"]
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d
        side = SIDE.get(trick, 0.0)
        yaw = math.atan2(-uy, -ux) - side * math.pi / 2
        back = float(self.cfg.get("pee_back", 0.15)) if side else 0.0

        def spot(gap):
            return (o["x"] + ux * gap + math.cos(yaw) * back, o["y"] + uy * gap + math.sin(yaw) * back)

        gap = float(self.cfg.get("pee_distance", 0.4) if side else self.cfg.get("sniff_distance", 0.5))
        if trick == "wiggle":
            gap = float(self.cfg.get("approach", 0.6))
        nav_gap = max(gap, float(self.cfg.get("nav_standoff", 0.8)))
        nx, ny = spot(nav_gap)
        obj = o if "id" in o else None
        res = self._go_to(nx, ny, math.degrees(yaw), obj)
        if res["isError"] or self.stopping.is_set():
            return res
        if gap < nav_gap and self.cfg.get("final_step", True):
            why = self._final_step(*spot(gap), yaw, nav_gap - gap)
            if why:
                return text(f"{why}; no {trick}", True)
        return self._skill(trick, 0.0, obj)

    def _final_step(self, x, y, yaw, planned):
        p = self.pose()
        if p is None:
            return "lost the robot's position"
        # Nav2 succeeds up to its xy_goal_tolerance (0.25 m) from the standoff spot, so the slack must be more.
        limit = planned + float(self.cfg.get("final_step_slack", 0.35))
        if math.hypot(x - p[0], y - p[1]) > limit:
            return f"Nav2 stopped {math.hypot(x - p[0], y - p[1]):.2f} m from the trick's spot, too far for the last step"
        vmax = float(self.cfg.get("final_step_speed", 0.15))
        end = time.monotonic() + float(self.cfg.get("final_step_s", 6.0))
        cmd = Twist()
        try:
            while time.monotonic() < end and not self.stopping.is_set():
                p = self.pose()
                if p is None:
                    return "lost the robot's position"
                ex, ey = x - p[0], y - p[1]
                eyaw = math.atan2(math.sin(yaw - p[2]), math.cos(yaw - p[2]))
                if math.hypot(ex, ey) < 0.04 and abs(eyaw) < 0.08:
                    break
                fx = math.cos(p[2]) * ex + math.sin(p[2]) * ey
                fy = -math.sin(p[2]) * ex + math.cos(p[2]) * ey
                k = min(1.5, vmax / max(1e-6, math.hypot(fx, fy)))
                cmd.linear.x, cmd.linear.y = k * fx, k * fy
                cmd.angular.z = max(-0.5, min(0.5, 1.5 * eyaw))
                self.cmd_pub.publish(cmd)
                time.sleep(0.05)
        finally:
            for _ in range(5):
                self.cmd_pub.publish(Twist())
                time.sleep(0.05)
        return "stopped" if self.stopping.is_set() else None

    def _skill(self, name, seconds, obj=None):
        if not self.skill_client.wait_for_service(timeout_sec=2.0):
            return text("skill_server is not running", True)
        future = self.skill_client.call_async(Skill.Request(name=name, duration=seconds))
        if not self.wait(future, 120.0):
            return text(f"{name}: no answer in 120 s", True)
        res = future.result()
        if res.success and name in VISIT_SKILLS:
            near = obj or self._nearest(float(self.cfg.get("visit_radius", 1.0)))
            if near is not None:
                self.visits.setdefault(near["id"], []).append(name)
                return text(f"{res.message} (at {near['label']} {near['id']})")
        return text(res.message, not res.success)

    def _nearest(self, radius):
        p = self.pose()
        if p is None:
            return None
        best = min(self.objects, key=lambda o: math.hypot(o["x"] - p[0], o["y"] - p[1]), default=None)
        if best is None or math.hypot(best["x"] - p[0], best["y"] - p[1]) > radius:
            return None
        return best

    def _move(self, forward, left, turn_deg):
        if forward == 0.0 and left == 0.0 and turn_deg == 0.0:
            return text("nothing to do: give forward, sideways, turn_left or turn_right", True)
        p = self.pose()
        if p is None or p[3] != "map":
            return text(f"robot position on the map unknown ({self.map_error}): is navigation running?", True)
        reach = float(self.cfg.get("max_move_m", 2.0))
        d = math.hypot(forward, left)
        if d > reach:
            forward, left = forward * reach / d, left * reach / d
        c, s = math.cos(p[2]), math.sin(p[2])
        x, y = p[0] + c * forward - s * left, p[1] + s * forward + c * left
        return self._go_to(x, y, math.degrees(p[2]) + turn_deg)

    def _shrink(self, data, fmt):
        """(data, mime, (width, height) of what is sent, or None when it could not be decoded)."""
        mime = "image/png" if "png" in fmt else "image/jpeg"
        width = int(self.cfg.get("image_width", 640))
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            return data, mime, None
        if img.shape[1] <= width:
            return data, mime, (img.shape[1], img.shape[0])
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png" if mime == "image/png" else ".jpg", img)
        if not ok:
            return data, mime, None
        return buf.tobytes(), mime, (img.shape[1], img.shape[0])


def schema(props=None, required=()):
    return {"type": "object", "properties": props or {}, "required": list(required)}


TASK = {"type": "string", "description": "what you are doing now and why, in a sentence (what you look for, where "
        "you turn). A watcher checks the camera while it walks, and stops the walk when the task is done, when what "
        "you look for is in view, or when it is going wrong; you then get that photo and why"}
def watch_stream(url, body):
    """The watcher's answer, streamed from Ollama's /api/chat, cut once it starts '"stop": false': the schema puts
    stop first, and the rest of a go-on answer (a why of ~35 tokens) took 1.4 of its 2.4 s on the Thor (27B,
    2026-11-20). Closing the request stops Ollama's generation. A stop answer is read to its end (why, point_2d).
    RuntimeError when Ollama does not answer."""
    body = dict(body, stream=True)
    said = ""
    try:
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            for line in r:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                said += (chunk.get("message") or {}).get("content", "")
                if re.search(r'"stop"\s*:\s*false', said):
                    return '{"stop": false, "why": ""}'
                if chunk.get("done"):
                    break
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise RuntimeError(f"the vision model at {url} did not answer ({e}): is Ollama running?")
    return said


def watch_answer(said):
    """The watcher's answer as (stop, why, point_2d or None, kind: one of WATCH_KINDS or ""). Only a JSON object
    with "stop": true stops: in free text the 27B also answered {"label": "stop, ..."}, {"stop": "task is done"} and
    {"stop": "no", "go on": "yes"} (new_qwen3-8-27b-think_6 and _7); WATCH_SCHEMA holds Ollama to the form."""
    try:
        d = json.loads(said)
    except ValueError:
        found = re.search(r"\{.*\}", said, re.S)
        try:
            d = json.loads(found.group(0)) if found else {}
        except ValueError:
            d = {}
    if not isinstance(d, dict):
        return False, "", None, ""
    p = d.get("point_2d")
    point = [float(v) for v in p] if isinstance(p, list) and len(p) == 2 \
        and all(isinstance(v, (int, float)) for v in p) else None
    kind = d.get("kind") if d.get("kind") in WATCH_KINDS else ""
    return d.get("stop") is True, str(d.get("why") or ""), point, kind


# The watcher's question for each camera frame during a walk (_watch), with the agent's task. Not "stop if what it
# looks for is in view" alone: the 27B stopped for "door in view" on the way out of the lab, whose door it was to go
# through (new_qwen3-8-27b-think_7).
WATCH_ASK = ("The robot is walking. Its task now: {task}\nLook at this camera photo. Should the robot stop now? Stop "
             "only when: the task is done here, the place or thing the task looks for is clearly in view (its sign "
             "or number readable, the right one), or the robot is going wrong (a dead end, the wrong way). Do not "
             "stop for what it passes through or walks along on the way (a door it goes through, the corridor it "
             "follows, other rooms). Answer: stop (true or false), kind (which of the three), why in a few words, "
             "and the point_2d of what made it stop.")
# "task done" and "target in view": _spotted walks up to it. stop first: watch_stream cuts a go-on answer there.
WATCH_KINDS = ["task done", "target in view", "going wrong"]
WATCH_SCHEMA = {"type": "object", "properties": {
    "stop": {"type": "boolean"}, "kind": {"type": "string", "enum": WATCH_KINDS}, "why": {"type": "string"},
    "point_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}},
    "required": ["stop", "kind", "why"]}

TOOLS = [
    ("get_state", "The robot's mode, posture, safety flags and position on the map.", schema()),
    ("list_objects", "Objects seen by the camera and placed on the map, nearest first: id, label, position, "
     "distance and bearing from the robot (degrees, + is left), and the skills already done at each.",
     schema({"label": {"type": "string", "description": "only labels containing this, e.g. 'cone'"}})),
    ("frontiers", "Unexplored edges of the map: places where seen free floor meets space not seen yet, nearest "
     "first, with their size. To go to one: go_to_map_place, then look to see what lies beyond. None left: the room "
     "is mapped.",
     schema()),
    # Marks with their x, y in the text: a VLM reads which mark is meant from a drawing, not coordinates.
    # Not "to plan a route: go_to a mark's x, y": with that, the 27B went from mark to mark down the corridor with
    # go_to, past the side opening at its middle (in its photo and on the map), and never used go_to_place for
    # "follow the corridor to the middle, then turn left" (trial new_qwen3-8-27b_13, 2026-11-19).
    ("see_map", "A drawing of the map around the robot (white: free floor, black: walls and obstacles, grey: not "
     "seen yet), turned so the robot is at the centre facing up, with numbered marks: where it started, the things "
     "find_something found, and the unexplored edges. The text gives each mark's x, y, distance and bearing (+ is "
     "left) and direction. It shows where the corridors and openings go, also beside and behind you where the camera "
     "does not see, and where you have been; not what things are (look for that). To go to a place on it: "
     "go_to_map_place.",
     schema()),
    # Words, not the agent's own x, y: the 27B's go_to(3, 0.3) to "step through" a door was in the corridor's far
    # wall (trial new_qwen3-8-27b_15). go_to is not listed now.
    # The whole way in one walk, unlike go_to_place's 4 m: a point on the map is where it is, a floor point near the
    # camera's horizon is not (go_to_place's "middle of the corridor" was 9.6 m off, new_qwen3-8-27b_20).
    ("go_to_map_place", "How to walk through the building: to a place on the map, a doorway, a corridor or an "
     "opening (also beside or behind you), an unexplored edge, the start, or a thing find_something found. Give "
     "its mark's number when a mark is there; words, as the place looks on see_map's drawing, only for a place "
     "with no mark. It finds it on the map and walks the whole way "
     "there with Nav2, however far. Look when there. Needs walk first.",
     # A mark's number first: the 9B saw the corridor as marks 3 and 4, then asked for it in words, and the vision
     # model put it in the lab (new_qwen3-5-9b_18).
     schema({"where": {"type": "string", "description": "a mark's number, or the place in words when no mark is "
                                                         "there"},
             "task": TASK}, ["where"])),
    ("go_to", "Walk to a point on the map with Nav2, avoiding obstacles. Blocks until there.",
     schema({"x": {"type": "number"}, "y": {"type": "number"},
             "yaw_deg": {"type": "number", "description": "heading on arrival; default: facing the way it walked"}},
            ["x", "y"])),
    ("go_to_object", "Walk up to an object from list_objects and stop facing it, a short distance away.",
     schema({"id": {"type": "integer"},
             "distance": {"type": "number", "description": "metres from the object (default 0.6)"}}, ["id"])),
    ("skill", "Run a skill and wait for it: walk (stand up and get ready to move), stand, sit, lie, wiggle, "
     "localize (find itself on a saved map). Tricks at an object go through visit.",
     schema({"name": {"type": "string", "enum": SKILLS},
             "seconds": {"type": "number", "description": "for tricks; 0 = the default length"}}, ["name"])),
    ("visit", "Walk to an object (its id from list_objects, or its x and y on the map), take the trick's pose there "
     "and do the trick: sniff (nose at it), pee_left / pee_right (it beside that hind leg), wiggle (facing it). "
     "Needs walk first.",
     schema({"trick": {"type": "string", "enum": VISIT_SKILLS}, "id": {"type": "integer"},
             "x": {"type": "number"}, "y": {"type": "number"}}, ["trick"])),
    # "Not to go somewhere": with "get out of the lab", the 2B agent called move forward again and again, with no look.
    ("move", "Turn, or take a short step, from where the robot stands, with Nav2 (it goes around obstacles or "
     "refuses): to turn and look around, or for a small correction. Not to go somewhere: use go_to_place, which "
     "takes its own photo. At most 2 m. Blocks until there.",
     schema({"forward": {"type": "number", "description": "metres, - is back"},
             # Not "left": for "follow the corridor to the left" the 2B agent stepped sideways (left: 1) twice.
             "sideways": {"type": "number", "description": "metres to step sideways, + is left; to go left, turn_left"},
             # Not one signed turn_deg: a sign is easy for a small model to get wrong.
             "turn_left": {"type": "number", "description": "degrees"},
             "turn_right": {"type": "number", "description": "degrees"}})),
    ("stop", "Cancel navigation and stop moving.", schema()),
    ("look", "A photo from the front camera.",
     schema({"boxes": {"type": "boolean", "description": "with the object detector's boxes drawn"}})),
    # No example names in find_something's text or INSTRUCTIONS: the 2B agent called find with the example ("the
    # trash can")
    # 18 times in 20, not with the thing in its task.
    ("find_something", "Find a thing in the camera's view and where it is on the map, for visit (a trick at it): "
     "takes a photo and returns x, y, the thing itself (an obstacle: to walk to it, use go_to_place). Name a thing "
     "you can see, not a purpose. A thing already on the map comes from there, "
     "also out of view. Not found: name another thing, or turn and try again.",
     schema({"what": {"type": "string", "description": "the thing's name"}}, ["what"])),
    # "Only the last steps up to a thing": the user wants the map to move the robot and the camera to find things
    # (2026-11-20); the 9B walked to "ahead 5.9 m wide opening" with it, by the photo (new_qwen3-5-9b_3).
    ("go_to_place", "The last steps up to a thing you found in a photo (a sign, a room's door, an object): takes a "
     "photo, finds what you describe in it, and walks there with Nav2 (stops in front of it; more than 4 m away: 4 m "
     "toward it, then look and call again), arriving turned toward it, or toward what you say to face. Not for "
     "walking through the building (corridors, openings, ahead): that is go_to_map_place. Needs walk first.",
     # facing not required: required, the 2B agent called go_to_place first 0 times in 10 (10 in 10 without), as it
     # had seen nothing to face yet (2026-11-04).
     schema({"where": {"type": "string", "description": "the place, in words"},
             "facing": {"type": "string", "description": "optional: a thing or place in the same view to face there"},
             "task": TASK}, ["where"])),
    ("locate", "Where something in the last look photo is on the map, for visit or go_to: give its box [x1, y1, x2, "
     "y2] (or a point x, y) in pixels of that photo, or in thousandths of its width and height with thousandths "
     "true (Qwen-VL boxes are in thousandths). Uses the lidar inside the box, or the floor under it.",
     schema({"box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                     "description": "[x1, y1, x2, y2]: left, top, right, bottom"},
             "x": {"type": "number"}, "y": {"type": "number"},
             "thousandths": {"type": "boolean", "description": "box or point in thousandths, not pixels"}})),
]
OBJECT_TOOLS = {"list_objects", "go_to_object"}
# Callable (tests, other clients), but not listed: with locate offered, the agent sent its own boxes, and inside its
# context the 2B model's boxes are wrong (find_something asks for the box alone). go_to: the agent's own x, y missed
# the same way (a door's "other side" in a wall, trial new_qwen3-8-27b_15); go_to_place and go_to_map_place take words.
UNLISTED = {"locate", "go_to"}
VISIT_AT_POINT = ("visit", "Walk to a point on the map (an object seen in a photo), take the trick's pose there and do "
                  "the trick: sniff (nose at it), pee_left / pee_right (it beside that hind leg), wiggle (facing "
                  "it). Needs walk first.",
                  schema({"trick": {"type": "string", "enum": VISIT_SKILLS},
                          "x": {"type": "number"}, "y": {"type": "number"}}, ["trick", "x", "y"]))


def tools_for(objects):
    """TOOLS, or without the object tools and look's boxes, and visit by point only, when there is no object
    detection."""
    if objects:
        return TOOLS
    return [VISIT_AT_POINT if n == "visit" else (n, d, schema() if n == "look" else s)
            for n, d, s in TOOLS if n not in OBJECT_TOOLS]


class Handler(BaseHTTPRequestHandler):
    robot = None
    token = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body=None, headers=()):
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(code)
        if body is not None:
            self.send_header("Content-Type", "application/json")
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _allowed(self):
        if self.path.split("?")[0].rstrip("/") != "/mcp":
            self._send(404)
            return False
        if self.headers.get("Origin"):
            self._send(403, {"error": "browser requests are not allowed"})
            return False
        if self.token and self.headers.get("Authorization", "") != f"Bearer {self.token}":
            self._send(401, {"error": "missing or wrong bearer token"})
            return False
        return True

    def do_GET(self):
        if self._allowed():
            self._send(405, headers=[("Allow", "POST")])

    do_DELETE = do_GET

    def do_POST(self):
        if not self._allowed():
            return
        try:
            msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            self._send(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            return
        if (isinstance(msg, dict) and msg.get("method") == "tools/call" and "id" in msg
                and "text/event-stream" in self.headers.get("Accept", "")):
            self._stream(msg)
            return
        replies = [r for r in (self._handle(m) for m in (msg if isinstance(msg, list) else [msg])) if r]
        if not replies:
            self._send(202)
        else:
            self._send(200, replies if isinstance(msg, list) else replies[0])

    def _stream(self, m):
        """The tool call's notifications (NOTES), then its result, as server-sent events; the connection closes
        after them (no length to give)."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        lock = threading.Lock()  # the walk watcher's notes come from its own thread

        def event(body):
            with lock:
                self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
                self.wfile.flush()

        NOTES.send = lambda data: event({"jsonrpc": "2.0", "method": "notifications/message",
                                         "params": {"level": "info", "logger": "go2", "data": data}})
        try:
            reply = self._handle(m)
        finally:
            NOTES.send = None
        try:
            event(reply)
        except OSError:
            pass  # the client went away; the call is done all the same

    def _handle(self, m):
        if "id" not in m:
            return None
        method, params = m.get("method"), m.get("params") or {}
        try:
            if method == "initialize":
                asked = params.get("protocolVersion")
                result = {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                          "capabilities": {"tools": {"listChanged": False}, "logging": {}},
                          "serverInfo": {"name": "go2", "version": "0.1.0"},
                          "instructions": INSTRUCTIONS,
                          # For llm_host's run log: which model find_something and go_to_place ask.
                          "_meta": {"vision_model": self.robot.cfg.get("vlm_model", "qwen3vl-2b-gpu"),
                                    "vision_ctx": int(self.robot.cfg.get("vlm_ctx", 8192))}}
            elif method in ("ping", "logging/setLevel"):  # notifications are all info, sent at any level
                result = {}
            elif method == "tools/list":
                tools = tools_for(self.robot.objects_on())
                result = {"tools": [{"name": n, "description": d, "inputSchema": s} for n, d, s in tools
                                    if n not in UNLISTED]}
            elif method == "tools/call":
                name = params.get("name")
                if name not in [t[0] for t in tools_for(self.robot.objects_on())]:
                    why = " (object detection is off)" if name in OBJECT_TOOLS else ""
                    return {"jsonrpc": "2.0", "id": m["id"],
                            "error": {"code": -32602, "message": f"unknown tool {name}{why}"}}
                args = params.get("arguments") or {}
                self.robot.get_logger().info(f"{name} {json.dumps(args)}")
                with self.robot.tf_in_use():
                    result = getattr(self.robot, name)(**args)
                self.robot.get_logger().info(f"{name} -> {result['content'][0].get('text', 'image')[:200]}")
            else:
                return {"jsonrpc": "2.0", "id": m["id"],
                        "error": {"code": -32601, "message": f"method not found: {method}"}}
        except TypeError as e:
            result = text(f"bad arguments: {e}", True)
        except Exception as e:
            result = text(f"{method} failed: {e}", True)
        return {"jsonrpc": "2.0", "id": m["id"], "result": result}


def spin(executor, node):
    """executor.spin, but a callback's exception is logged and spinning goes on. Raised out of spin, it ended the
    thread silently: the server kept answering over HTTP with no /robot_state, camera or TF behind it."""
    while rclpy.ok():
        try:
            executor.spin_once(timeout_sec=0.5)
        except ExternalShutdownException:
            return
        except Exception as e:
            # look and the TF listener's close destroy subscriptions from the HTTP and timer threads; the executor
            # thread, when it was about to read one, raises InvalidHandle. Both are in reentrant groups (see look_group), so only that
            # message is lost, with its subscription.
            if type(e).__name__ == "InvalidHandle":
                continue
            node.get_logger().error("callback failed, still spinning:\n" + traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="", help="default config.yaml mcp.host")
    ap.add_argument("--port", type=int, default=0, help="default config.yaml mcp.port")
    ap.add_argument("--token", default=os.environ.get("QUADRUPED_MCP_TOKEN", ""))
    ap.add_argument("--objects", choices=["auto", "on", "off"], default="",
                    help="object tools (list_objects, go_to_object, visit); default config.yaml mcp.objects")
    # Launcher [A] gives its agent's: find_something and go_to_place then run on the same loaded model, not a second
    # one in the same memory.
    ap.add_argument("--ollama", default="", help="Ollama for both; default config.yaml mcp.ollama")
    ap.add_argument("--vlm_model", default="", help="their vision model; default config.yaml mcp.vlm_model")
    ap.add_argument("--vlm_ctx", type=int, default=0, help="its context; default config.yaml mcp.vlm_ctx")
    args = ap.parse_args(remove_ros_args()[1:])
    cfg = load_config().get("mcp") or {}
    if args.objects:
        cfg["objects"] = {"auto": "auto", "on": True, "off": False}[args.objects]
    for key in ("ollama", "vlm_model", "vlm_ctx"):
        if getattr(args, key):
            cfg[key] = getattr(args, key)

    rclpy.init()
    robot = Robot(cfg)
    # Single thread: the callbacks only keep data, and the tools block in the HTTP threads. Do not use
    # MultiThreadedExecutor: on Jazzy (rclpy 7.1.13, rmw_fastrtps 8.4.5) it removes a busy subscription from the wait
    # set, then rmw_wait returns immediately with no entity ready, and the node uses 100% of one core (see
    # skill_server.SkillInputs).
    executor = SingleThreadedExecutor()
    executor.add_node(robot)
    threading.Thread(target=spin, args=(executor, robot), daemon=True).start()

    Handler.robot, Handler.token = robot, args.token
    host, port = args.host or cfg.get("host", "0.0.0.0"), args.port or int(cfg.get("port", 8765))
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    robot.get_logger().info(f"MCP on http://{host}:{port}/mcp" + (" (token required)" if args.token else "")
                            + f", object tools: {cfg.get('objects', 'auto')}, vision model: "
                            + f"{cfg.get('vlm_model', 'qwen3vl-2b-gpu')} ({cfg.get('vlm_ctx', 8192)} tokens)")
    try:
        server.serve_forever()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        server.server_close()
        executor.shutdown()
        robot.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
