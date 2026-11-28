#!/usr/bin/env python3
"""RSA RoboArm 2026 — live arena tracker.

Reads a camera feed (or a video file for debugging), detects the 16 competition
blocks + 4 arena corner ArUco markers, maintains a LIFO stack memory of blocks
placed inside the 175x175 mm stacking footprint, and emits per-frame telemetry.

By default the telemetry is written to stdout as one JSON array per line, in the
competition wire format with a few extras (class, layer, zone). An optional
live dashboard window — the same composite used in the notebook — can be turned
on with the `DASHBOARD_ENABLED_BY_DEFAULT` flag below or `--dashboard=true`.

Usage:
    python arena_live.py                           # default webcam, no dashboard
    python arena_live.py --dashboard=true          # live panel window
    python arena_live.py --source 1                # a different camera index
    python arena_live.py --source arena_synthetic_1080p.mp4   # a video file
    python arena_live.py --dashboard=true --source arena_synthetic_1080p.mp4

Quit: press `q` in the dashboard window, or Ctrl+C in the terminal.

Rules source: https://docs.rsadelft.nl/roboarm/Competition/
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------- Config

# Default state of the live dashboard window. Overridden by --dashboard=... .
DASHBOARD_ENABLED_BY_DEFAULT: bool = False

# ArUco dictionary used in the competition video — confirmed from frame 0 of
# arena_synthetic_1080p.mp4: it is the smallest 4x4 dict that detects all ids.
ARUCO_DICT_ID: int = cv2.aruco.DICT_4X4_50

# The 4 arena corner markers and their physical positions in the board frame.
# Origin (0,0) is the centre of the robot's base plate per the rules.
CORNER_IDS: dict[str, int] = {'TL': 20, 'TR': 21, 'BR': 22, 'BL': 23}
CORNER_HALF_X_MM: float = 500.0
CORNER_HALF_Y_MM: float = 500.0

# Stacking footprint: 175x175 mm. Rules fix the size but not the position; this
# centre matches where blocks cluster in the synthetic video.
STACKING_CENTER_MM: tuple[float, float] = (0.0, 380.0)
STACKING_HALF_MM: float = 175.0 / 2

# Physical marker edge length — placeholder until the real spec is pinned.
MARKER_EDGE_MM: float = 25.0

# Block ids used by the catalog.
BLOCK_ID_RANGE: range = range(1, 17)

# Scoring: base points per class, and the layer multiplier.
BASE_POINTS: dict[str, int] = {
    'Light Cube':       1,
    'Heavy Cube':       3,
    'Horizontal Balk':  2,
    'Vertical Balk':    2,
}


def layer_multiplier(layer: int) -> float:
    """Height multiplier for the block's base elevation.

    Rules: layer 1 x1.0, 2 x1.5, 3 x2.0, 4 x2.5, and layer 5+ "stacks
    infinitely" — unspecified, we cap at 2.5.
    """
    return {1: 1.0, 2: 1.5, 3: 2.0, 4: 2.5}.get(layer, 2.5)


# ---------------------------------------------------------------- Catalog

@dataclass(frozen=True)
class Block:
    """Static description of one competition block, keyed by its ArUco id."""
    marker_id: int
    cls: str                                    # human-readable class name
    size_mm: tuple[float, float, float]         # (L, W, H)
    mass_g: float
    base_points: int                            # value at layer 1


def _build_catalog() -> dict[int, Block]:
    specs = [
        # (ids,           class name,         L,   W,  H,   mass, pts)
        (range(1, 5),    'Light Cube',        50,  50,  50,   30, 1),
        (range(5, 9),    'Heavy Cube',        50,  50,  50,  240, 3),
        (range(9, 13),   'Horizontal Balk',  100,  50,  50,   60, 2),
        (range(13, 17),  'Vertical Balk',     50,  50, 100,   60, 2),
    ]
    catalog: dict[int, Block] = {}
    for ids, cls, L, W, H, mass, pts in specs:
        for i in ids:
            catalog[i] = Block(i, cls, (float(L), float(W), float(H)), float(mass), pts)
    return catalog


BLOCK_CATALOG: dict[int, Block] = _build_catalog()

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    'Light Cube':       (120, 220, 120),
    'Heavy Cube':       (120, 120, 240),
    'Horizontal Balk':  (240, 200, 120),
    'Vertical Balk':    (220, 140, 220),
}


# ---------------------------------------------------------------- Detection

@dataclass(frozen=True)
class Detection:
    """One block detection in one frame, in both pixels and board mm."""
    marker_id: int
    block: Block
    image_corners: np.ndarray            # (4, 2) float32, order TL TR BR BL
    position_mm: tuple[float, float]
    yaw_deg: float                       # 0..360, 0 along board +x


class ArucoScene:
    """ArUco detection + the pixel<->mm board homography.

    The homography is built from the 4 corner markers' image centres mapped to
    their known board-frame positions. It is refreshed any frame where all 4
    corners are visible, so a slowly moving camera stays calibrated.
    """

    def __init__(self, dict_id: int = ARUCO_DICT_ID):
        self._dict = cv2.aruco.getPredefinedDictionary(dict_id)
        self._detector = cv2.aruco.ArucoDetector(self._dict, cv2.aruco.DetectorParameters())
        self._H_pix_to_mm: np.ndarray | None = None
        self._H_mm_to_pix: np.ndarray | None = None
        self._corner_mm = np.array([
            (-CORNER_HALF_X_MM, +CORNER_HALF_Y_MM),   # TL
            (+CORNER_HALF_X_MM, +CORNER_HALF_Y_MM),   # TR
            (+CORNER_HALF_X_MM, -CORNER_HALF_Y_MM),   # BR
            (-CORNER_HALF_X_MM, -CORNER_HALF_Y_MM),   # BL
        ], dtype=np.float32)

    @property
    def has_homography(self) -> bool:
        return self._H_pix_to_mm is not None

    def detect(self, frame: np.ndarray) -> dict[int, np.ndarray]:
        """Return {marker_id: (4,2) float32 image corners}."""
        corners, ids, _ = self._detector.detectMarkers(frame)
        if ids is None:
            return {}
        return {int(i): c[0].astype(np.float32) for c, i in zip(corners, ids.ravel())}

    def refresh_homography(self, markers: dict[int, np.ndarray]) -> bool:
        """Rebuild pix<->mm if all 4 corner markers are visible; return success."""
        if not all(cid in markers for cid in CORNER_IDS.values()):
            return False
        src = np.stack(
            [markers[CORNER_IDS[k]].mean(axis=0) for k in ('TL', 'TR', 'BR', 'BL')]
        ).astype(np.float32)
        H, _ = cv2.findHomography(src, self._corner_mm, method=0)
        if H is None:
            return False
        self._H_pix_to_mm = H
        self._H_mm_to_pix = np.linalg.inv(H)
        return True

    def pix_to_mm(self, pts_px: np.ndarray) -> np.ndarray:
        assert self._H_pix_to_mm is not None, 'homography not initialised'
        pts = np.asarray(pts_px, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._H_pix_to_mm).reshape(-1, 2)

    def mm_to_pix(self, pts_mm: np.ndarray) -> np.ndarray:
        assert self._H_mm_to_pix is not None, 'homography not initialised'
        pts = np.asarray(pts_mm, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._H_mm_to_pix).reshape(-1, 2)


class BoxProjector:
    """Per-marker PnP pose + cuboid corner projection.

    Treats each block marker as a planar square of known physical edge length
    and uses `cv2.solvePnP(..., SOLVEPNP_IPPE_SQUARE)` to recover its pose. The
    8 cuboid corners (top face at the marker plane z=0, bottom face at z=-H)
    are then projected into the image. Camera intrinsics are assumed; a
    calibrated matrix can be supplied via the constructor.
    """

    EDGES: tuple[tuple[int, int], ...] = (
        (0, 1), (1, 2), (2, 3), (3, 0),   # top square
        (4, 5), (5, 6), (6, 7), (7, 4),   # bottom square
        (0, 4), (1, 5), (2, 6), (3, 7),   # vertical edges
    )

    def __init__(self, image_size: tuple[int, int],
                 marker_edge_mm: float = MARKER_EDGE_MM,
                 camera_matrix: np.ndarray | None = None,
                 dist_coeffs: np.ndarray | None = None) -> None:
        width, height = image_size
        if camera_matrix is None:
            focal = float(width)   # assumes ~53-deg horizontal FOV
            camera_matrix = np.array([[focal, 0, width / 2.0],
                                      [0, focal, height / 2.0],
                                      [0, 0, 1.0]], dtype=np.float32)
        if dist_coeffs is None:
            dist_coeffs = np.zeros(5, dtype=np.float32)
        self._K = camera_matrix
        self._dist = dist_coeffs
        self._marker_edge_mm = marker_edge_mm
        self._marker_obj = self._marker_object_points(marker_edge_mm)

    @staticmethod
    def _marker_object_points(edge_mm: float) -> np.ndarray:
        s = edge_mm / 2
        return np.array([[-s, +s, 0], [+s, +s, 0], [+s, -s, 0], [-s, -s, 0]], dtype=np.float32)

    @staticmethod
    def _block_object_points(block: Block) -> np.ndarray:
        L, W, H = block.size_mm
        l, w = L / 2, W / 2
        return np.array([
            [-l, +w,  0.0], [+l, +w,  0.0], [+l, -w,  0.0], [-l, -w,  0.0],   # top
            [-l, +w, -H  ], [+l, +w, -H  ], [+l, -w, -H  ], [-l, -w, -H  ],   # bottom
        ], dtype=np.float32)

    def solve(self, marker_img_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        ok, rvec, tvec = cv2.solvePnP(self._marker_obj,
                                      marker_img_pts.astype(np.float32),
                                      self._K, self._dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        return (rvec, tvec) if ok else None

    def project_box(self, block: Block,
                    rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        pts, _ = cv2.projectPoints(self._block_object_points(block),
                                   rvec, tvec, self._K, self._dist)
        return pts.reshape(-1, 2)


def marker_yaw_deg(marker_img_pts: np.ndarray, scene: ArucoScene) -> float:
    """Yaw of the marker's +x axis in the board frame, 0..360 deg."""
    tl_mm, tr_mm = scene.pix_to_mm(marker_img_pts[0:2])
    dx, dy = tr_mm - tl_mm
    return float(np.degrees(np.arctan2(dy, dx)) % 360.0)


def extract_detections(markers: dict[int, np.ndarray],
                       scene: ArucoScene) -> list[Detection]:
    """Turn raw ArUco corner arrays into Detection objects (block markers only)."""
    out: list[Detection] = []
    if not scene.has_homography:
        return out
    for mid, pts in markers.items():
        if mid not in BLOCK_CATALOG:
            continue
        centre_mm = scene.pix_to_mm(pts.mean(axis=0, keepdims=True))[0]
        yaw = marker_yaw_deg(pts, scene)
        out.append(Detection(
            marker_id=mid,
            block=BLOCK_CATALOG[mid],
            image_corners=pts,
            position_mm=(float(centre_mm[0]), float(centre_mm[1])),
            yaw_deg=yaw,
        ))
    return out


# ---------------------------------------------------------------- Stack memory

@dataclass
class StackMemory:
    """LIFO memory of blocks placed in the stacking zone, with running score.

    A block is considered stacked while its board-frame centre is inside the
    175x175 mm footprint. Pushed in first-entry order; popped (plus anything
    above it) when re-detected outside the zone. Occlusion is expected — a
    stacked block whose marker is covered by another just isn't detected, and
    we keep its last known position.
    """
    stack: list[int] = field(default_factory=list)                  # bottom -> top
    last_mm: dict[int, tuple[float, float]] = field(default_factory=dict)
    layer: dict[int, int] = field(default_factory=dict)
    points: float = 0.0

    @staticmethod
    def _in_zone(x: float, y: float) -> bool:
        cx, cy = STACKING_CENTER_MM
        return abs(x - cx) <= STACKING_HALF_MM and abs(y - cy) <= STACKING_HALF_MM

    def update(self, detections: Iterable[Detection]) -> None:
        for d in detections:
            self.last_mm[d.marker_id] = d.position_mm
            in_zone = self._in_zone(*d.position_mm)
            on_stack = d.marker_id in self.stack

            if in_zone and not on_stack:
                self.stack.append(d.marker_id)
                lay = len(self.stack)
                self.layer[d.marker_id] = lay
                self.points += BASE_POINTS[d.block.cls] * layer_multiplier(lay)
            elif not in_zone and on_stack:
                idx = self.stack.index(d.marker_id)
                for popped in self.stack[idx:]:
                    lay = self.layer.pop(popped)
                    self.points -= BASE_POINTS[BLOCK_CATALOG[popped].cls] * layer_multiplier(lay)
                del self.stack[idx:]


# ---------------------------------------------------------------- Output

class LocationPrinter:
    """Writes per-frame block telemetry to a stream as one JSON array per line.

    Payload for each detected block:
        {"id": int, "cls": str, "x": mm, "y": mm, "theta": deg,
         "layer": int, "zone": "stacking" | "field"}

    A trailing meta object with `points` / `stack` is appended so downstream
    consumers (e.g. the robot planner) get the full picture in one line.
    """

    def __init__(self, stream=sys.stdout) -> None:
        self._stream = stream

    def emit(self, frame_idx: int, detections: list[Detection], mem: StackMemory) -> None:
        blocks_payload = [
            {
                'id':    d.marker_id,
                'cls':   d.block.cls,
                'x':     round(d.position_mm[0], 1),
                'y':     round(d.position_mm[1], 1),
                'theta': round(d.yaw_deg, 1),
                'layer': mem.layer.get(d.marker_id, 0),
                'zone':  'stacking' if d.marker_id in mem.stack else 'field',
            }
            for d in detections
        ]
        meta = {'frame': frame_idx, 'points': round(mem.points, 1), 'stack': list(mem.stack)}
        self._stream.write(json.dumps({'blocks': blocks_payload, 'meta': meta}) + '\n')
        self._stream.flush()


class Dashboard:
    """Renders the live composite: frame overlay on the left + telemetry panel on the right."""

    PANEL_W: int = 480
    WINDOW_NAME: str = 'arena telemetry'

    def __init__(self, image_size: tuple[int, int],
                 projector: BoxProjector) -> None:
        self._W, self._H = image_size
        self._projector = projector
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME,
                         min(1600, self._W + self.PANEL_W),
                         min(900, self._H))

    def show(self, frame: np.ndarray,
             markers: dict[int, np.ndarray],
             scene: ArucoScene,
             mem: StackMemory,
             frame_idx: int) -> int:
        """Render the composite and process window events. Returns the pressed key (or -1)."""
        overlay = self._render_overlay(frame, markers, scene, frame_idx)
        panel = self._render_panel(mem, frame_idx)
        composite = np.hstack([overlay, panel])
        cv2.imshow(self.WINDOW_NAME, composite)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.WINDOW_NAME)
        except cv2.error:
            pass

    # ---------- internals

    def _render_overlay(self, frame: np.ndarray,
                        markers: dict[int, np.ndarray],
                        scene: ArucoScene,
                        frame_idx: int) -> np.ndarray:
        vis = frame.copy()

        if scene.has_homography:
            outline_mm = np.array([[-500, +500], [+500, +500],
                                   [+500, -500], [-500, -500]], np.float32)
            outline_px = scene.mm_to_pix(outline_mm).astype(int)
            cv2.polylines(vis, [outline_px.reshape(-1, 1, 2)], True,
                          (255, 255, 255), 2)

            cx, cy = STACKING_CENTER_MM
            s = STACKING_HALF_MM
            stack_mm = np.array([[cx - s, cy + s], [cx + s, cy + s],
                                 [cx + s, cy - s], [cx - s, cy - s]], np.float32)
            stack_px = scene.mm_to_pix(stack_mm).astype(int)
            cv2.polylines(vis, [stack_px.reshape(-1, 1, 2)], True,
                          (255, 180, 70), 3)

            origin = scene.mm_to_pix(np.array([[0, 0]])).astype(int)[0]
            xtip   = scene.mm_to_pix(np.array([[200, 0]])).astype(int)[0]
            ytip   = scene.mm_to_pix(np.array([[0, 200]])).astype(int)[0]
            cv2.arrowedLine(vis, tuple(origin), tuple(xtip), (0, 0, 255), 2, tipLength=0.15)
            cv2.arrowedLine(vis, tuple(origin), tuple(ytip), (0, 255, 0), 2, tipLength=0.15)

        for mid, pts in markers.items():
            if mid not in BLOCK_CATALOG:
                continue
            block = BLOCK_CATALOG[mid]
            pose = self._projector.solve(pts)
            if pose is None:
                continue
            rvec, tvec = pose
            corners = self._projector.project_box(block, rvec, tvec).astype(int)
            colour = CLASS_COLORS_BGR[block.cls]
            for i, (a, b) in enumerate(BoxProjector.EDGES):
                thickness = 2 if i < 4 or i >= 8 else 1
                cv2.line(vis, tuple(corners[a]), tuple(corners[b]),
                         colour, thickness, cv2.LINE_AA)
            cv2.putText(vis, f'{mid}',
                        (int(corners[0, 0]) + 4, int(corners[0, 1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA)

        for k, cid in CORNER_IDS.items():
            if cid not in markers:
                continue
            cx_px, cy_px = markers[cid].mean(axis=0)
            cv2.putText(vis, k, (int(cx_px) + 8, int(cy_px) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(vis, f'frame {frame_idx}', (14, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return vis

    def _render_panel(self, mem: StackMemory, frame_idx: int) -> np.ndarray:
        w, h = self.PANEL_W, self._H
        panel = np.full((h, w, 3), 22, dtype=np.uint8)

        cv2.putText(panel, 'STACKER TELEMETRY', (14, 28),
                    cv2.FONT_HERSHEY_DUPLEX, 0.62, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(panel, f'frame {frame_idx}', (w - 130, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
        cv2.line(panel, (14, 40), (w - 14, 40), (80, 80, 80), 1)

        cv2.putText(panel, f'POINTS: {mem.points:>6.1f}', (14, 90),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, (80, 230, 80), 2, cv2.LINE_AA)

        cv2.putText(panel, 'Stack (bottom -> top):', (14, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        if mem.stack:
            for row_idx, start in enumerate(range(0, len(mem.stack), 8)):
                chunk = mem.stack[start:start + 8]
                line = '  '.join(f'{i:>2}' for i in chunk)
                cv2.putText(panel, line, (14, 143 + row_idx * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 220, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(panel, '(empty)', (14, 143),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 220, 255), 1, cv2.LINE_AA)
        cv2.line(panel, (14, 192), (w - 14, 192), (60, 60, 60), 1)

        y0 = 218
        for text, x in (('ID', 14), ('CLASS', 54), ('x mm', 250), ('y mm', 322), ('L', 400)):
            cv2.putText(panel, text, (x, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.line(panel, (14, y0 + 6), (w - 14, y0 + 6), (80, 80, 80), 1)

        row_h = 30
        for i, mid in enumerate(BLOCK_ID_RANGE):
            y = y0 + 30 + i * row_h
            stacked = mid in mem.stack
            if stacked:
                cv2.rectangle(panel, (10, y - 20), (w - 10, y + 8), (30, 110, 30), -1)
            blk = BLOCK_CATALOG[mid]
            colour = (255, 255, 255) if stacked else CLASS_COLORS_BGR[blk.cls]
            cv2.putText(panel, f'{mid:2d}', (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, colour, 1, cv2.LINE_AA)
            cv2.putText(panel, blk.cls, (54, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1, cv2.LINE_AA)
            if mid in mem.last_mm:
                x_mm, y_mm = mem.last_mm[mid]
                cv2.putText(panel, f'{x_mm:+6.0f}', (240, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, colour, 1, cv2.LINE_AA)
                cv2.putText(panel, f'{y_mm:+6.0f}', (312, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, colour, 1, cv2.LINE_AA)
            else:
                cv2.putText(panel, '   -  ', (240, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 110, 110), 1, cv2.LINE_AA)
                cv2.putText(panel, '   -  ', (312, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 110, 110), 1, cv2.LINE_AA)
            cv2.putText(panel, str(mem.layer.get(mid, '-')), (402, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)

        return panel


# ---------------------------------------------------------------- CLI

def _str_to_bool(s: str) -> bool:
    lowered = s.strip().lower()
    if lowered in ('true', 't', '1', 'yes', 'y', 'on'):
        return True
    if lowered in ('false', 'f', '0', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError(f'expected a boolean, got {s!r}')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Live ArUco stacker telemetry for the RSA RoboArm arena.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--dashboard', type=_str_to_bool, default=None, metavar='BOOL',
        help=('show the live telemetry dashboard window (true/false). '
              f'Default follows DASHBOARD_ENABLED_BY_DEFAULT ({DASHBOARD_ENABLED_BY_DEFAULT}).'),
    )
    parser.add_argument(
        '--source', default='0', metavar='CAM_OR_PATH',
        help='camera index (e.g. 0, 1) or path to a video file.',
    )
    parser.add_argument(
        '--marker-edge-mm', type=float, default=MARKER_EDGE_MM,
        help='physical edge length of a block marker in mm.',
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='suppress stdout telemetry (the dashboard still works if enabled).',
    )
    return parser.parse_args(argv)


def open_source(source: str) -> cv2.VideoCapture:
    """Open a `cv2.VideoCapture` from an integer camera index or a file path."""
    try:
        index = int(source)
        cap = cv2.VideoCapture(index)
    except ValueError:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f'cannot open video source: {source!r}')
    return cap


# ---------------------------------------------------------------- Main

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dashboard_enabled = (DASHBOARD_ENABLED_BY_DEFAULT
                         if args.dashboard is None else args.dashboard)

    cap = open_source(args.source)
    ok, first_frame = cap.read()
    if not ok:
        cap.release()
        raise SystemExit(f'no frames available from source: {args.source!r}')
    height, width = first_frame.shape[:2]

    scene = ArucoScene()
    projector = BoxProjector((width, height), marker_edge_mm=args.marker_edge_mm)
    memory = StackMemory()
    printer = None if args.quiet else LocationPrinter()
    dashboard = Dashboard((width, height), projector) if dashboard_enabled else None

    frame = first_frame
    frame_idx = 0
    try:
        while True:
            markers = scene.detect(frame)
            scene.refresh_homography(markers)
            detections = extract_detections(markers, scene)
            memory.update(detections)

            if printer is not None:
                printer.emit(frame_idx, detections, memory)

            if dashboard is not None:
                key = dashboard.show(frame, markers, scene, memory, frame_idx)
                if key == ord('q'):
                    break

            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if dashboard is not None:
            dashboard.close()

    sys.stderr.write(
        f'[summary] frames={frame_idx + 1}  points={memory.points:.1f}  '
        f'stack={memory.stack}\n'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
