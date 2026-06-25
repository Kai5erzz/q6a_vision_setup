import cv2


def draw_detection(frame, result, fps: float = 0.0):
    if result is None:
        return frame

    if result.bbox:
        x1, y1, x2, y2 = result.bbox
        color = (0, 255, 0) if result.ok else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = result.extra.get("class_name", "target")
        text = f"{label} {result.confidence:.2f}"
        cv2.putText(frame, text, (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    status = "OK" if result.ok else "LOST"
    cv2.putText(frame, f"{status} fps={fps:.1f} infer={result.infer_ms:.1f}ms",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return frame


def draw_yellow_overlay(frame, result, fps: float = 0.0):
    h, w = frame.shape[:2]
    cv2.drawMarker(frame, (w // 2, h // 2), (180, 180, 180),
                   cv2.MARKER_CROSS, 20, 1)
    if result.ok and result.bbox:
        x1, y1, x2, y2 = result.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.circle(frame, (int(result.target_x), int(result.target_y)),
                   5, (0, 255, 255), -1)
        cv2.line(frame, (w // 2, h // 2),
                 (int(result.target_x), int(result.target_y)), (0, 200, 200), 1)
    err_x = result.extra.get("err_x", 0)
    err_y = result.extra.get("err_y", 0)
    area = result.extra.get("area", 0)
    text = (f"{'OK' if result.ok else 'LOST'} fps={fps:.1f} "
            f"detect={result.infer_ms:.1f}ms err=({err_x},{err_y}) "
            f"area={area} conf={result.confidence:.2f}")
    cv2.putText(frame, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1)
    return frame


def draw_e2025_overlay(frame, result, fps: float = 0.0):
    raw = result.extra.get("raw", {})
    h, w = frame.shape[:2]
    cv2.drawMarker(frame, (w // 2, h // 2), (180, 180, 180),
                   cv2.MARKER_CROSS, 30, 1)

    black = raw.get("black_frame") or {}
    corners = black.get("corners") or []
    if len(corners) == 4:
        pts = [(int(x), int(y)) for x, y in corners]
        for i in range(4):
            cv2.line(frame, pts[i], pts[(i + 1) % 4], (0, 255, 0), 2)
    elif result.bbox:
        x1, y1, x2, y2 = result.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    rings = raw.get("red_rings") or {}
    if rings.get("found") and rings.get("center"):
        cx, cy = int(rings["center"][0]), int(rings["center"][1])
        radius = int(rings.get("outer_radius") or rings.get("radius") or 0)
        if radius > 0:
            cv2.circle(frame, (cx, cy), radius, (255, 0, 255), 2)
        cv2.drawMarker(frame, (cx, cy), (255, 0, 255), cv2.MARKER_CROSS, 20, 2)

    if result.ok:
        tx, ty = int(result.target_x), int(result.target_y)
        cv2.drawMarker(frame, (tx, ty), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)

    status = result.extra.get("status", "LOST")
    text = (f"{status} fps={fps:.1f} detect={result.infer_ms:.1f}ms "
            f"conf={result.confidence:.2f} source={result.extra.get('center_source', '')}")
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, (0, 255, 255), 2)
    return frame
