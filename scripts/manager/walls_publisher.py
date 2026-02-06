#!/usr/bin/env python3
import os
import yaml
import rospy
import numpy as np
from PIL import Image
from geometry_msgs.msg import Point
from pedsim_msgs.msg import LineObstacles, LineObstacle
import xml.etree.ElementTree as ET
from xml.dom import minidom

def load_map_image_and_meta(pgm_path: str, yaml_path: str):
    """PGM 이미지와 yaml 메타데이터 로드."""
    with open(yaml_path, "r") as f:
        meta = yaml.safe_load(f)
    img = Image.open(pgm_path).convert("L")
    arr = np.asarray(img)  # shape (H, W), dtype uint8
    return arr, meta


def pixel_to_occupied(arr: np.ndarray, meta: dict) -> np.ndarray:
    """
    PGM 픽셀을 map_server와 동일한 방식으로 occupancy(bool)로 변환.
    """
    negate = int(meta.get("negate", 0))
    occ_thresh = float(meta.get("occupied_thresh", 0.65))

    if negate:
        p = arr.astype(np.float32) / 255.0
    else:
        p = (255.0 - arr.astype(np.float32)) / 255.0

    occ = p >= occ_thresh
    return occ  # shape (H, W), True = occupied


def make_line_obstacles(occ: np.ndarray, meta: dict) -> LineObstacles:
    """
    occupancy grid에서 연속된 셀들을 선분(LineObstacle)으로 변환.
    셀 중심을 지나가도록 만들어서 map과 최대한 정확히 겹치게 함.
    """
    res = float(meta["resolution"])
    origin = meta.get("origin", [0.0, 0.0, 0.0])
    ox, oy = float(origin[0]), float(origin[1])

    h, w = occ.shape
    out = LineObstacles()
    out.header.frame_id = meta.get("frame", meta.get("frame_id", "odom"))

    # 연속된 True run 찾는 helper
    def runs(line):
        start = None
        for i, val in enumerate(line):
            if val and start is None:
                start = i
            elif (not val) and start is not None:
                yield (start, i - 1)
                start = None
        if start is not None:
            yield (start, len(line) - 1)

    # 가로 방향 선분 (행 기준)
    for row in range(h):
        for c0, c1 in runs(occ[row, :]):
            x0 = ox + (c0 + 0.5) * res
            x1 = ox + (c1 + 0.5) * res
            y  = oy + (h - row - 0.5) * res
            lo = LineObstacle()
            lo.start = Point(x=x0, y=y, z=0.0)
            lo.end = Point(x=x1, y=y, z=0.0)
            out.obstacles.append(lo)

    # 세로 방향 선분 (열 기준)
    for col in range(w):
        for r0, r1 in runs(occ[:, col]):
            y0 = oy + (h - r0 - 0.5) * res
            y1 = oy + (h - r1 - 0.5) * res
            x = ox + (col + 0.5) * res
            lo = LineObstacle()
            lo.start = Point(x=x, y=y0, z=0.0)
            lo.end = Point(x=x, y=y1, z=0.0)
            out.obstacles.append(lo)

    return out


# ---------- XML 저장/로드 ----------

def save_obstacles_xml(path: str, msg: LineObstacles):
    """
    LineObstacles를 XML 파일로 예쁘게 저장.
    <obstacles frame_id="odom">
      <obstacle x1="..." y1="..." x2="..." y2="..." />
      ...
    </obstacles>
    """
    if not path:
        raise ValueError("obstacles_file path is empty")

    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    def fmt(v, ndigits=3):
        s = f"{v:.{ndigits}f}"
        s = s.rstrip("0").rstrip(".")
        return s

    root = ET.Element("obstacles")
    root.set("frame_id", msg.header.frame_id)

    for o in msg.obstacles:
        elem = ET.SubElement(root, "obstacle")
        elem.set("x1", fmt(o.start.x))
        elem.set("y1", fmt(o.start.y))
        elem.set("x2", fmt(o.end.x))
        elem.set("y2", fmt(o.end.y))

    # ElementTree → 문자열
    rough = ET.tostring(root, encoding="utf-8")
    # minidom으로 예쁘게 포맷
    reparsed = minidom.parseString(rough)
    pretty_xml = reparsed.toprettyxml(indent="  ", encoding="utf-8")

    with open(path, "wb") as f:
        f.write(pretty_xml)


def load_obstacles_xml(path: str) -> LineObstacles:
    """
    XML 파일에서 LineObstacles 로드.
    """
    tree = ET.parse(path)
    root = tree.getroot()

    out = LineObstacles()
    out.header.frame_id = root.get("frame_id", "odom")

    for elem in root.findall("obstacle"):
        x1 = float(elem.get("x1", "0.0"))
        y1 = float(elem.get("y1", "0.0"))
        x2 = float(elem.get("x2", "0.0"))
        y2 = float(elem.get("y2", "0.0"))

        lo = LineObstacle()
        lo.start = Point(x=x1, y=y1, z=0.0)
        lo.end = Point(x=x2, y=y2, z=0.0)
        out.obstacles.append(lo)

    return out


# ---------- 메인 노드 ----------

if __name__ == "__main__":
    rospy.init_node("walls_publisher", anonymous=False)

    pgm = rospy.get_param("~map_pgm", "")
    yaml_p = rospy.get_param("~map_yaml", "")
    obstacles_file = rospy.get_param("~obstacles_file", "")
    pub_topic = rospy.get_param("~publish_topic", "/pedsim_simulator/simulated_walls")

    obstacles_file = os.path.expanduser(obstacles_file)

    pub = rospy.Publisher(pub_topic, LineObstacles, queue_size=1, latch=False)

    msg = None

    # 1) XML 캐시가 있으면 로드
    if os.path.isfile(obstacles_file):
        try:
            msg = load_obstacles_xml(obstacles_file)
            rospy.loginfo(
                "Loaded cached obstacles (XML): %s (count=%d)",
                obstacles_file,
                len(msg.obstacles),
            )
        except Exception as e:
            rospy.logwarn(
                "Failed to load XML cache: %s, will recompute (%s)",
                obstacles_file,
                str(e),
            )

    # 2) 캐시가 없거나 실패하면 새로 계산
    if msg is None:
        if not pgm or not yaml_p:
            rospy.logerr("Provide ~map_pgm and ~map_yaml params (paths).")
            raise SystemExit(1)

        rospy.loginfo("Loading map image %s and meta %s", pgm, yaml_p)
        arr, meta = load_map_image_and_meta(pgm, yaml_p)
        occ = pixel_to_occupied(arr, meta)
        msg = make_line_obstacles(occ, meta)

        try:
            save_obstacles_xml(obstacles_file, msg)
            rospy.loginfo("Saved obstacles (XML) to %s", obstacles_file)
        except Exception as e:
            rospy.logwarn("Saving obstacles XML failed: %s", str(e))

    rospy.sleep(0.2)
    rospy.signal_shutdown("done")
