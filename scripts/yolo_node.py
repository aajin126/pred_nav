#!/usr/bin/env python3
import rospy
import torch
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from ultralytics import YOLO

class YOLO11ROS:
    def __init__(self):
        
        self.model_path  = rospy.get_param("~model_path", "yolo11n.pt")
        self.conf_thres  = float(rospy.get_param("~conf_thres", 0.23))
        self.iou_thres   = float(rospy.get_param("~iou_thres", 0.6))
        self.imgsz       = int(rospy.get_param("~imgsz", 640))
        self.device      = rospy.get_param("~device", "cuda:0" if torch.cuda.is_available() else "cpu")
        self.use_half    = bool(rospy.get_param("~half", True)) and ("cuda" in self.device)
        self.image_topic = rospy.get_param("~image_topic", "/realsense/camera/color/image_raw")
        self.info_topic  = rospy.get_param("~camera_info_topic", "/realsense/camera/color/camera_info")
        self.class_allow = rospy.get_param("~class_allowlist", [])

        rospy.loginfo(f"[YOLO11] Loading model: {self.model_path}")
        self.model = YOLO(self.model_path)
        self.model.to(self.device)
        if self.use_half:
            try:
                self.model.model.half()
            except Exception:
                rospy.logwarn("Half precision not supported; running full precision")

        self.bridge = CvBridge()
        self.pub_vis  = rospy.Publisher("yolo11/image", Image, queue_size=1)
        self.pub_det  = rospy.Publisher("yolo11/detections", Detection2DArray, queue_size=10)
        self.sub_img  = rospy.Subscriber(self.image_topic, Image, self.cb_image, queue_size=1, buff_size=2**24)
        self.sub_info = rospy.Subscriber(self.info_topic, CameraInfo, self.cb_caminfo, queue_size=1)
        self.last_info = None

        rospy.loginfo("[YOLO11] Node started, listening to " + self.image_topic)

    def cb_caminfo(self, msg):
        self.last_info = msg

    def cb_image(self, msg):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logwarn("cv_bridge error: %s", e)
            return

        try:
            results = self.model.predict(
                source=cv_img,
                imgsz=self.imgsz,
                conf=self.conf_thres,
                iou=self.iou_thres,
                device=self.device,
                verbose=False
            )
        except Exception as e:
            rospy.logerr("YOLO inference error: %s", e)
            return

        det_array = Detection2DArray()
        det_array.header = msg.header
        vis_img = cv_img.copy()

        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue

            xyxy = r.boxes.xyxy.detach().cpu().numpy()
            conf = r.boxes.conf.detach().cpu().numpy()
            cls  = r.boxes.cls.detach().cpu().numpy().astype(int)
            names = self.model.names

            for i in range(len(cls)):
                x1, y1, x2, y2 = xyxy[i]
                score = float(conf[i])
                cls_id = int(cls[i])
                label = names.get(cls_id, str(cls_id))

                if self.class_allow and label not in self.class_allow:
                    continue

                # bbox, msg
                det = Detection2D()
                det.header = msg.header
                det.bbox.center.x = (x1 + x2) / 2.0
                det.bbox.center.y = (y1 + y2) / 2.0
                det.bbox.size_x = (x2 - x1)
                det.bbox.size_y = (y2 - y1)

                hyp = ObjectHypothesisWithPose()
                hyp.id = label
                hyp.id = int(cls_id)             
                hyp.score = float(score)
                det.results.append(hyp)


                # visualization
                cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
                cv2.putText(vis_img, f"{label} {score:.2f}",
                            (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0,255,0), 1, cv2.LINE_AA)

        self.pub_det.publish(det_array)
        img_msg = self.bridge.cv2_to_imgmsg(vis_img, encoding="bgr8")
        img_msg.header = msg.header
        self.pub_vis.publish(img_msg)


if __name__ == "__main__":
    rospy.init_node("yolo11_node")
    YOLO11ROS()
    rospy.spin()
