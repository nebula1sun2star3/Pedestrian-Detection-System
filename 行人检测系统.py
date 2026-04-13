import cv2
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import os
import time


def load_yolo_model():
    net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
    return net, output_layers


def detect_people(frame, net, output_layers):
    height, width, _ = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if class_id == 0 and confidence > 0.5:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    detected_boxes = []
    detected_confidences = []

    if len(indices) > 0:
        for i in indices.flatten():
            detected_boxes.append(boxes[i])
            detected_confidences.append(confidences[i])

    return detected_boxes, detected_confidences


class VideoEnhancer:
    """视频增强处理器"""

    def __init__(self):
        self.methods = {
            'equalize': self._equalize_histogram,
            'denoise': self._denoise_frame,
            'sharpen': self._sharpen_frame
        }

    def _equalize_histogram(self, frame):
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        return frame

    def _denoise_frame(self, frame):
        return cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)

    def _sharpen_frame(self, frame):
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        return cv2.filter2D(frame, -1, kernel)

    def enhance(self, frame):
        if frame is not None and frame.size > 0:
            frame = self._equalize_histogram(frame)
            frame = self._denoise_frame(frame)
        return frame


class TrafficAnalytics:
    """交通流量分析系统"""

    def __init__(self):
        self.frame_data = defaultdict(list)
        self.track_stats = defaultdict(int)
        self.frame_count = 0
        self.start_time = time.time()

    def record_frame(self, tracks):
        self.frame_count += 1
        active_ids = set()

        for track in tracks:
            if track.is_confirmed():
                track_id = track.track_id
                active_ids.add(track_id)
                self.track_stats[track_id] += 1

        self.frame_data['frame_num'].append(self.frame_count)
        self.frame_data['people_count'].append(len(active_ids))

    def generate_analytics(self, output_dir="traffic_analytics"):
        os.makedirs(output_dir, exist_ok=True)

        # 生成人数变化图
        plt.figure(figsize=(12, 6))
        plt.plot(self.frame_data['frame_num'], self.frame_data['people_count'], 'b-', linewidth=1.5)
        plt.title("People Count Over Time", fontsize=14)
        plt.xlabel("Frame Number", fontsize=12)
        plt.ylabel("Number of People", fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.savefig(f"{output_dir}/people_count.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 生成行人出现频率图
        if self.track_stats:
            plt.figure(figsize=(12, 6))
            track_ids, counts = zip(*sorted(self.track_stats.items()))
            plt.bar(range(len(track_ids)), counts, color='skyblue', tick_label=track_ids)
            plt.title("Person Appearance Frequency", fontsize=14)
            plt.xlabel("Track ID", fontsize=12)
            plt.ylabel("Frame Count", fontsize=12)
            plt.xticks(rotation=45)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.savefig(f"{output_dir}/track_frequency.png", dpi=300, bbox_inches='tight')
            plt.close()

        # 保存统计数据
        duration = time.time() - self.start_time
        fps = self.frame_count / duration if duration > 0 else 0

        stats = {
            "total_frames": self.frame_count,
            "processing_time": f"{duration:.2f} seconds",
            "average_fps": f"{fps:.2f}",
            "max_people": max(self.frame_data['people_count']) if self.frame_data['people_count'] else 0,
            "avg_people": sum(self.frame_data['people_count']) / self.frame_count if self.frame_count > 0 else 0,
            "unique_people": len(self.track_stats)
        }

        with open(f"{output_dir}/stats.txt", "w") as f:
            f.write("Traffic Analysis Report\n")
            f.write("=======================\n\n")
            for k, v in stats.items():
                f.write(f"{k.replace('_', ' ').title()}: {v}\n")

            f.write("\nTrack ID Statistics:\n")
            for tid, count in sorted(self.track_stats.items()):
                f.write(f"Track {tid}: {count} frames\n")


def main():
    # 初始化原有组件
    net, output_layers = load_yolo_model()
    tracker = DeepSort()
    people_count = {}

    # 初始化扩展组件
    enhancer = VideoEnhancer()
    analytics = TrafficAnalytics()

    cap = cv2.VideoCapture('D:\\video.mp4')
    #cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Unable to open video.")
        return

    # 获取原始视频分辨率
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Original video resolution: {orig_width}x{orig_height}")

    # 设置显示尺寸（可调整）
    display_width = 1280  # 可调整为1920或更高
    display_height = 720  # 可调整为1080或更高

    # 计算缩放比例（保持宽高比）
    scale_factor = min(display_width / orig_width, display_height / orig_height)
    proc_width = int(orig_width * scale_factor)
    proc_height = int(orig_height * scale_factor)

    print(f"Processing resolution: {proc_width}x{proc_height}")

    # 创建窗口并设置全屏模式
    cv2.namedWindow("Traffic Monitor", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Traffic Monitor", proc_width, proc_height)

    # 帧计数器
    frame_count = 0
    last_fps_update = time.time()
    fps = 0
    fullscreen = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        frame_time = time.time()

        # 调整帧大小（保持宽高比）
        resized_frame = cv2.resize(frame, (proc_width, proc_height))

        # 应用视频增强
        enhanced_frame = enhancer.enhance(resized_frame)

        # 行人检测
        boxes, confidences = detect_people(enhanced_frame, net, output_layers)

        # 准备DeepSORT检测数据
        detections = []
        for i, (box, conf) in enumerate(zip(boxes, confidences)):
            x, y, w, h = box
            bbox = (x, y, w, h)
            detections.append((bbox, conf, "person"))

        # 更新跟踪器
        tracks = tracker.update_tracks(detections, frame=enhanced_frame)

        # 记录分析数据
        analytics.record_frame(tracks)

        # 绘制跟踪结果
        current_ids = set()
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            current_ids.add(track_id)

            # 更新计数逻辑
            if track_id not in people_count:
                people_count[track_id] = {'count': 1, 'in_frame': True}
            else:
                if not people_count[track_id]['in_frame']:
                    people_count[track_id]['count'] += 1
                people_count[track_id]['in_frame'] = True

            # 获取边界框
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)

            # 确保坐标在图像范围内
            x1 = max(0, min(x1, proc_width - 1))
            y1 = max(0, min(y1, proc_height - 1))
            x2 = max(0, min(x2, proc_width - 1))
            y2 = max(0, min(y2, proc_height - 1))

            # 绘制跟踪框
            color = (0, 255, 0)  # 绿色
            cv2.rectangle(enhanced_frame, (x1, y1), (x2, y2), color, 2)

            # 绘制ID和计数
            text = f"ID:{track_id} C:{people_count[track_id]['count']}"
            cv2.putText(enhanced_frame, text,
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 绘制轨迹点
            if hasattr(track, 'trace'):
                for point in track.trace:
                    cv2.circle(enhanced_frame, (int(point[0]), int(point[1])), 3, (0, 0, 255), -1)

        # 更新离开画面的跟踪ID状态
        for tid in list(people_count.keys()):
            if tid not in current_ids:
                people_count[tid]['in_frame'] = False

        # 计算FPS
        current_time = time.time()
        if current_time - last_fps_update > 0.5:  # 每0.5秒更新一次FPS
            fps = 1 / (current_time - frame_time + 1e-5)
            last_fps_update = current_time

        # 添加状态信息
        status_bar = np.zeros((50, proc_width, 3), dtype=np.uint8)

        # 左侧信息
        fps_text = f"FPS: {fps:.1f}"
        frame_text = f"Frame: {frame_count}"
        people_text = f"People: {len(current_ids)}"

        cv2.putText(status_bar, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(status_bar, frame_text, (150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(status_bar, people_text, (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # 右侧信息
        resolution_text = f"Resolution: {proc_width}x{proc_height}"
        cv2.putText(status_bar, resolution_text, (proc_width - 300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # 合并状态条和视频帧
        display_frame = np.vstack((enhanced_frame, status_bar))

        # 11. 显示增强后的帧（带跟踪框）
        cv2.imshow("Traffic Monitor", display_frame)

        # 12. 处理键盘输入
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):  # 退出
            break
        elif key == ord('p'):  # 暂停
            cv2.waitKey(-1)
        elif key == ord('f'):  # 全屏切换
            fullscreen = not fullscreen
            if fullscreen:
                cv2.setWindowProperty("Traffic Monitor", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty("Traffic Monitor", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Traffic Monitor", proc_width, proc_height + 50)
        elif key == ord('+'):  # 增加显示尺寸
            proc_width = min(proc_width + 100, 1920)
            proc_height = min(proc_height + 60, 1080)
            print(f"New resolution: {proc_width}x{proc_height}")
        elif key == ord('-'):  # 减小显示尺寸
            proc_width = max(proc_width - 100, 640)
            proc_height = max(proc_height - 60, 480)
            print(f"New resolution: {proc_width}x{proc_height}")

    # 保存原有计数结果
    with open('D:\\people.txt', 'w') as f:
        f.write("Person Tracking Results\n")
        f.write("=======================\n\n")
        f.write(f"Total frames processed: {frame_count}\n")
        f.write(f"Average FPS: {fps:.1f}\n\n")
        f.write("Individual counts:\n")
        for pid, data in people_count.items():
            f.write(f"Person ID: {pid}, Count: {data['count']}\n")

    # 生成扩展分析报告
    analytics.generate_analytics("D:\\traffic_analytics")
    print(f"Analysis report saved to D:\\traffic_analytics")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()