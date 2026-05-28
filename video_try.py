from ultralytics import YOLO
import cv2
import time

# 加载训练好的模型
model = YOLO('runs/detect/train11/weights/best.pt')  # 替换为你的模型路径

# 打开视频文件
video_path = 'videos/rubbish_o.avi'  # 替换为你的视频路径
objs=[
    "person",      #0
    "car",         #1
    "rubbish",     #2
    "light",       #3
    "bike",        #4
    "fire",        #5
    "obj",
]
obj = objs[2]
cap = cv2.VideoCapture(video_path)

# 帧率计算
prev_time = time.time()

while True:
    ret, frame = cap.read()
    frame = cv2.resize(frame, (640, 480))  # 调整图像大小
    if not ret:
        break

    # 使用模型进行预测
    results = model(frame, verbose=False, conf=0.75, iou=0.2)

    # 在图像上绘制结果
    for r in results:
        print(f"在 {r.path} 中检测到 {len(r.boxes)} 个目标。")
        for box in r.boxes:
            # 边界框坐标 (xmin, ymin, xmax, ymax)
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            # 置信度
            confidence = box.conf[0].cpu().numpy()
            # 类别ID
            class_id = int(box.cls[0].cpu().numpy())
            if class_id <= 3:
                color = (0, 255, 0)
            elif class_id > 3:
                color = (255, 0, 0)
            # 类别名称
            class_name = model.names[class_id]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color,1)


    # 计算并显示FPS
    curr_time = time.time()
    fps = int(1 / (curr_time - prev_time))
    prev_time = curr_time
    cv2.putText(frame, f'FPS: {fps}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)

    # 显示结果
    cv2.imshow('YOLO Object Detection', frame)
    time.sleep(0.01) #
    # 按'q'退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()