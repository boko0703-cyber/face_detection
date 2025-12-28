import cv2
import numpy as np
import os

def detect_lip_pixels(image):
    # 色彩空間轉成 RGB 並過濾嘴唇
    # 以簡單方法（紅色區域）做篩選
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    # 嘴唇在 Cr 分量通常很高，且在 Cb 分量較低
    # 這裡使用更嚴格的閾值（可根據截圖中的光線微調）
    lip_mask = cv2.inRange(ycrcb, (0, 150, 80), (255, 255, 120))

    # 形態學運算：先侵蝕再膨脹，去除背景小雜點
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    lip_mask = cv2.morphologyEx(lip_mask, cv2.MORPH_OPEN, kernel)
    return lip_mask


def find_lip_center(lip_mask):
    # 找出最大連通區域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(lip_mask)
    max_area = 0
    lip_center = None

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        aspect_ratio = float(w) / h
        # 嘴唇通常是長條形（寬度 > 高度），且位置應該在影像上半部（如果是人像照）
        if area > 100 and aspect_ratio > 1.5:
            # lip 中心點座標 (x, y)
            lip_center = centroids[i]
    return lip_center


def locate_mouth_corners(image, lip_center, angle):
    # 旋轉圖像與嘴角定位（此處為示意邏輯）
    # 在實際應用中，需根據中心點向左右掃描邊界
    cx, cy = int(lip_center[0]), int(lip_center[1])
    x_left, y_left = cx - 20, cy  # 範例座標
    x_right, y_right = cx + 20, cy  # 範例座標
    return (x_left, y_left), (x_right, y_right)


def detect_eyes(image, mouth_side_points):
    # 在嘴角上方範圍找眼睛，搜尋暗色像素
    left_corner, right_corner = mouth_side_points
    eye_left = (left_corner[0], left_corner[1] - 50)  # 示意位置
    eye_right = (right_corner[0], right_corner[1] - 50)  # 示意位置
    return eye_left, eye_right

def gray_world_correction(img):
    # 將圖片轉為浮點數運算
    img_float = img.astype(np.float32)

    # 計算各通道的平均值
    avg_b = np.mean(img_float[:, :, 0])
    avg_g = np.mean(img_float[:, :, 1])
    avg_r = np.mean(img_float[:, :, 2])

    # 計算總平均 (目標灰色)
    avg_gray = (avg_b + avg_g + avg_r) / 3

    # 計算增益係數
    # 偏黃的照片通常 R, G 較高，B 較低，這裡會調高 B，調低 R
    img_float[:, :, 0] *= (avg_gray / avg_b)  # 藍色通道
    img_float[:, :, 1] *= (avg_gray / avg_g)  # 綠色通道
    img_float[:, :, 2] *= (avg_gray / avg_r)  # 紅色通道

    # 確保數值在 0-255 之間
    img_corrected = np.clip(img_float, 0, 255).astype(np.uint8)
    return img_corrected


# --- 主流程 ---
folder_path = './'
image_files = sorted([f for f in os.listdir(folder_path) if f.startswith('test_i') and f.endswith('.jpg')])

print(f"找到 {len(image_files)} 張影像，準備開始逐步觀察...")

for filename in image_files:
    img_path = os.path.join(folder_path, filename)

    # 執行並獲取各步驟結果
    img=cv2.imread(img_path)

    if img is None:
        print("無法讀取圖片，請檢查路徑")
    else:
        lip_mask = detect_lip_pixels(img)

        # 步驟 1：找嘴唇遮罩

        # 步驟 2：找嘴唇中心
        lip_center = find_lip_center(lip_mask)

        # 如果找到嘴唇中心，進入特徵點定位
        if lip_center is not None:
            # 步驟 3：定位嘴角位置
            left_corner, right_corner = locate_mouth_corners(img, lip_center, angle=0)

            # 步驟 4：在嘴角上方範圍找眼睛
            eye_left, eye_right = detect_eyes(img, (left_corner, right_corner))

            # 標記結果以便觀察
            cx, cy = int(lip_center[0]), int(lip_center[1])

            # 方法一：使用 OpenCV 內建標記函式 (推薦)
            # cv2.MARKER_CROSS 是正十字, cv2.MARKER_TILTED_CROSS 是 X 字型
            cv2.drawMarker(img, (cx, cy), (0, 255, 255), markerType=cv2.MARKER_CROSS,
                           markerSize=20, thickness=2)

            # 標記左右嘴角 (維持圓點或同步修改)
            cv2.circle(img, left_corner, 5, (255, 0, 0), -1)
            cv2.circle(img, right_corner, 5, (255, 0, 0), -1)

            print(f"嘴唇中心點: {lip_center}")
            cv2.imshow('1.Lip and Feature Detection', img)
            cv2.imshow('2.Lip and Feature Detection', lip_mask)
            # cv2.imshow('3.Lip and Feature Detection', lip_center)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

            img = gray_world_correction(img)
            lip_mask = detect_lip_pixels(img)

            # 步驟 1：找嘴唇遮罩

            # 步驟 2：找嘴唇中心
            lip_center = find_lip_center(lip_mask)

            # 如果找到嘴唇中心，進入特徵點定位
            if lip_center is not None:
                # 步驟 3：定位嘴角位置
                left_corner, right_corner = locate_mouth_corners(img, lip_center, angle=0)

                # 步驟 4：在嘴角上方範圍找眼睛
                eye_left, eye_right = detect_eyes(img, (left_corner, right_corner))

                # 標記結果以便觀察
                cx, cy = int(lip_center[0]), int(lip_center[1])

                # 方法一：使用 OpenCV 內建標記函式 (推薦)
                # cv2.MARKER_CROSS 是正十字, cv2.MARKER_TILTED_CROSS 是 X 字型
                cv2.drawMarker(img, (cx, cy), (0, 255, 255), markerType=cv2.MARKER_CROSS,
                               markerSize=20, thickness=2)

                # 標記左右嘴角 (維持圓點或同步修改)
                cv2.circle(img, left_corner, 5, (255, 0, 0), -1)
                cv2.circle(img, right_corner, 5, (255, 0, 0), -1)

                print(f"嘴唇中心點: {lip_center}")
                cv2.imshow('1.Lip and Feature Detection', img)
                cv2.imshow('2.Lip and Feature Detection', lip_mask)
                # cv2.imshow('3.Lip and Feature Detection', lip_center)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        else:
            print("未找到嘴唇區域")