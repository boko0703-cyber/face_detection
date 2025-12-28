import cv2
import numpy as np
import os


def lighting_compensation(image_path, gamma_value=2.2):
    """
    根據流程圖 2.3 執行影像照明補償。

    參數:
        image_path (str): 輸入彩色影像的路徑。
        gamma_value (float): Gamma 校正的值，預設為 2.2。

    回傳:
        numpy.ndarray: 經過照明補償的彩色影像，如果處理失敗則回傳 None。
    """
    # 【新增檢查】檢查檔案是否存在

        # 1. 載入原始彩色影像
    source_image = cv2.imread(image_path)







    # 2. 顏色轉灰度 (Color to Gray)
    gray_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)

    # 3. 灰度影像 Gamma 校正 (Gamma Correction for gray image)
    #   - 建立一個查找表 (Look-Up Table, LUT) 來加速 Gamma 轉換
    inv_gamma = 1.0 / gamma_value
    # 0 到 255 的 i 值，套用 (i/255)^inv_gamma * 255
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(256)]).astype("uint8")

    #   - 使用查找表進行校正
    gamma_corrected_gray = cv2.LUT(gray_image, table)

    # 4. 參考白點計算與判斷 (Reference White)
    #   - 根據流程圖，需要找出灰度值在 [0, 255] 分佈中的 5% 處的「參考白點」
    #     這通常是找出最亮的 5% 像素點的平均值，或使用 Otsu's thresholding 概念。
    #     這裡我們採用一個常見的實作：計算 gamma 校正後灰度影像的直方圖。

    # 計算直方圖
    hist = cv2.calcHist([gamma_corrected_gray], [0], None, [256], [0, 256])

    # 計算總像素數
    total_pixels = gamma_corrected_gray.size

    # 尋找 Reference White 的閾值 T_w，代表最亮的 5% 像素的最低灰度值
    # 從最亮端 (255) 往回累積，直到累積像素數超過總像素的 5%
    # 流程圖中的 5% 應是指累積總像素的 5%
    target_pixel_count = total_pixels * 0.05
    current_count = 0
    reference_white_threshold = 255  # T_w

    for i in range(255, -1, -1):
        current_count += hist[i][0]
        if current_count >= target_pixel_count:
            reference_white_threshold = i
            break

    # 5. 判斷迴圈 (Break / Continue)
    #   - 流程圖判斷: <100 Break, >=100 Continue
    #     這裡的 100 應是 Reference White 的灰度值 T_w (也就是 reference_white_threshold)

    if reference_white_threshold < 100:
        # 如果最亮的 5% 像素的最低灰度值太低 (e.g., <100)，可能意味著影像非常暗，
        # 流程建議 Break，可能表示不進行補償或結束。
        # 這裡我們將其視為停止補償並直接返回原始影像。
        print(f"Reference White Threshold ({reference_white_threshold}) < 100. Skipping compensation.")
        return source_image

    # 如果 reference_white_threshold >= 100，則繼續補償 (Continue)
    print(f"Reference White Threshold: {reference_white_threshold}. Continuing compensation.")

    # 6. 計算 R/G/B 平均參考白點 (R/G/B Average Reference White)
    #   - 找出 source_image 中灰度值 >= T_w (reference_white_threshold) 的像素點
    #   - 這些點即為「Reference White」區域的像素。

    # 建立一個遮罩 (Mask): 灰度影像中灰度值 >= T_w 的位置為 True
    white_mask = gamma_corrected_gray >= reference_white_threshold

    # 分離彩色影像的 B, G, R 通道
    B, G, R = cv2.split(source_image)

    # 根據遮罩，計算 R, G, B 通道在 Reference White 區域的平均值
    # np.mean(channel[mask]) 只計算 mask 為 True 的那些值

    # 為了避免除以零，檢查是否有 Reference White 像素
    if white_mask.any():
        R_avg_ref_white = np.mean(R[white_mask])
        G_avg_ref_white = np.mean(G[white_mask])
        B_avg_ref_white = np.mean(B[white_mask])
    else:
        # 如果沒有 Reference White 像素 (不太可能，除非影像全黑)，則不進行縮放
        print("警告: 找不到 Reference White 區域的像素，跳過縮放。")
        return source_image

    # 假設我們希望將 Reference White 區域的平均亮度提升到 255（最大值）
    # 這樣做可以實現所謂的「White Balancing」和「Lighting Compensation」
    TARGET_WHITE = 255.0

    # 7. 縮放 R/G/B 分量 (Scaling R/G/B Component)
    #   - Scaling R Component by R Average Reference White:
    #     縮放係數 = TARGET_WHITE / R_avg_ref_white
    #     Scaled R = R * Scaling Factor
    R_scale = TARGET_WHITE / R_avg_ref_white
    G_scale = TARGET_WHITE / G_avg_ref_white
    B_scale = TARGET_WHITE / B_avg_ref_white

    # 將 R, G, B 通道轉換為浮點數以進行精確的縮放計算
    R_scaled = R.astype(np.float32) * R_scale
    G_scaled = G.astype(np.float32) * G_scale
    B_scaled = B.astype(np.float32) * B_scale

    # 8. 限制值在 [0, 255] 範圍內並轉換回 8 位元整數
    R_compensated = np.clip(R_scaled, 0, 255).astype(np.uint8)
    G_compensated = np.clip(G_scaled, 0, 255).astype(np.uint8)
    B_compensated = np.clip(B_scaled, 0, 255).astype(np.uint8)

    # 9. 合併通道得到補償後的彩色影像 (Compensated Color Image)
    compensated_color_image = cv2.merge([B_compensated, G_compensated, R_compensated])

    return compensated_color_image

def overlay_image_alpha(img, overlay, x, y):
    h, w = overlay.shape[:2]
    alpha = overlay[:, :, 3] / 255.0
    for c in range(3):
        img[y:y+h, x:x+w, c] = (1 - alpha) * img[y:y+h, x:x+w, c] + alpha * overlay[:, :, c]


def hsu_skin_model(image_path):
    # 1. 載入影像
    img = image_path
    if img is None:
        return None

    # 2. 轉換至 YCrCb 空間 (OpenCV 的 YCrCb 順序為 Y, Cr, Cb)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y, Cr, Cb = cv2.split(ycrcb)

    # 3. 定義模型參數 (根據 Fig. 2-7 與 Eq. 2-12 參數)
    Kl, Kh = 125, 188
    Ymin, Ymax = 16, 235
    Wcb, WLcb, WHcb = 46.97, 23, 14
    Wcr, WLcr, WHcr = 38.76, 20, 10

    # 橢圓與旋轉參數
    cx, cy = 109.38, 152.02
    theta = 2.53
    ecx, ecy = 1.06, 2.41
    a, b_axis = 25.39, 14.03

    # 4. 計算非線性變換 C'i(Y)
    def get_C_prime(Ci, Yi, Wi, WLi, WHi, Ci_bar_func):
        # 計算 Wci(Y) (Eq. 2-10)
        Wci_Y = np.zeros_like(Yi)
        mask_l = Yi < Kl
        mask_h = Yi > Kh
        mask_mid = (Yi >= Kl) & (Yi <= Kh)

        Wci_Y[mask_l] = WLi + (Yi[mask_l] - Ymin) * (Wi - WLi) / (Kl - Ymin)
        Wci_Y[mask_h] = WHi + (Ymax - Yi[mask_h]) * (Wi - WHi) / (Ymax - Kh)
        Wci_Y[mask_mid] = Wi

        # 計算 Ci_bar(Y) (Eq. 2-11, 2-12)
        Ci_bar_Y = Ci_bar_func(Yi, mask_l, mask_h, mask_mid)

        # 計算 C'i (Eq. 2-9)
        Ci_prime = np.zeros_like(Ci)
        # 非線性區間
        nonlinear_mask = mask_l | mask_h
        Ci_prime[nonlinear_mask] = (Ci[nonlinear_mask] - Ci_bar_Y[nonlinear_mask]) * (Wi / Wci_Y[nonlinear_mask]) + \
                                   Ci_bar_Y[nonlinear_mask]
        # 線性區間
        Ci_prime[mask_mid] = Ci[mask_mid]
        return Ci_prime

    # Cb_bar 函數 (Eq. 2-11)
    def cb_bar_func(Y, ml, mh, mm):
        res = np.full(Y.shape, 108.0)
        res[ml] = 108 + (Kl - Y[ml]) * (118 - 108) / (Kl - Ymin)
        res[mh] = 108 + (Y[mh] - Kh) * (118 - 108) / (Ymax - Kh)
        return res

    # Cr_bar 函數 (Eq. 2-12)
    def cr_bar_func(Y, ml, mh, mm):
        res = np.full(Y.shape, 154.0)
        res[ml] = 154 - (Kl - Y[ml]) * (154 - 144) / (Kl - Ymin)
        res[mh] = 154 - (Y[mh] - Kh) * (154 - 132) / (Ymax - Kh)
        return res

    # 執行變換得到 C'b, C'r
    Cb_prime = get_C_prime(Cb, Y, Wcb, WLcb, WHcb, cb_bar_func)
    Cr_prime = get_C_prime(Cr, Y, Wcr, WLcr, WHcr, cr_bar_func)

    # 5. 旋轉與平移 (Eq. 2-14)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x = cos_t * (Cb_prime - cx) + sin_t * (Cr_prime - cy)
    y = -sin_t * (Cb_prime - cx) + cos_t * (Cr_prime - cy)

    # 6. 橢圓判定 (Eq. 2-13) -> 輸出二元圖像
    skin_map = ((x - ecx) ** 2 / a ** 2) + ((y - ecy) ** 2 / b_axis ** 2)
    binary_output = (skin_map <= 1.0).astype(np.uint8) * 255

    return binary_output

folder_path = './'
# 取得所有以 'test_image' 開頭且以 '.jpg' 結尾的檔案清單，並排序
image_files = sorted([f for f in os.listdir(folder_path) if f.startswith('testp') and f.endswith('.jpg')])

print(f"找到 {len(image_files)} 張影像，準備開始處理...")
# --- 範例使用 ---
# ⚠️ 注意: 您需要準備一個名為 'input_image.jpg' 的影像文件在同一個資料夾中
for filename in image_files:
    img_path = os.path.join(folder_path, filename)

    # 1. 讀取影像
    original_img = cv2.imread(img_path)
    if original_img is None:
        continue
    original_skin_mask = hsu_skin_model(original_img)
    output_image = lighting_compensation(img_path)
    emoji = cv2.imread('emoji.png', cv2.IMREAD_UNCHANGED)
    gray = cv2.cvtColor(output_image, cv2.COLOR_BGR2GRAY)
    result_mask = hsu_skin_model(output_image)

    if output_image is not None:
        # 顯示原始影像和補償後的影像
        cv2.imshow("Source Image", original_img)
        cv2.imshow("2. Skin Mask (Original)", original_skin_mask)
        cv2.imshow("Compensated Image", output_image)
        cv2.imshow("result_mask", result_mask)

        # 保存結果
        # cv2.imwrite("compensated_output.jpg", output_image)全角

        cv2.waitKey(0)  # 等待按鍵
        cv2.destroyAllWindows()
# 1. 載入原始影像



# 處理影像





# for (x, y, w, h) in faces:
#     emoji_resized = cv2.resize(emoji, (w, h))
#     overlay_image_alpha(output_image, emoji_resized, x, y)

