import cv2
import numpy as np
import os


def lighting_compensation_step_by_step(image_path, gamma_value=2.2):
    source_image = image_path
    if source_image is None: return None

    # Step 1 & 2: 轉灰階與 Gamma (維持原狀)
    gray_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
    inv_gamma = 1.0 / gamma_value
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)]).astype("uint8")
    gamma_corrected_gray = cv2.LUT(gray_image, table)

    # Step 3: 找最亮的 1% (縮小範圍，避免抓到膚色，只抓反光點)
    # 膚色通常不會是畫面中最亮的 Top 1%
    hist = cv2.calcHist([gamma_corrected_gray], [0], None, [256], [0, 256])
    total_pixels = gamma_corrected_gray.size
    target_pixel_count = total_pixels * 0.01  # 從 5% 改為 1%
    current_count = 0
    reference_white_threshold = 255
    for i in range(255, -1, -1):
        current_count += hist[i][0]
        if current_count >= target_pixel_count:
            reference_white_threshold = i
            break

    white_mask = (gamma_corrected_gray >= reference_white_threshold).astype(np.uint8) * 255

    # Step 5: 補償邏輯修改
    B, G, R = cv2.split(source_image.astype(np.float32))
    mask = gamma_corrected_gray >= reference_white_threshold

    r_avg = np.mean(R[mask])
    g_avg = np.mean(G[mask])
    b_avg = np.mean(B[mask])

    # 【重要修改】基準點不要取三者平均，取 B, G, R 中的最大值
    # 這樣會以「最接近白的通道」為準，其他通道向上補齊，而不會向下壓低
    max_val = max(r_avg, g_avg, b_avg)

    # 引入強度控制 (0.0 ~ 1.0)，0.6 代表只修正 60%，保留一點自然膚色
    strength = 0.6

    r_gain = 1 + (max_val / (r_avg + 1e-6) - 1) * strength
    g_gain = 1 + (max_val / (g_avg + 1e-6) - 1) * strength
    b_gain = 1 + (max_val / (b_avg + 1e-6) - 1) * strength

    R_new = np.clip(R * r_gain, 0, 255)
    G_new = np.clip(G * g_gain, 0, 255)
    B_new = np.clip(B * b_gain, 0, 255)

    corrected = cv2.merge([B_new.astype(np.uint8), G_new.astype(np.uint8), R_new.astype(np.uint8)])
    return corrected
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
# 讀取原始偏黃的照片

folder_path = './'
image_files = sorted([f for f in os.listdir(folder_path) if f.startswith('testp') and f.endswith('.jpg')])

print(f"找到 {len(image_files)} 張影像，準備開始逐步觀察...")

for filename in image_files:
    img_path = os.path.join(folder_path, filename)

    # 執行並獲取各步驟結果
    img=cv2.imread(img_path)

    if img is not None:

        img_mask = hsu_skin_model(img)

        # 建立白平衡演習器 (SimpleWB)
        # 註：這需要安裝 opencv-contrib-python
        wb = cv2.xphoto.createSimpleWB()
        corrected_img = wb.balanceWhite(img)
        corrected_img_mask = hsu_skin_model(corrected_img)

        result = gray_world_correction(img)
        result_mask=hsu_skin_model(result)

        pr=lighting_compensation_step_by_step(img)
        pr_mask=hsu_skin_model(pr)

        # 顯示與儲存結果
        cv2.imshow('ori', img)
        cv2.imshow('ori　mask', img_mask)
        cv2.imshow('Corrected', corrected_img)
        cv2.imshow('Corrected　Mask', corrected_img_mask)
        cv2.imshow('Gray World Result', result)
        cv2.imshow('Gray World Result　mask', result_mask)
        cv2.imshow('Perfect Reflection', pr)
        cv2.imshow('Perfect Reflection mask', pr_mask)
        #cv2.imwrite('output_corrected.jpg', corrected_img)
        cv2.waitKey(0)