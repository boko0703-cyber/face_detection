import cv2
import numpy as np
import os


def lighting_compensation_step_by_step(image_path, gamma_value=2.2):
    """
    執行影像照明補償（基於灰色世界演算法），並回傳中間步驟。
    """
    source_image = cv2.imread(image_path)
    if source_image is None:
        return None, None, None, None

    # Step 1: 顏色轉灰度 (Color to Gray) - 用於觀察亮度分佈
    gray_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)

    # Step 2: Gamma 校正 (Gamma Correction) - 增加線性度
    inv_gamma = 1.0 / gamma_value
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)]).astype("uint8")
    gamma_corrected_gray = cv2.LUT(gray_image, table)

    # Step 3 & 4: 在灰色世界演算法中，我們不再尋找 5% 最亮點
    # 但為了維持您的函數結構，我們將全圖設為遮罩
    white_mask = np.full(gray_image.shape, 255, dtype=np.uint8)

    # Step 5: 執行灰色世界補償
    img_float = source_image.astype(np.float32)
    B, G, R = cv2.split(img_float)

    # 【核心修改】：計算「全圖」各通道的平均值
    r_avg = np.mean(R)
    g_avg = np.mean(G)
    b_avg = np.mean(B)

    # 計算全圖總平均值 (灰色基準)
    avg_gray = (r_avg + g_avg + b_avg) / 3

    # 避免除以零
    if r_avg == 0 or g_avg == 0 or b_avg == 0:
        return source_image, gamma_corrected_gray, white_mask, source_image

    # 計算增益係數
    r_gain = avg_gray / r_avg
    g_gain = avg_gray / g_avg
    b_gain = avg_gray / b_avg
    r_gain = 1.0 + (r_gain - 1.0) * 0.8
    print(f"[{os.path.basename(image_path)}] 灰色世界增益 -> R:{r_gain:.2f}, G:{g_gain:.2f}, B:{b_gain:.2f}")

    # 執行校正並限制數值在 0-255
    R_new = np.clip(R * r_gain, 0, 255)
    G_new = np.clip(G * g_gain, 0, 255)
    B_new = np.clip(B * b_gain, 0, 255)

    corrected_image = cv2.merge([
        B_new.astype(np.uint8),
        G_new.astype(np.uint8),
        R_new.astype(np.uint8)
    ])

    return source_image, gamma_corrected_gray, white_mask, corrected_image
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


# --- 批量處理與展示 ---
folder_path = './'
image_files = sorted([f for f in os.listdir(folder_path) if f.startswith('testp') and f.endswith('.jpg')])

print(f"找到 {len(image_files)} 張影像，準備開始逐步觀察...")

for filename in image_files:
    img_path = os.path.join(folder_path, filename)

    # 執行並獲取各步驟結果
    orig, gamma_gray, mask, final = lighting_compensation_step_by_step(img_path)

    if orig is not None:
        # 1. 原始圖
        cv2.imshow("1. Original Image", orig)
        cv2.imshow("1. Original Image　mask", hsu_skin_model(orig))
        # 2. Gamma 校正後的灰階圖 (觀察對比度提升)
        #cv2.imshow("2. Gamma Corrected Gray", gamma_gray)

        # 3. 參考白點區域 (白色部分即為演算法選中的 5% 參考像素)
        #cv2.imshow("3. Reference White Mask (Top 5%)", mask)

        # 4. 最終照明補償結果
        cv2.imshow("4. Final Compensated Image", final)

        cv2.imshow("4. Final Compensated Image　mask", hsu_skin_model(final))
        print(f"正在展示: {filename}。按任意鍵看下一張，按 ESC 退出。")

        key = cv2.waitKey(0) & 0xFF
        if key == 27:  # ESC
            break
        cv2.destroyAllWindows()

cv2.destroyAllWindows()