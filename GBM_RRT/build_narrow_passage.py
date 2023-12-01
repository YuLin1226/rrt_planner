#!/usr/bin/python3
# -*- coding: UTF-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

BASE = Path(__file__).resolve().parents[0]
file_name = f"{BASE}/empty_env.png"


map_image = cv2.imread(file_name)
map_image = cv2.cvtColor(map_image, cv2.COLOR_RGB2GRAY)

# resolution is 0.01.
map_image[217:617, 0:200] = 0
map_image[217:617, 280:680] = 0
map_image[217:617, 760:1160] = 0
map_image[217:617, 1240:1517] = 0

# 顯示圖片
plt.imshow(map_image, cmap='gray', vmin=0, vmax=255)
# plt.show()


# # 儲存圖片為 PNG 檔案
cv2.imwrite('narrow_passage.png', map_image)

# # 關閉 Matplotlib 的圖形視窗（如果有的話）
# plt.close()
