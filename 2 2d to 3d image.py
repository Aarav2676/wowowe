import cv2
import numpy as np
from google.colab import files

# ==== UPLOAD IMAGES ====
print("Upload left image (and optionally right image)")
uploaded = files.upload()

# Extract filenames
uploaded_files = list(uploaded.keys())
if len(uploaded_files) == 0:
    raise ValueError("No files uploaded!")

# Load left image
left_path = uploaded_files[0]
imgL = cv2.imread(left_path, cv2.IMREAD_GRAYSCALE)

# Load right image if available
if len(uploaded_files) > 1:
    right_path = uploaded_files[1]
    imgR = cv2.imread(right_path, cv2.IMREAD_GRAYSCALE)
else:
    print("Only one image uploaded, creating fake stereo pair...")
    shift_pixels = 5
    imgR = np.roll(imgL, shift_pixels, axis=1)

# Ensure same size
if imgL.shape != imgR.shape:
    imgR = cv2.resize(imgR, (imgL.shape[1], imgL.shape[0]))

# ==== STEREO MATCHING ====
window_size = 5
num_disp = 64
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=num_disp,
    blockSize=window_size,
    uniquenessRatio=5,
    speckleWindowSize=50,
    speckleRange=2,
    disp12MaxDiff=1,
    P1=8 * 3 * window_size ** 2,
    P2=32 * 3 * window_size ** 2
)

disparity = stereo.compute(imgL, imgR).astype(np.float32) / 16.0
disp_vis = cv2.normalize(disparity, None, alpha=0, beta=255,
                         norm_type=cv2.NORM_MINMAX)
disp_vis = np.uint8(disp_vis)

# ==== SHOW IN NOTEBOOK ====
from matplotlib import pyplot as plt

plt.figure(figsize=(15,5))
plt.subplot(1,3,1)
plt.title("Left Image")
plt.imshow(imgL, cmap='gray')

plt.subplot(1,3,2)
plt.title("Right Image")
plt.imshow(imgR, cmap='gray')

plt.subplot(1,3,3)
plt.title("Disparity Map")
plt.imshow(disp_vis, cmap='inferno')

plt.show()