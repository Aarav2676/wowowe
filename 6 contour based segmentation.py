import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab.patches import cv2_imshow
from google.colab import files

# -------------------------------
# Step 1: Upload Image
# -------------------------------
uploaded = files.upload()  # Choose a file from your system
image_path = list(uploaded.keys())[0]
image = cv2.imread(image_path)

# -------------------------------
# Step 2: Preprocessing
# -------------------------------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)         # Convert to grayscale
blurred = cv2.GaussianBlur(gray, (5, 5), 0)            # Gaussian blur
edged = cv2.Canny(blurred, 50, 150)                    # Canny edge detection

# -------------------------------
# Step 3: Contour Detection
# -------------------------------
contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contour_image = image.copy()
cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)

# -------------------------------
# Step 4: Display results (Step-by-step)
# -------------------------------
print("Original Image:")
cv2_imshow(image)

print("Grayscale Image:")
cv2_imshow(gray)

print("Blurred Image:")
cv2_imshow(blurred)

print("Edge Detection Result:")
cv2_imshow(edged)

print("Contours Detected:")
cv2_imshow(contour_image)

# -------------------------------
# Step 5: Final Comparison in One Figure
# -------------------------------
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.title('Original Image')
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

plt.subplot(1, 3, 2)
plt.title('Edge Detection')
plt.imshow(edged, cmap='gray')

plt.subplot(1, 3, 3)
plt.title('Contours')
plt.imshow(cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB))

plt.tight_layout()
plt.show()