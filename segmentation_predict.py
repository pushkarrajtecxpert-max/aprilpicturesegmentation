from ultralytics import YOLO
import cv2

image_path = "D:\\aprilpicturesegmentation\\sample_test_pictures\\00cd855b-6984-4203-81eb-e363f5213f41.jpg"
model = YOLO("D:\\top_accuracy_training_segmentation\\runs\\segment\\WC Cleanliness\\weights\\best.pt")

# Read image first
image = cv2.imread(image_path)

results = model.predict(
    "D:\\aprilpicturesegmentation\\sample_test_pictures\\00cd855b-6984-4203-81eb-e363f5213f41.jpg",
    save=True,
    conf=0.25
)

result = results[0]

masks = result.masks

if masks is not None:

    for mask in masks.xy:

        print(mask)


import cv2
import numpy as np

mask = result.masks.data[0].cpu().numpy()

mask = (mask * 255).astype(np.uint8)

cv2.imwrite("mask.png", mask)

mask = result.masks.data[0].cpu().numpy()

pixel_area = np.sum(mask > 0)

print(pixel_area)


mask = (mask * 255).astype(np.uint8)

contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

cv2.drawContours(image, contours, -1, (0,255,0), 2)

results = model.predict(
    "D:\\aprilpicturesegmentation\\sample_test_pictures\\00cd855b-6984-4203-81eb-e363f5213f41.jpg",
    save=True,
    show=True
)

# Resize mask to match original image size (masks.data is often at model input res, not original)
mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

# Zero out everything outside the mask
isolated = cv2.bitwise_and(image, image, mask=mask_resized)

# Then crop to bounding box of the mask so you're not left with a mostly-black image
ys, xs = np.where(mask_resized > 0)
x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
cropped_isolated = isolated[y1:y2, x1:x2]

cv2.imwrite("cropped_isolated.png", cropped_isolated)