import os
import cv2
import numpy as np
import sys
from pathlib import Path

# --- Configuration ---
target_dir = "cell_crops"
blur_kernel_size = (5, 5)
sharpen_kernel = np.array([[-1,-1,-1],
                           [-1, 9,-1],
                           [-1,-1,-1]])
brightness_delta = 50 # How much to add/subtract for brightness adjustment
# ---------------------

def change_brightness(image, delta):
    """Adjusts image brightness by adding delta to each channel."""
    # Use np.int16 to allow temporary negative values during calculation
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[:, :, 2] += delta
    # Clip values to the valid 0-255 range
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    # Convert back to uint8 and then to BGR
    adjusted_hsv = hsv.astype(np.uint8)
    bright_image = cv2.cvtColor(adjusted_hsv, cv2.COLOR_HSV2BGR)
    return bright_image

# Check if the target directory exists
if not os.path.isdir(target_dir):
    print(f"Error: Directory '{target_dir}' not found.")
    sys.exit(1)

print(f"Starting data augmentation in '{target_dir}'...")

# Find original images (assuming they don't have augmentation suffixes)
original_images = []
for subdir, dirs, files in os.walk(target_dir):
    # Skip the root 'cell_crops' directory itself
    if os.path.abspath(subdir) == os.path.abspath(target_dir):
        continue
    for filename in files:
        # Crude check: if filename has underscores like our suffixes, assume it's already augmented
        # This prevents re-augmenting already augmented images if script is run multiple times
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')) and '_rot' not in filename and '_blur' not in filename and '_sharp' not in filename and '_dim' not in filename and '_bright' not in filename:
            original_images.append(os.path.join(subdir, filename))

print(f"Found {len(original_images)} original images to augment.")

processed_count = 0
for file_path in original_images:
    try:
        img = cv2.imread(file_path)
        if img is None:
            print(f"Warning: Could not read image {file_path}. Skipping.")
            continue

        path_obj = Path(file_path)
        original_stem = path_obj.stem
        original_suffix = path_obj.suffix
        subdir = path_obj.parent

        # 1. Rotations
        for angle in [0, 90, 180, 270]:
            if angle == 0:
                rotated_img = img
                rot_suffix = "_rot0"
            elif angle == 90:
                rotated_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                rot_suffix = "_rot90"
            elif angle == 180:
                rotated_img = cv2.rotate(img, cv2.ROTATE_180)
                rot_suffix = "_rot180"
            else: # 270
                rotated_img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                rot_suffix = "_rot270"

            # Images for blur/sharpen variations (including original)
            focus_images = {"orig": rotated_img}
            focus_suffixes = {"orig": ""} # No suffix for original focus

            # 2. Blur / Sharpen variations (add only if different from rotated)
            blurred = cv2.GaussianBlur(rotated_img, blur_kernel_size, 0)
            sharpened = cv2.filter2D(rotated_img, -1, sharpen_kernel)

            # Check if blurred/sharpened is different enough to save (optional check)
            # This avoids saving identical files if blur/sharpen has no effect
            if not np.array_equal(rotated_img, blurred):
                focus_images["blur"] = blurred
                focus_suffixes["blur"] = "_blur"
            if not np.array_equal(rotated_img, sharpened):
                 focus_images["sharp"] = sharpened
                 focus_suffixes["sharp"] = "_sharp"

            # Iterate through focus variations (Original, Blur, Sharpen)
            for focus_key, focus_img in focus_images.items():
                focus_suffix = focus_suffixes[focus_key]

                # Images for brightness variations (including original)
                brightness_images = {"orig": focus_img}
                brightness_suffixes = {"orig": ""} # No suffix for original brightness

                # 3. Brightness variations
                dimmed = change_brightness(focus_img, -brightness_delta)
                brightened = change_brightness(focus_img, brightness_delta)

                if not np.array_equal(focus_img, dimmed):
                    brightness_images["dim"] = dimmed
                    brightness_suffixes["dim"] = "_dim"
                if not np.array_equal(focus_img, brightened):
                    brightness_images["bright"] = brightened
                    brightness_suffixes["bright"] = "_bright"

                # Iterate through brightness variations (Original, Dim, Bright)
                for bright_key, final_img in brightness_images.items():
                    bright_suffix = brightness_suffixes[bright_key]

                    # Construct final filename and save
                    # Skip saving if it's the original image (rot0, no focus change, no bright change)
                    if not (angle == 0 and focus_key == "orig" and bright_key == "orig"):
                        new_filename = f"{original_stem}{rot_suffix}{focus_suffix}{bright_suffix}{original_suffix}"
                        save_path = os.path.join(subdir, new_filename)
                        cv2.imwrite(save_path, final_img)
                        # print(f"Saved: {save_path}") # Optional: print every saved file

        processed_count += 1
        if processed_count % 50 == 0:
             print(f"Processed {processed_count}/{len(original_images)} original images...")

    except Exception as e:
        print(f"Error processing original file {file_path}: {e}")

print(f"Finished augmenting data. Processed {processed_count} original images.") 