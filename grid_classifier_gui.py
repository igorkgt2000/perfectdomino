import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import joblib
import os

# --- Configuration (Should match svm_classify.py) ---
IMG_SIZE = (64, 64)
MODEL_PATH = "THE model version 1.pkl"
SCALER_PATH = "feature_scaler.pkl"
VOCAB_PATH = "sift_vocabulary.pkl"
LDA_PATH = "lda_model.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"

# HOG Parameters (Must match training script)
HOG_PARAMS = {
    'winSize': IMG_SIZE,
    'blockSize': (16, 16),
    'blockStride': (8, 8),
    'cellSize': (8, 8),
    'nbins': 9
}

# --- Load Models and Artifacts ---
try:
    print("Loading models and artifacts...")
    svm_model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    sift_vocabulary = joblib.load(VOCAB_PATH)
    lda_model = joblib.load(LDA_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    print("Models loaded successfully.")
except FileNotFoundError as e:
    messagebox.showerror("Error", f"Failed to load model artifact: {e}. Make sure all .pkl files are in the same directory as the script.")
    exit()
except Exception as e:
     messagebox.showerror("Error", f"An unexpected error occurred loading models: {e}")
     exit()

# --- Feature Extraction Functions (Adapted from svm_classify.py) ---
# Initialize SIFT
sift = cv2.SIFT_create()
# Initialize HOG descriptor
hog_desc = cv2.HOGDescriptor(HOG_PARAMS['winSize'], HOG_PARAMS['blockSize'],
                            HOG_PARAMS['blockStride'], HOG_PARAMS['cellSize'],
                            HOG_PARAMS['nbins'])
# Determine expected HOG size once
try:
    _dummy_img = np.zeros((IMG_SIZE[1], IMG_SIZE[0]), dtype=np.uint8)
    _dummy_hog = hog_desc.compute(_dummy_img)
    if _dummy_hog is not None:
        HOG_EXPECTED_SIZE = _dummy_hog.flatten().shape[0]
    else:
        # Fallback if compute returns None (shouldn't happen with zeros)
        HOG_EXPECTED_SIZE = 1764 # Default based on common params
    print(f"Expected HOG Feature vector length: {HOG_EXPECTED_SIZE}")
except Exception as e:
    print(f"Warning: Could not automatically determine HOG size. Using fallback. Error: {e}")
    HOG_EXPECTED_SIZE = 1764 # Default based on common params

def extract_hog_features_single(img):
    """Extracts HOG features from a single image."""
    descriptor = hog_desc.compute(img)
    if descriptor is not None:
        return descriptor.flatten()
    else:
        print("Warning: HOG computation failed for a cell. Returning zeros.")
        return np.zeros(HOG_EXPECTED_SIZE)

def extract_sift_bovw_features_single(img, vocabulary):
    """Extracts BoVW histogram for a single image using the SIFT vocabulary."""
    k = vocabulary.n_clusters
    bovw_feature = np.zeros(k, dtype=np.float32)
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = sift.detectAndCompute(gray_img, None)

    if descriptors is not None:
        words = vocabulary.predict(descriptors)
        hist, _ = np.histogram(words, bins=np.arange(k + 1))
        hist = hist.astype(np.float32)
        if np.sum(hist) > 0:
            norm_hist = hist / (np.linalg.norm(hist, ord=1) + 1e-6) # L1 norm
            bovw_feature = norm_hist
    # else: image with no descriptors gets a zero vector histogram
    return bovw_feature

def extract_color_histogram_single(img, bins=(8, 8, 8)):
    """Extracts normalized BGR color histogram from a single image."""
    hist_b = cv2.calcHist([img], [0], None, [bins[0]], [0, 256])
    hist_g = cv2.calcHist([img], [1], None, [bins[1]], [0, 256])
    hist_r = cv2.calcHist([img], [2], None, [bins[2]], [0, 256])
    cv2.normalize(hist_b, hist_b, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(hist_g, hist_g, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(hist_r, hist_r, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    hist_features = np.concatenate((hist_b, hist_g, hist_r)).flatten()
    return hist_features

# --- GUI Application ---
class GridClassifierApp:
    def __init__(self, master):
        self.master = master
        master.title("5x5 Grid Classifier")

        # Prevent window resizing which can mess up grid layout
        master.resizable(False, False)

        self.top_frame = tk.Frame(master)
        self.top_frame.pack(pady=10)

        self.load_button = tk.Button(self.top_frame, text="Load 5x5 Grid Image", command=self.load_and_classify)
        self.load_button.pack()

        self.grid_frame = tk.Frame(master, bd=2, relief=tk.SUNKEN)
        self.grid_frame.pack(padx=10, pady=10)

        self.cell_labels = [[None for _ in range(5)] for _ in range(5)]
        self.cell_images = [[None for _ in range(5)] for _ in range(5)] # To hold references
        self.cell_image_labels = [[None for _ in range(5)] for _ in range(5)] # Labels to display images

        # Create the 5x5 grid structure
        for r in range(5):
            for c in range(5):
                cell_frame = tk.Frame(self.grid_frame, width=100, height=120, bd=1, relief=tk.RAISED) # Increased height
                cell_frame.grid(row=r, column=c, padx=2, pady=2)
                cell_frame.pack_propagate(False) # Prevent frame from shrinking to fit content

                # Label for the image
                img_label = tk.Label(cell_frame, text="?", bg="lightgrey")
                img_label.pack(expand=True, fill=tk.BOTH) # Fill space for image
                self.cell_image_labels[r][c] = img_label

                # Label for the prediction
                pred_label = tk.Label(cell_frame, text="-", font=("Arial", 8), width=15, anchor='center') # Fixed width, centered
                pred_label.pack(side=tk.BOTTOM, fill=tk.X) # Place prediction at the bottom
                self.cell_labels[r][c] = pred_label

    def load_and_classify(self):
        filepath = filedialog.askopenfilename(
            title="Select 5x5 Grid Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.gif")]
        )
        if not filepath:
            return # User cancelled

        try:
            # Robust way to load image with potentially non-ASCII paths
            try:
                nparr = np.fromfile(filepath, np.uint8)
                full_img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception as read_err:
                 # Catch potential errors during file reading or decoding itself
                 print(f"Error reading/decoding file: {read_err}")
                 raise ValueError("Could not read or decode image file.")

            # Load the full grid image using OpenCV - OLD WAY COMMENTED OUT
            # full_img_cv = cv2.imread(filepath)

            if full_img_cv is None:
                # This check remains important - file might be read but not be a valid image
                raise ValueError("Could not decode image data. Invalid image format?")

            h, w, _ = full_img_cv.shape
            cell_h, cell_w = h // 5, w // 5

            # Check if dimensions are roughly divisible by 5
            if h % 5 != 0 or w % 5 != 0:
                 messagebox.showwarning("Warning", f"Image dimensions ({w}x{h}) not perfectly divisible by 5. Cells might be slightly uneven.")

            print(f"Loaded image: {filepath} ({w}x{h}). Cell size: {cell_w}x{cell_h}")

            all_features = []
            cell_images_pil = [[None for _ in range(5)] for _ in range(5)]

            # Process each cell
            for r in range(5):
                for c in range(5):
                    # Define cell boundaries
                    y_start, y_end = r * cell_h, (r + 1) * cell_h
                    x_start, x_end = c * cell_w, (c + 1) * cell_w

                    # Extract cell
                    cell = full_img_cv[y_start:y_end, x_start:x_end]

                    # Resize cell to required IMG_SIZE
                    cell_resized = cv2.resize(cell, IMG_SIZE, interpolation=cv2.INTER_AREA)

                    # Store PIL version for display
                    cell_pil = Image.fromarray(cv2.cvtColor(cell_resized, cv2.COLOR_BGR2RGB))
                    cell_images_pil[r][c] = cell_pil # Keep PIL image

                    # --- Feature Extraction ---
                    hog_f = extract_hog_features_single(cell_resized)
                    sift_f = extract_sift_bovw_features_single(cell_resized, sift_vocabulary)
                    color_f = extract_color_histogram_single(cell_resized)

                    # Combine features
                    combined_f = np.hstack((hog_f, sift_f, color_f)).reshape(1, -1) # Reshape for single sample
                    all_features.append(combined_f)

            # Combine all cell features into one array for batch processing
            if not all_features:
                 messagebox.showerror("Error", "Could not extract features from any cell.")
                 return

            features_matrix = np.vstack(all_features)
            print(f"Feature matrix shape: {features_matrix.shape}")

            # --- Scaling & LDA ---
            features_scaled = scaler.transform(features_matrix)
            features_lda = lda_model.transform(features_scaled)
            print(f"LDA transformed shape: {features_lda.shape}")

            # --- Prediction ---
            # Reverted back to simple predict
            predictions = svm_model.predict(features_lda)
            predicted_labels = label_encoder.inverse_transform(predictions)
            print(f"Predicted labels: {predicted_labels}")

            # --- Update GUI ---
            idx = 0
            for r in range(5):
                for c in range(5):
                    # Update cell image
                    self.cell_images[r][c] = ImageTk.PhotoImage(cell_images_pil[r][c]) # Convert PIL to Tkinter image
                    self.cell_image_labels[r][c].config(image=self.cell_images[r][c], text="") # Display image

                    # Update prediction label using the direct prediction
                    self.cell_labels[r][c].config(text=predicted_labels[idx])
                    idx += 1

        except Exception as e:
            messagebox.showerror("Error", f"Failed to process image: {e}")
            # Optionally reset grid
            for r in range(5):
                for c in range(5):
                     self.cell_labels[r][c].config(text="-")
                     self.cell_image_labels[r][c].config(image="", text="?", bg="lightgrey") # Reset image display


if __name__ == "__main__":
    root = tk.Tk()
    app = GridClassifierApp(root)
    root.mainloop() 