# Import necessary libraries
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import MiniBatchKMeans # Faster KMeans for large number of descriptors
# from thundersvm import SVC       # <- Using ThunderSVM SVC
from sklearn.svm import SVC        # <- Using scikit-learn SVC (REINSTATED)
# from sklearn.ensemble import RandomForestClassifier # Added for RandomForest (COMMENTED OUT)
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pathlib import Path
import time
import joblib # For potentially saving the model/scaler/vocabulary
import sys # Added for sys.exit
from imblearn.under_sampling import RandomUnderSampler # Added for undersampling
from imblearn.over_sampling import SMOTE              # Added for SMOTE
from imblearn.pipeline import Pipeline               # Added for combining samplers
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA # Added for LDA

# --- Configuration ---
IMG_SIZE = (64, 64)
TRAIN_DIR = "cell_crops"
TEST_DIR = "test_set"

# HOG Parameters (adjust as needed)
# Ensure winSize matches IMG_SIZE
HOG_PARAMS = {
    'winSize': IMG_SIZE,
    'blockSize': (16, 16),    # Size of blocks in pixels (must be multiple of cellSize)
    'blockStride': (8, 8),    # Block overlap (affects feature vector length)
    'cellSize': (8, 8),      # Size of cells in pixels
    'nbins': 9                # Number of orientation bins
}

# SIFT Parameters
SIFT = cv2.SIFT_create()
# ORB = cv2.ORB_create(nfeatures=1000) # Using ORB instead, aiming for 1000 features (REVERTED)

# Bag of Visual Words (BoVW) Parameters
BOW_K = 1000 # Vocabulary size (number of clusters/visual words) - Reset to 1000

# SVM Parameters for GridSearchCV (EXPANDED)
SVM_PARAM_GRID = [
    {
        'kernel': ['rbf'],
        'C': [0.1, 1, 10, 100],
        'gamma': [0.1, 0.01, 0.001] # Only relevant for rbf
    },
    {
        'kernel': ['linear'],
        'C': [0.1, 1, 10, 100]
    }
]

# --- Helper Functions ---

def load_data(data_dir):
    """Loads images and labels from subdirectories."""
    images = []
    labels = []
    filepaths = []
    # Handle potential missing directory
    if not os.path.isdir(data_dir):
        print(f"Error: Directory '{data_dir}' not found.")
        return images, labels, filepaths # Return empty lists

    label_names = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    print(f"Loading data from {data_dir}. Found labels: {label_names}")

    loaded_count = 0 # Progress counter
    for label in label_names:
        # Skip the 'home_0_crown' directory specifically during training data loading
        # if data_dir == TRAIN_DIR and label == 'home_0_crown':  # <-- COMMENT OUT THIS BLOCK
        #     print(f"Skipping training directory: {label}")
        #     continue
        label_dir = os.path.join(data_dir, label)
        if not os.path.isdir(label_dir): # Skip files that might be at the root of data_dir
            continue
        for filename in os.listdir(label_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_path = os.path.join(label_dir, filename)
                try:
                    # Load image
                    img = cv2.imread(file_path)
                    if img is None:
                        print(f"Warning: Could not read {file_path}. Skipping.")
                        continue
                    # Ensure image is resized (should already be, but double-check)
                    if img.shape[0] != IMG_SIZE[1] or img.shape[1] != IMG_SIZE[0]:
                        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)

                    images.append(img)
                    labels.append(label)
                    filepaths.append(file_path)
                    loaded_count += 1
                    if loaded_count % 500 == 0:
                        print(f"  Loaded {loaded_count} images from {data_dir}...")
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
    print(f"Loaded {len(images)} images from {data_dir}.")
    return images, labels, filepaths

def extract_hog_features(images, hog_desc):
    """Extracts HOG features from a list of images."""
    print("Extracting HOG features...")
    hog_features = []
    expected_size = -1 # Initialize expected size

    # Compute expected size from the first image that works
    for img_check in images:
         descriptor_check = hog_desc.compute(img_check)
         if descriptor_check is not None:
             expected_size = descriptor_check.flatten().shape[0]
             print(f"Determined HOG Feature vector length: {expected_size}")
             break
    if expected_size == -1:
        raise ValueError("HOG computation failed for all images. Cannot determine feature size.")

    for i, img in enumerate(images):
        descriptor = hog_desc.compute(img)
        if descriptor is not None:
            hog_features.append(descriptor.flatten())
        else:
             print(f"Warning: HOG computation failed for image index {i}. Appending zeros.")
             hog_features.append(np.zeros(expected_size))

    return np.array(hog_features)


def get_all_sift_descriptors(images):
    """Detects SIFT keypoints and computes descriptors for all images."""
    print("Extracting SIFT descriptors for vocabulary building...")
    all_descriptors_list = []
    img_indices_with_descriptors = []
    processed_count = 0 # Progress counter
    for i, img in enumerate(images):
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = SIFT.detectAndCompute(gray_img, None)
        if descriptors is not None:
            all_descriptors_list.append(descriptors)
            img_indices_with_descriptors.append(i)
        processed_count += 1
        if processed_count % 500 == 0:
            print(f"  Processed {processed_count}/{len(images)} images for SIFT descriptors...")
        # else:
        #     print(f"Warning: No SIFT descriptors found for image index {i}.")

    if not all_descriptors_list:
        raise ValueError("No SIFT descriptors found in any training image. Cannot build vocabulary.")

    # Concatenate descriptors into a single NumPy array
    all_descriptors_np = np.vstack(all_descriptors_list) # SIFT descriptors are float32 by default
    print(f"Extracted {all_descriptors_np.shape[0]} SIFT descriptors from {len(img_indices_with_descriptors)} images.")
    return all_descriptors_np, img_indices_with_descriptors

def build_sift_vocabulary(descriptors, k):
    """Builds the visual vocabulary using KMeans."""
    print(f"Building SIFT vocabulary with k={k}...")
    # Using MiniBatchKMeans for potentially large number of descriptors
    # Added explicit n_init=10 based on future scikit-learn changes warning
    kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=min(k*10, descriptors.shape[0]), n_init=10)
    kmeans.fit(descriptors)
    print("Vocabulary built.")
    return kmeans

def extract_sift_bovw_features(images, vocabulary):
    """Extracts BoVW histograms for images using the SIFT vocabulary."""
    print("Extracting SIFT BoVW features...")
    k = vocabulary.n_clusters
    bovw_features = np.zeros((len(images), k), dtype=np.float32)

    processed_count = 0 # Progress counter
    for i, img in enumerate(images):
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = SIFT.detectAndCompute(gray_img, None)
        if descriptors is not None:
            # Predict the cluster (visual word) for each descriptor
            words = vocabulary.predict(descriptors)
            # Compute the histogram
            hist, _ = np.histogram(words, bins=np.arange(k + 1))
            # L1 normalization (optional, but often helpful)
            hist = hist.astype(np.float32)
            if np.sum(hist) > 0: # Avoid division by zero for images with no matching words (though unlikely)
                 norm_hist = hist / (np.linalg.norm(hist, ord=1) + 1e-6) # Add epsilon for stability
                 bovw_features[i] = norm_hist
        processed_count += 1
        if processed_count % 500 == 0:
            print(f"  Generated BoVW histograms for {processed_count}/{len(images)} images...")
        # else: # Image with no descriptors gets a zero vector histogram
        #     print(f"Warning: No SIFT descriptors found for image index {i}. Using zero histogram.")
            pass # Already initialized to zeros

    return bovw_features

def extract_color_histogram(images, bins=(8, 8, 8)):
    """Extracts normalized BGR color histograms from a list of images."""
    print(f"Extracting Color Histograms with {bins} bins...")
    all_histograms = []
    for i, img in enumerate(images):
        # Compute histogram for each channel
        hist_b = cv2.calcHist([img], [0], None, [bins[0]], [0, 256])
        hist_g = cv2.calcHist([img], [1], None, [bins[1]], [0, 256])
        hist_r = cv2.calcHist([img], [2], None, [bins[2]], [0, 256])
        # Normalize histograms (using L2 norm)
        cv2.normalize(hist_b, hist_b, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        cv2.normalize(hist_g, hist_g, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        cv2.normalize(hist_r, hist_r, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        # Concatenate histograms
        hist_features = np.concatenate((hist_b, hist_g, hist_r)).flatten()
        all_histograms.append(hist_features)
        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1}/{len(images)} images for color histograms...")
    print(f"Color histogram feature vector length: {all_histograms[0].shape[0]}")
    return np.array(all_histograms)

# --- Main Execution ---
if __name__ == "__main__":
    main_start_time = time.time()

    # 1. Load Data
    print("--- Loading Data ---")
    train_images, train_labels_raw, _ = load_data(TRAIN_DIR)
    test_images, test_labels_raw, test_filepaths = load_data(TEST_DIR)

    if not train_images:
        print(f"Error: No training images loaded from {TRAIN_DIR}. Exiting.")
        sys.exit(1)
    if not test_images:
         print(f"Error: No testing images loaded from {TEST_DIR}. Exiting.")
         sys.exit(1)

    # Encode labels
    le = LabelEncoder()
    train_labels = le.fit_transform(train_labels_raw)

    # Check for labels present in test set but not in training set
    unique_test_labels = set(test_labels_raw)
    known_train_labels = set(le.classes_)
    unknown_labels = unique_test_labels - known_train_labels

    if unknown_labels:
        print(f"Warning: Test set contains labels not present in the training set: {unknown_labels}")
        print("Filtering test set to include only known labels.")
        # Filter test_images, test_labels_raw, test_filepaths
        filtered_test_indices = [i for i, label in enumerate(test_labels_raw) if label in known_train_labels]
        test_images = [test_images[i] for i in filtered_test_indices]
        test_labels_raw = [test_labels_raw[i] for i in filtered_test_indices]
        # test_filepaths = [test_filepaths[i] for i in filtered_test_indices] # Keep track if needed
        if not test_images:
            print("Error: After filtering, no test images remain with known labels. Exiting.")
            sys.exit(1)
        print(f"Filtered test set size: {len(test_images)} images.")

    test_labels = le.transform(test_labels_raw) # Transform the (potentially filtered) raw labels

    print(f"Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    print(f"Training samples before undersampling: {len(train_images)}")
    print(f"Test samples: {len(test_images)}")

    # 2. Feature Extraction (MOVED EARLIER)
    print("\n--- Feature Extraction --- (Extracting from ALL loaded data first)")
    # Initialize HOG descriptor
    hog = cv2.HOGDescriptor(HOG_PARAMS['winSize'], HOG_PARAMS['blockSize'],
                            HOG_PARAMS['blockStride'], HOG_PARAMS['cellSize'],
                            HOG_PARAMS['nbins'])

    # HOG Features
    print("Extracting HOG...")
    train_hog = extract_hog_features(train_images, hog)
    test_hog = extract_hog_features(test_images, hog)

    # SIFT BoVW Features
    print("Extracting SIFT BoVW...")
    all_train_sift_desc, _ = get_all_sift_descriptors(train_images)
    sift_vocabulary = build_sift_vocabulary(all_train_sift_desc, BOW_K)
    train_sift_bovw = extract_sift_bovw_features(train_images, sift_vocabulary)
    test_sift_bovw = extract_sift_bovw_features(test_images, sift_vocabulary)

    # Color Histogram Features
    print("Extracting Color Histograms...")
    train_color_hist = extract_color_histogram(train_images)
    test_color_hist = extract_color_histogram(test_images)

    # Combine Features (HOG + SIFT BoVW + Color Histogram)
    print("Combining HOG, SIFT BoVW, and Color Histogram features...")
    train_features_combined = np.hstack((train_hog, train_sift_bovw, train_color_hist))
    test_features_combined = np.hstack((test_hog, test_sift_bovw, test_color_hist))
    print(f"Combined training feature vector shape: {train_features_combined.shape}")
    print(f"Combined test feature vector shape: {test_features_combined.shape}")

    # 2b. Undersampling Training Data (Reverted to simple Undersampling)
    # print("\n--- Undersampling Training Data ---")
    # rus = RandomUnderSampler(random_state=42)
    # train_features_resampled, train_labels_resampled = rus.fit_resample(train_features_combined, train_labels)
    # print(f"Training samples after undersampling: {train_features_resampled.shape[0]}")
    # print(f"Class distribution after undersampling: {np.bincount(train_labels_resampled)}")

    # 3. Feature Scaling (Using Resampled Training Data)
    print("\n--- Feature Scaling ---")
    scaler = StandardScaler()
    # Fit on the full training data now
    train_features_scaled = scaler.fit_transform(train_features_combined)
    test_features_scaled = scaler.transform(test_features_combined) # Transform original test data
    print("Features scaled.")

    # 4. LDA Dimensionality Reduction (ADDED)
    print("\n--- LDA Dimensionality Reduction ---")
    # n_components cannot be larger than n_classes - 1
    # Use original labels now
    n_comp = min(len(np.unique(train_labels)) - 1, train_features_scaled.shape[1])
    print(f"Applying LDA to reduce features to {n_comp} components...")
    lda = LDA(n_components=n_comp)
    # Fit LDA on the scaled full training data and transform it
    train_features_lda = lda.fit_transform(train_features_scaled, train_labels)
    # Transform the scaled test data
    test_features_lda = lda.transform(test_features_scaled)
    print(f"LDA completed. New training feature shape: {train_features_lda.shape}")
    print(f"LDA completed. New test feature shape: {test_features_lda.shape}")

    # 5. SVM Training and Tuning (Using Resampled, Scaled, LDA-Reduced Training Data) - REINSTATED
    print("\n--- SVM Training and Tuning ---")
    print("Performing GridSearchCV to find best SVM parameters...")

    # Check if we have enough samples in each class for cross-validation (default cv=5)
    # If not, reduce cv or use StratifiedKFold
    # Use original labels
    min_samples_per_class = np.min(np.bincount(train_labels))
    cv_folds = min(5, min_samples_per_class) # Use at most 5 folds, limited by smallest class
    if cv_folds < 2:
        print(f"Warning: Smallest class has only {min_samples_per_class} samples. Cannot perform cross-validation. Training with default parameters.")
        # Train with default parameters or best guess if CV fails
        # Use thundersvm.SVC here too if CV fails
        best_svm = SVC(probability=True, random_state=42, C=1, gamma=0.01, kernel='rbf', class_weight='balanced') # Use best params from previous run as guess
        # Fit on full LDA features
        best_svm.fit(train_features_lda, train_labels)
    else:
        print(f"Using {cv_folds}-fold cross-validation.")
        # Use SVC for the grid search
        svm = SVC(probability=True, random_state=42, class_weight='balanced') # probability=True is useful but slower, added class_weight
        # Setting n_jobs=-1 to use all cores. Set cv=3 for fewer folds.
        grid_search = GridSearchCV(svm, SVM_PARAM_GRID, cv=3, n_jobs=-1, verbose=2) # cv=3, Increased verbosity, n_jobs=-1
        # Fit on full LDA features
        grid_search.fit(train_features_lda, train_labels)

        print(f"\nBest parameters found: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        best_svm = grid_search.best_estimator_

    # 6. Evaluation on Test Set (Using LDA-Reduced Test Features)
    print("\n--- Evaluation on Test Set ---")
    test_pred = best_svm.predict(test_features_lda) # Use the trained SVC model

    accuracy = accuracy_score(test_labels, test_pred)
    print(f"\nTest Set Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(test_labels, test_pred, target_names=le.classes_, zero_division=0))

    print("\nConfusion Matrix:")
    # Ensure labels match between test_labels and unique(test_pred) if needed for plotting
    cm = confusion_matrix(test_labels, test_pred, labels=le.transform(le.classes_))
    print(cm)
    # Simple print of CM with labels
    print("      " + " ".join([f"{c[:5]:<5}" for c in le.classes_]))
    for i, row in enumerate(cm):
        print(f"{le.classes_[i][:5]:<5} " + " ".join([f"{x:<5}" for x in row]))

    # Optional: Save the best model, scaler, vocabulary, label encoder
    print("\n--- Saving Artifacts ---")
    try:
        joblib.dump(best_svm, 'best_svm_model.pkl')
        joblib.dump(scaler, 'feature_scaler.pkl')
        joblib.dump(sift_vocabulary, 'sift_vocabulary.pkl') # Changed back to sift_vocabulary
        joblib.dump(le, 'label_encoder.pkl')
        joblib.dump(lda, 'lda_model.pkl')
        print("Model, scaler, vocabulary, LDA, and label encoder saved.")
    except Exception as e:
        print(f"Error saving artifacts: {e}")

    main_end_time = time.time()
    print(f"\nTotal execution time: {(main_end_time - main_start_time)/60:.2f} minutes") 