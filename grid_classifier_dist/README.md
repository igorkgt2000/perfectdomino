# 5x5 Grid Classifier GUI

This application classifies each cell of a 5x5 grid image using a pre-trained SVM model.

## Setup

1.  **Ensure Python is installed.** (Python 3.7+ recommended)
2.  **Install dependencies:** Open a terminal or command prompt in this directory (`grid_classifier_dist`) and run:
    ```bash
    pip install -r requirements.txt
    ```

## Running the Application

1.  Navigate to this directory (`grid_classifier_dist`) in your terminal.
2.  Run the script:
    ```bash
    python grid_classifier_gui.py
    ```
3.  Click the "Load 5x5 Grid Image" button and select your grid image file.
4.  The application will display the predictions for each cell.

## Required Files

Make sure the following files are present in the same directory as `grid_classifier_gui.py`:

*   `THE model version 1.pkl`
*   `feature_scaler.pkl`
*   `sift_vocabulary.pkl`
*   `lda_model.pkl`
*   `label_encoder.pkl`
*   `requirements.txt` 