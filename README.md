# KetoBreath: Pneumonia Detection from Chest X-rays

A convolutional neural network (CNN) that classifies chest X-ray images as **Normal** or **Pneumonia**. Built with TensorFlow/Keras in a single Jupyter notebook.

**Credit:** this notebook is based on [sanghvirajit/Medical-Image-Classification-using-CNN](https://github.com/sanghvirajit/Medical-Image-Classification-using-CNN) (GitHub user sanghvirajit), which reports the same results (96.68% training and 93.10% test accuracy).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OMAR223344555/KetoBreath/blob/main/Medical_Image_Classification.ipynb)

> Educational project. Not a medical device and not for clinical use.

## What it does
- Loads a labelled chest X-ray dataset (train / validation / test folders, two classes)
- Augments the training images (shear, zoom, horizontal flip) and rescales to 150x150
- Trains a CNN with separable convolution blocks, batch normalization and dropout
- Uses learning-rate reduction and checkpointing during training
- Evaluates on the test set with a confusion matrix, accuracy, precision, recall and F1, and shows sample predictions

## Results
Test set (624 images):

| Metric | Value |
|---|---|
| Accuracy | 93.1% |
| Precision | 91.8% |
| Recall | 97.7% |
| F1-score | 94.7 |
| Training accuracy | 96.7% |

Confusion matrix: 200 true normal, 34 false pneumonia, 9 missed pneumonia, 381 true pneumonia.

## How to run
1. Open the notebook in Google Colab with the badge above, or locally with Jupyter.
2. Get a chest X-ray pneumonia dataset (chest X-rays of pediatric patients from Guangzhou Women and Children's Medical Center, as described in the credited repo; the notebook expects the common "Chest X-Ray Images (Pneumonia)" layout with 5,216 train, 16 validation and 624 test images) and place it in a `chest_xray/` folder next to the notebook, with `train/`, `val/` and `test/` subfolders, each holding `NORMAL/` and `PNEUMONIA/`. The data is not included in this repo.
3. Install the requirements: `pip install tensorflow numpy pandas opencv-python matplotlib scikit-learn`
4. Run all cells. Training for 10 epochs takes about 20 minutes on a free Colab CPU/GPU session.

## Tech
Python, TensorFlow/Keras, OpenCV, NumPy, pandas, scikit-learn, Matplotlib.

## Author
Adapted and run by Omar Mohamed - [github.com/OMAR223344555](https://github.com/OMAR223344555)
