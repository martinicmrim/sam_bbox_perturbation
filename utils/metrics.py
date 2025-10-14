
import torch 
import numpy as np

def dice_metric_numpy_no_batch(pred, target, smooth=1.0, epsilon=1e-7):
    """
    Calculates the Dice coefficient for single 2D images using NumPy arrays.

    Args:
        pred (np.ndarray): Prediction mask of shape (Height, Width, Class).
                           Values should ideally be in the range [0, 1] or can be probabilities.
        target (np.ndarray): Ground truth mask of shape (Height, Width, Class).
                             Values should be binary (0 or 1).
        smooth (float): Smoothing factor to avoid division by zero.
        epsilon (float): Small value to prevent potential division by zero.

    Returns:
        np.ndarray: Dice coefficients for each class, shape (Class,).
    """
    # Ensure both arrays have the same shape
    assert pred.shape == target.shape, "Prediction and target shapes must match."

    if np.max(pred) > 1: 
        pred = pred / 255
    
    if np.max(target) > 1:
        target = target / 255

    # Flatten the height and width dimensions for each class
    pred_flat = pred.reshape((-1, pred.shape[2]))  # (H*W, Class)
    target_flat = target.reshape((-1, target.shape[2])) # (H*W, Class)

    # Calculate intersection, sum of predictions, and sum of targets for each class
    intersection = np.sum(pred_flat * target_flat, axis=0)  # (Class,)
    pred_sum = np.sum(pred_flat, axis=0)                  # (Class,)
    target_sum = np.sum(target_flat, axis=0)                # (Class,)

    # Calculate Dice coefficient
    dice = (2. * intersection + smooth) / (pred_sum + target_sum + smooth + epsilon)
    return dice
