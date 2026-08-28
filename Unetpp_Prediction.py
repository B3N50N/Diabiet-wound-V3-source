import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import json

import sys
# Fix Windows encoding issues
if sys.platform == "win32":
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# ======================== GPU Configuration ============================
CORRECT_CUDA_PATH = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2"
CORRECT_CUDNN_BIN_PATH = os.path.join(CORRECT_CUDA_PATH, "bin")

os.environ['CUDA_PATH'] = CORRECT_CUDA_PATH
os.environ['PATH'] = CORRECT_CUDNN_BIN_PATH + os.pathsep + os.environ['PATH']

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ Successfully detected {len(gpus)} GPU device(s)")
    except RuntimeError as e:
        print(f"⚠️ GPU configuration failed: {e}")

# ======================== Model Configuration ============================
MODEL_CONFIG = {
    'model_path': r"D:\Diabiet\Multi-label Experiment 2/V2/UnetPP3\both_2ch_original_augmented_unetpp\best_model_weights.keras",
    'output_channels': 2,  # Number of output channels for the model
    'threshold': 0.3  # Sigmoid threshold
}

# """
# Usage Instructions:
# - output_channels = 1: Single class binary prediction (only one output folder)
# - output_channels = 2: Multi-label prediction (each channel judged independently, two output folders)

# Model path examples:
# - Single-label wound bed: D:\Diabiet\Single-label experiment 2\UnetPP\wound_bed_1ch_original_augmented_unetpp\best_model_weights.keras
# - Single-label granulation: D:\Diabiet\Single-label experiment 2\UnetPP\granulation_1ch_original_augmented_unetpp\best_model_weights.keras
# - Multi-label: D:\Diabiet\Multi-label Experiment 2\UnetPP\both_2ch_original_augmented_unetpp\best_model_weights.keras
# """

# Class name definitions (corresponding to channel indices)
# Single-label - Wound bed
# CLASS_NAMES = {
#     0: 'wound_bed'
# }

# Single-label - Granulation tissue
# CLASS_NAMES = {
#     0: 'granulation'
# }

# Multi-label
CLASS_NAMES = {
    0: 'wound_bed',      # Channel 0: Wound bed
    1: 'granulation'     # Channel 1: Granulation tissue
}

print(f"\n{'='*60}")
print(f"UNet++ Model Prediction Configuration:")
print(f"  Model Path: {MODEL_CONFIG['model_path']}")
print(f"  Output Channels: {MODEL_CONFIG['output_channels']}")
print(f"  Prediction Threshold: {MODEL_CONFIG['threshold']}")
print(f"{'='*60}\n")

# ======================== Compatibility Model Loader ============================
def load_model_compat(model_path, custom_objects=None, compile=False):
    """Load model supporting legacy H5 weights with .keras extensions in Keras 3."""
    import shutil
    is_h5 = False
    try:
        with open(model_path, 'rb') as f:
            header = f.read(4)
            if header == b'\x89HDF':
                is_h5 = True
    except Exception as e:
        print(f"⚠️ Warning reading file header: {e}")
        
    if is_h5 and model_path.lower().endswith('.keras'):
        print("💡 Detected HDF5 model format with .keras extension. Creating temporary .h5 copy for compatibility...")
        temp_dir = os.path.dirname(model_path)
        temp_h5_path = os.path.join(temp_dir, f"temp_compat_{os.path.basename(model_path)}.h5")
        try:
            shutil.copy(model_path, temp_h5_path)
            model = keras.models.load_model(temp_h5_path, custom_objects=custom_objects, compile=compile)
            return model
        finally:
            if os.path.exists(temp_h5_path):
                try:
                    os.remove(temp_h5_path)
                except Exception as e:
                    print(f"⚠️ Warning cleaning up temp compat file: {e}")
    else:
        return keras.models.load_model(model_path, custom_objects=custom_objects, compile=compile)

# ======================== Load Model ============================
model_path = MODEL_CONFIG['model_path']

if not os.path.exists(model_path):
    print(f"❌ Error: Cannot find model file '{model_path}'")
    raise FileNotFoundError(f"Model file '{model_path}' does not exist")

try:
    model = load_model_compat(model_path, compile=False)
    print(f"✅ Successfully loaded model: {model_path}")
except Exception as e:
    print(f"❌ Error loading model: {str(e)}")
    raise

# ======================== Check Model Structure ============================
# Check if it's a deep supervision model
is_deep_supervision = isinstance(model.output, list) and len(model.output) > 1

if is_deep_supervision:
    print(f"⚠️ Deep supervision model detected, total {len(model.output)} outputs")
    print(f"Will use the last output (output4) for prediction")
    # Deep supervision model: use the shape of the last output
    output_shape = model.output[-1].shape
else:
    print(f"✅ Standard model (single output)")
    output_shape = model.output.shape

# Check model input size
if isinstance(model.input, list):
    input_size = (model.input[0].shape[2], model.input[0].shape[1])
else:
    input_size = (model.input.shape[2], model.input.shape[1])

print(f"Model Input Size: {input_size}")
print(f"Model Output Shape: {output_shape}")

# Auto-detect model type
detected_channels = output_shape[-1]
print(f"Detected Model Output Channels: {detected_channels}")

if MODEL_CONFIG['output_channels'] != detected_channels:
    print(f"⚠️ Warning: Configured channels ({MODEL_CONFIG['output_channels']}) does not match actual model output ({detected_channels})")
    print(f"Using actual model output channels: {detected_channels}")
    MODEL_CONFIG['output_channels'] = detected_channels

# ======================== Prediction Functions ============================
def predict_single_channel(model, img_array_preprocessed, input_size, threshold=0.5, is_deep_supervision=False):
    """
    Single channel model prediction (supports deep supervision)
    Returns binary mask (0-255)
    
    Args:
        model: Loaded model
        img_array_preprocessed: Preprocessed image array
        input_size: Input size
        threshold: Sigmoid threshold
        is_deep_supervision: Whether it's a deep supervision model
    
    Returns:
        binary_mask: Binary mask (0-255)
    """
    prediction_raw = model.predict(np.expand_dims(img_array_preprocessed, axis=0), verbose=0)
    
    # Handle deep supervision model (multiple outputs)
    if is_deep_supervision or isinstance(prediction_raw, list):
        # Use the last output (output4)
        prediction = prediction_raw[-1][0, :, :, 0]
    else:
        prediction = prediction_raw[0, :, :, 0]

    # Convert to binary image (0-255)
    binary_mask = (prediction > threshold).astype(np.uint8) * 255
    return binary_mask


def predict_multi_label(model, img_array_preprocessed, input_size, threshold=0.5, is_deep_supervision=False):
    """
    Multi-label model prediction (supports deep supervision)
    Each channel is judged independently, no argmax used
    Returns dictionary of binary masks for each class
    
    Args:
        model: Loaded model
        img_array_preprocessed: Preprocessed image array
        input_size: Input size
        threshold: Sigmoid threshold
        is_deep_supervision: Whether it's a deep supervision model
    
    Returns:
        binary_masks: Dictionary {class_name: binary_mask}
    """
    prediction_raw = model.predict(np.expand_dims(img_array_preprocessed, axis=0), verbose=0)
    
    # Handle deep supervision model (multiple outputs)
    if is_deep_supervision or isinstance(prediction_raw, list):
        # Use the last output (output4)
        prediction = prediction_raw[-1][0]  # Shape: (H, W, num_channels)
    else:
        prediction = prediction_raw[0]

    # Create independent binary mask for each channel
    binary_masks = {}
    for channel_id, class_name in CLASS_NAMES.items():
        if channel_id < prediction.shape[-1]:
            # Apply threshold independently for each channel (sigmoid output)
            channel_prediction = prediction[:, :, channel_id]
            binary_mask = (channel_prediction > threshold).astype(np.uint8) * 255
            binary_masks[class_name] = binary_mask
        else:
            print(f"⚠️ Warning: Channel {channel_id} ({class_name}) exceeds model output range")

    return binary_masks


# ======================== Prediction and Save Functions ============================
def predict_and_save(model, test_data_path, base_output_path, output_channels, threshold=0.5, is_deep_supervision=False):
    """
    Predict on test set and save results

    Args:
        model: Loaded model
        test_data_path: Path to test images
        base_output_path: Base output path
        output_channels: Number of output channels (1 or 2+)
        threshold: Sigmoid threshold
        is_deep_supervision: Whether it's a deep supervision model
    """
    # Create output directories
    if output_channels == 1:
        # Single channel: only one output folder
        output_dirs = {
            'single': base_output_path
        }
        os.makedirs(output_dirs['single'], exist_ok=True)
        print(f"Output Directory: {output_dirs['single']}")
    else:
        # Multi-label: create folder for each class
        output_dirs = {}
        for channel_id, class_name in CLASS_NAMES.items():
            if channel_id < output_channels:
                class_dir = os.path.join(base_output_path, class_name)
                output_dirs[class_name] = class_dir
                os.makedirs(class_dir, exist_ok=True)
                print(f"{class_name} (Channel {channel_id}) Output Directory: {class_dir}")

    # Read test images
    if not os.path.exists(test_data_path):
        print(f"❌ Error: Test data path does not exist '{test_data_path}'")
        return

    test_image_paths = [os.path.join(test_data_path, file)
                       for file in os.listdir(test_data_path)
                       if file.lower().endswith(('.png', '.jpeg', '.jpg', '.bmp', '.tif'))]

    if not test_image_paths:
        print(f"❌ Error: No images found in '{test_data_path}'")
        return

    print(f"\nStarting to process {len(test_image_paths)} test images...")
    print("-" * 60)

    success_count = 0
    fail_count = 0

    for i, image_path in enumerate(test_image_paths):
        try:
            file_name = os.path.splitext(os.path.basename(image_path))[0]
            print(f"Processing [{i+1}/{len(test_image_paths)}]: {file_name}", end=" ... ")

            # Load image
            img = load_img(image_path)

            # Handle image orientation (EXIF)
            try:
                exif = img._getexif()
                orientation = exif.get(0x0112, 1) if exif else 1
            except AttributeError:
                orientation = 1

            if orientation == 3:
                img = img.rotate(180, expand=True)
            elif orientation == 6:
                img = img.rotate(270, expand=True)
            elif orientation == 8:
                img = img.rotate(90, expand=True)

            original_size = img.size

            # Resize and preprocess
            img = img.resize(input_size)
            img_array = img_to_array(img)
            img_array_preprocessed = preprocess_input(img_array)

            # Predict based on number of channels
            if output_channels == 1:
                # Single channel prediction
                binary_mask = predict_single_channel(
                    model, 
                    img_array_preprocessed, 
                    input_size, 
                    threshold,
                    is_deep_supervision
                )

                # Resize back to original size
                binary_mask_resized = cv2.resize(binary_mask, original_size, interpolation=cv2.INTER_NEAREST)

                # Save
                output_path = os.path.join(output_dirs['single'], f"{file_name}_prediction.png")
                cv2.imwrite(output_path, binary_mask_resized)

            else:
                # Multi-label prediction (each channel judged independently)
                binary_masks = predict_multi_label(
                    model, 
                    img_array_preprocessed, 
                    input_size, 
                    threshold,
                    is_deep_supervision
                )

                # Save results for each class
                for class_name, binary_mask in binary_masks.items():
                    # Resize back to original size
                    binary_mask_resized = cv2.resize(binary_mask, original_size, interpolation=cv2.INTER_NEAREST)

                    # Save
                    output_path = os.path.join(output_dirs[class_name], f"{file_name}_{class_name}.png")
                    cv2.imwrite(output_path, binary_mask_resized)

            print("✅ Done")
            success_count += 1

        except Exception as e:
            print(f"❌ Error: {str(e)}")
            fail_count += 1
            continue

    # Statistics summary
    print("-" * 60)
    print(f"\nPrediction Complete:")
    print(f"  Success: {success_count} images")
    print(f"  Failed: {fail_count} images")

    # Save statistics information
    stats = {
        'model_type': 'UNet++',
        'model_path': model_path,
        'output_channels': output_channels,
        'threshold': threshold,
        'prediction_mode': 'multi_label' if output_channels > 1 else 'single_channel',
        'deep_supervision': is_deep_supervision,
        'total_images': len(test_image_paths),
        'success': success_count,
        'failed': fail_count,
        'input_size': input_size,
        'class_mapping': CLASS_NAMES
    }

    stats_path = os.path.join(base_output_path, 'prediction_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\nStatistics saved to: {stats_path}")


# ======================== Execute Prediction ============================
# Test data path
# test_data_path = r"D:\Diabiet\test_set\original"
test_data_path = r"D:\Diabiet\Red object sprinkled_test\images"

model_dir = os.path.dirname(model_path)
# base_output_path = os.path.join(model_dir, "predictions")
base_output_path = os.path.join(model_dir, "predictions_Red object sprinkled_test")

print(f"\n{'='*60}")
print(f"Starting UNet++ Prediction")
print(f"{'='*60}")
print(f"Test Data: {test_data_path}")
print(f"Output Path: {base_output_path}")
print(f"Prediction Mode: {'Multi-Label' if MODEL_CONFIG['output_channels'] > 1 else 'Single Channel'}")
print(f"Deep Supervision: {'Yes' if is_deep_supervision else 'No'}")
print(f"{'='*60}\n")

# Execute prediction
predict_and_save(
    model,
    test_data_path,
    base_output_path,
    MODEL_CONFIG['output_channels'],
    MODEL_CONFIG['threshold'],
    is_deep_supervision
)

print(f"\n{'='*60}")
print(f"🎉 UNet++ Prediction Complete!")
print(f"{'='*60}")
print(f"\nOutput Location: {base_output_path}")

if MODEL_CONFIG['output_channels'] == 1:
    print(f"  - Predictions: {base_output_path}/*_prediction.png")
else:
    for channel_id, class_name in CLASS_NAMES.items():
        if channel_id < MODEL_CONFIG['output_channels']:
            print(f"  - {class_name} (Channel {channel_id}): {os.path.join(base_output_path, class_name)}/*_{class_name}.png")

print(f"\n💡 Tips:")
print(f"  - Model Architecture: UNet++")
print(f"  - Deep Supervision: {'Enabled (using output4)' if is_deep_supervision else 'Disabled'}")
print(f"  - All outputs are binary images (0 or 255)")
print(f"  - Prediction Threshold: {MODEL_CONFIG['threshold']}")
print(f"  - Image sizes have been resized back to original dimensions")
print(f"  - Statistics saved in prediction_stats.json")