import os
import cv2
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input
import json

import sys
# Fix Windows encoding issue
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

# ======================== Configuration ============================
EVAL_CONFIG = {
    'model_path': r"D:\Diabiet\Single-label experiment 2\V2/Deeplabv3\granulation_1ch_original_augmented\best_model_weights.keras",
    'output_channels': 1,  # Model output channels
    'threshold': 0.3,  # Sigmoid threshold
    'test_data_path': r"D:\Diabiet\test_set\images",
    'test_label_paths': {
        'wound_bed': r"D:\Diabiet\test_set\woundbed",
        'granulation': r"D:\Diabiet\test_set\granulation"
    }
}

"""
Model path examples:
- Single-label wound bed: D:\Diabiet\Single-label experiment 2\Deeplabv3\wound_bed_1ch_original_augmented\best_model_weights.keras
- Single-label granulation: D:\Diabiet\Single-label experiment 2\Deeplabv3\granulation_1ch_original_augmented\best_model_weights.keras
- Multi-label: D:\Diabiet\Multi-label Experiment 2\Deeplabv3\both_2ch_original_augmented\best_model_weights.keras
"""

# Class names (corresponding to channel indices)
# Single-label - Wound bed
# CLASS_NAMES = {
#     0: 'wound_bed'
# }

# Single-label - Granulation tissue
CLASS_NAMES = {
    0: 'granulation'
}

# Multi-label
# CLASS_NAMES = {
#     0: 'wound_bed',      # Channel 0: Wound bed
#     1: 'granulation'     # Channel 1: Granulation tissue
# }


print(f"\n{'='*60}")
print(f"DeepLabV3 Evaluation Configuration:")
print(f"  Model: {EVAL_CONFIG['model_path']}")
print(f"  Output channels: {EVAL_CONFIG['output_channels']}")
print(f"  Prediction threshold: {EVAL_CONFIG['threshold']}")
print(f"{'='*60}\n")

# ======================== Evaluation Metrics Calculation ============================
def calculate_metrics(y_true, y_pred, threshold=0.5):
    """Calculate segmentation evaluation metrics"""
    y_pred_binary = (y_pred > threshold).astype(np.uint8)
    y_true_binary = (y_true > threshold).astype(np.uint8)

    intersection = np.logical_and(y_true_binary, y_pred_binary)
    union = np.logical_or(y_true_binary, y_pred_binary)

    tp = np.sum(intersection)
    fp = np.sum(y_pred_binary) - tp
    fn = np.sum(y_true_binary) - tp

    iou = tp / np.sum(union) if np.sum(union) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    # Dice coefficient (equivalent to F1 for binary)
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0

    return {
        'IOU': float(iou),
        'Dice': float(dice),
        'F1': float(f1),
        'Precision': float(precision),
        'Recall': float(recall)
    }

# ======================== Model Complexity Calculation ============================
def get_model_complexity(model):
    """Calculate model Parameters and FLOPs"""
    total_params = model.count_params() / 1e6

    if isinstance(model.input, list):
        input_shape = model.input[0].shape
    else:
        input_shape = model.input.shape

    H, W = input_shape[1:3]

    flops = 0
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            filters = layer.filters
            kernel_size = layer.kernel_size
            strides = layer.strides

            # Handle dilated convolution (ASPP module in DeepLabV3)
            dilation_rate = getattr(layer, 'dilation_rate', (1, 1))

            out_h = H // strides[0]
            out_w = W // strides[1]
            H, W = out_h, out_w

            if isinstance(layer.input, list):
                in_channels = layer.input[0].shape[-1]
            else:
                try:
                    in_channels = layer.input.shape[-1]
                except AttributeError:
                    in_channels = layer.weights[0].shape[-2] if layer.weights else 0

            if in_channels is not None and in_channels > 0:
                flops += 2 * out_h * out_w * (in_channels * kernel_size[0] * kernel_size[1]) * filters

        elif isinstance(layer, tf.keras.layers.UpSampling2D):
            scale = layer.size
            H *= scale[0]
            W *= scale[1]

        elif isinstance(layer, tf.keras.layers.MaxPooling2D):
            pool_size = layer.pool_size
            H = H // pool_size[0]
            W = W // pool_size[1]

        elif isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            # GlobalAveragePooling2D outputs (batch, channels)
            pass

    flops = flops / 1e9

    return total_params, flops

# ======================== Label Loading Function ============================
def find_label_file(base_name, label_dir):
    """Find corresponding label file"""
    if not os.path.exists(label_dir):
        return None

    label_candidates = [
        f"{base_name}_GT.png",
        f"{base_name}_gt.png",
        f"{base_name}_label.png",
        f"{base_name}.png"
    ]

    for candidate in label_candidates:
        temp_path = os.path.join(label_dir, candidate)
        if os.path.exists(temp_path):
            return temp_path

    return None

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

# ======================== Load DeepLabV3 Model ============================
def load_deeplabv3_model(model_path):
    """
    Load DeepLabV3 model
    Handles potential loading issues
    """
    print("Loading DeepLabV3 model...")

    try:
        model = load_model_compat(model_path, compile=False)
        print(f"✅ Model loaded successfully (compile=False)")
        return model
    except Exception as e:
        print(f"❌ Failed to load model: {str(e)}")
        raise

# ======================== Main Evaluation Function ============================
def evaluate_model(model_path, test_data_path, test_label_paths, output_channels, threshold=0.5):
    """Evaluate DeepLabV3 model performance"""

    # Load model
    model = load_deeplabv3_model(model_path)

    # Get input size
    if isinstance(model.input, list):
        input_size = (model.input[0].shape[2], model.input[0].shape[1])
    else:
        input_size = (model.input.shape[2], model.input.shape[1])

    print(f"Model input size: {input_size}")

    # Get output shape
    if isinstance(model.output, list):
        output_shape = model.output[0].shape
    else:
        output_shape = model.output.shape

    detected_channels = output_shape[-1]
    print(f"Model output channels: {detected_channels}")

    # Calculate model complexity
    try:
        params_m, flops_g = get_model_complexity(model)
        print(f"\nModel Complexity:")
        print(f"  Parameters(M): {params_m:.2f}")
        print(f"  FLOPs(G): {flops_g:.2f}")
    except Exception as e:
        print(f"Error calculating model complexity: {str(e)}")
        params_m = model.count_params() / 1e6
        flops_g = 0
        print(f"  Can only calculate parameters: {params_m:.2f}M")

    # Measure inference time
    print("\nMeasuring inference time...")
    dummy_input = np.random.random((1, input_size[1], input_size[0], 3)).astype(np.float32)

    # Warm-up
    for _ in range(10):
        _ = model.predict(dummy_input, verbose=0)

    # Measurement
    times = []
    for _ in range(100):
        start_time = time.time()
        _ = model.predict(dummy_input, verbose=0)
        times.append((time.time() - start_time) * 1000)

    inf_time = np.mean(times)
    inf_time_std = np.std(times)
    print(f"  Average inference time(ms): {inf_time:.2f} ± {inf_time_std:.2f}")

    # Read test images
    test_images = [f for f in os.listdir(test_data_path)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    print(f"\nFound {len(test_images)} test images")

    # Determine evaluation method based on channel count
    if output_channels == 1:
        results = evaluate_single_channel(
            model, test_images, test_data_path,
            test_label_paths, input_size, threshold
        )
    else:
        results = evaluate_multi_label(
            model, test_images, test_data_path,
            test_label_paths, input_size, threshold
        )

    # Save results
    save_results(results, model_path, params_m, flops_g, inf_time, output_channels, threshold)

    return results, model

# ======================== Single Channel Evaluation ============================
def evaluate_single_channel(model, test_images, test_data_path, test_label_paths, input_size, threshold):
    """Evaluate single channel model"""
    print("\n" + "="*60)
    print("Single Channel DeepLabV3 Model Evaluation")
    print("="*60)

    # Determine which label directory to use
    label_dir = None
    label_class = None
    for name, path in test_label_paths.items():
        if os.path.exists(path):
            label_dir = path
            label_class = name
            print(f"Using label directory: {name} ({path})")
            break

    if label_dir is None:
        print("❌ No available label directory found")
        return None

    metrics_sum = {'IOU': 0, 'Dice': 0, 'F1': 0, 'Precision': 0, 'Recall': 0}
    individual_results = []
    total_images = 0

    for img_name in test_images:
        try:
            base_name = os.path.splitext(img_name)[0]

            # Find label
            label_path = find_label_file(base_name, label_dir)
            if label_path is None:
                print(f"⚠️ Label not found for {img_name}")
                continue

            # Read image
            img_path = os.path.join(test_data_path, img_name)
            img = load_img(img_path, target_size=(input_size[1], input_size[0]))
            img = img_to_array(img)
            img = preprocess_input(img)

            # Read label
            label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            label = cv2.resize(label, input_size, interpolation=cv2.INTER_NEAREST)
            label = (label > 127).astype(np.uint8)

            # Predict
            start_time = time.time()
            pred = model.predict(np.expand_dims(img, axis=0), verbose=0)[0, :, :, 0]
            inference_time = (time.time() - start_time) * 1000

            # Calculate metrics
            metrics = calculate_metrics(label, pred, threshold)
            for key in metrics_sum:
                metrics_sum[key] += metrics[key]
            total_images += 1

            individual_results.append({
                'image_name': img_name,
                'inference_time': inference_time,
                **metrics
            })

            print(f"✅ {img_name}: IOU={metrics['IOU']:.4f}, Dice={metrics['Dice']:.4f}")

        except Exception as e:
            print(f"❌ Error processing {img_name}: {str(e)}")
            continue

    # Calculate average
    avg_metrics = {k: v/total_images for k, v in metrics_sum.items()} if total_images > 0 else {}

    # Print average results
    print("\n" + "-"*40)
    print("Average Evaluation Results:")
    for metric, value in avg_metrics.items():
        print(f"  {metric}: {value:.4f}")

    return {
        'type': 'single_channel',
        'model_type': 'DeepLabV3',
        'label_class': label_class,
        'total_images': total_images,
        'avg_metrics': avg_metrics,
        'individual_results': individual_results
    }

# ======================== Multi-Label Evaluation ============================
def evaluate_multi_label(model, test_images, test_data_path, test_label_paths, input_size, threshold):
    """
    Evaluate multi-label DeepLabV3 model
    Each channel is evaluated independently
    """
    print("\n" + "="*60)
    print("Multi-Label DeepLabV3 Model Evaluation - Each Channel Evaluated Independently")
    print("="*60)

    results_by_class = {}

    # Evaluate each channel (class)
    for channel_id, class_name in CLASS_NAMES.items():
        print(f"\n--- Evaluating Channel {channel_id}: {class_name} ---")

        # Get corresponding label directory
        label_dir = test_label_paths.get(class_name)
        if label_dir is None or not os.path.exists(label_dir):
            print(f"⚠️ Label directory for {class_name} not found, skipping")
            continue

        print(f"Label directory: {label_dir}")

        metrics_sum = {'IOU': 0, 'Dice': 0, 'F1': 0, 'Precision': 0, 'Recall': 0}
        individual_results = []
        total_images = 0

        for img_name in test_images:
            try:
                base_name = os.path.splitext(img_name)[0]

                # Find label
                label_path = find_label_file(base_name, label_dir)
                if label_path is None:
                    continue

                # Read image
                img_path = os.path.join(test_data_path, img_name)
                img = load_img(img_path, target_size=(input_size[1], input_size[0]))
                img = img_to_array(img)
                img = preprocess_input(img)

                # Read label
                label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
                label = cv2.resize(label, input_size, interpolation=cv2.INTER_NEAREST)
                label = (label > 127).astype(np.uint8)

                # Predict
                start_time = time.time()
                pred_full = model.predict(np.expand_dims(img, axis=0), verbose=0)[0]
                inference_time = (time.time() - start_time) * 1000

                # Extract prediction for this channel
                if channel_id < pred_full.shape[-1]:
                    pred_channel = pred_full[:, :, channel_id]
                else:
                    print(f"⚠️ Channel {channel_id} out of range, skipping")
                    continue

                # Calculate metrics
                metrics = calculate_metrics(label, pred_channel, threshold)
                for key in metrics_sum:
                    metrics_sum[key] += metrics[key]
                total_images += 1

                individual_results.append({
                    'image_name': img_name,
                    'inference_time': inference_time,
                    **metrics
                })

                print(f"✅ {img_name}: IOU={metrics['IOU']:.4f}, Dice={metrics['Dice']:.4f}")

            except Exception as e:
                print(f"❌ Error processing {img_name}: {str(e)}")
                continue

        # Calculate average
        avg_metrics = {k: v/total_images for k, v in metrics_sum.items()} if total_images > 0 else {}

        results_by_class[class_name] = {
            'channel_id': channel_id,
            'total_images': total_images,
            'avg_metrics': avg_metrics,
            'individual_results': individual_results
        }

        print(f"\n{class_name} (Channel {channel_id}) Average Results:")
        for metric, value in avg_metrics.items():
            print(f"  {metric}: {value:.4f}")

    return {
        'type': 'multi_label',
        'model_type': 'DeepLabV3',
        'results_by_class': results_by_class
    }

# ======================== Save Results ============================
def save_results(results, model_path, params_m, flops_g, inf_time, output_channels, threshold):
    """Save evaluation results"""

    model_dir = os.path.dirname(model_path)
    output_dir = os.path.join(model_dir, "evaluation")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nSaving results to: {output_dir}")

    if results['type'] == 'single_channel':
        save_single_channel_results(results, output_dir, params_m, flops_g, inf_time, threshold)
    else:
        save_multi_label_results(results, output_dir, params_m, flops_g, inf_time, threshold)

def save_single_channel_results(results, output_dir, params_m, flops_g, inf_time, threshold):
    """Save single channel results"""

    # TXT format
    txt_path = os.path.join(output_dir, "evaluation_results.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("========= DeepLabV3 Single Channel Model Evaluation Results =========\n")
        f.write(f"Model Architecture: DeepLabV3\n")
        f.write(f"Backbone: ResNet50\n")
        f.write(f"Evaluation Class: {results.get('label_class', 'unknown')}\n")
        f.write(f"Total Images: {results['total_images']}\n")
        f.write(f"Parameters(M): {params_m:.2f}\n")
        f.write(f"FLOPs(G): {flops_g:.2f}\n")
        f.write(f"Inference Time(ms): {inf_time:.2f}\n")
        f.write(f"Threshold: {threshold}\n\n")

        f.write("Average Metrics:\n")
        for metric, value in results['avg_metrics'].items():
            f.write(f"  {metric}: {value:.4f}\n")

        f.write("\n========= Individual Image Results =========\n")
        for result in results['individual_results']:
            f.write(f"\n{result['image_name']}:\n")
            f.write(f"  Inference Time(ms): {result['inference_time']:.2f}\n")
            f.write(f"  IOU: {result['IOU']:.4f}\n")
            f.write(f"  Dice: {result['Dice']:.4f}\n")
            f.write(f"  F1: {result['F1']:.4f}\n")
            f.write(f"  Precision: {result['Precision']:.4f}\n")
            f.write(f"  Recall: {result['Recall']:.4f}\n")

    # CSV format
    csv_path = os.path.join(output_dir, "individual_results.csv")
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("image_name,inference_time,IOU,Dice,F1,Precision,Recall\n")
        for result in results['individual_results']:
            f.write(f"{result['image_name']},{result['inference_time']:.2f},")
            f.write(f"{result['IOU']:.4f},{result['Dice']:.4f},{result['F1']:.4f},")
            f.write(f"{result['Precision']:.4f},{result['Recall']:.4f}\n")

    # JSON format
    json_path = os.path.join(output_dir, "evaluation_summary.json")
    summary = {
        'model_type': 'DeepLabV3',
        'backbone': 'ResNet50',
        'evaluation_mode': 'single_channel',
        'label_class': results.get('label_class', 'unknown'),
        'threshold': threshold,
        'model_complexity': {
            'parameters_m': params_m,
            'flops_g': flops_g,
            'inference_time_ms': inf_time
        },
        'total_images': results['total_images'],
        'avg_metrics': results['avg_metrics']
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"  ✅ TXT: {txt_path}")
    print(f"  ✅ CSV: {csv_path}")
    print(f"  ✅ JSON: {json_path}")

def save_multi_label_results(results, output_dir, params_m, flops_g, inf_time, threshold):
    """Save multi-label results"""

    # Save results for each class
    for class_name, class_results in results['results_by_class'].items():
        class_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)

        channel_id = class_results['channel_id']

        # TXT format
        txt_path = os.path.join(class_dir, f"evaluation_results_{class_name}.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"========= DeepLabV3 {class_name.upper()} (Channel {channel_id}) Evaluation Results =========\n")
            f.write(f"Model Architecture: DeepLabV3\n")
            f.write(f"Backbone: ResNet50\n")
            f.write(f"Evaluation Mode: Multi-Label\n")
            f.write(f"Prediction Method: Independent sigmoid + threshold\n")
            f.write(f"Total Images: {class_results['total_images']}\n")
            f.write(f"Parameters(M): {params_m:.2f}\n")
            f.write(f"FLOPs(G): {flops_g:.2f}\n")
            f.write(f"Inference Time(ms): {inf_time:.2f}\n")
            f.write(f"Threshold: {threshold}\n\n")

            f.write("Average Metrics:\n")
            for metric, value in class_results['avg_metrics'].items():
                f.write(f"  {metric}: {value:.4f}\n")

            f.write("\n========= Individual Image Results =========\n")
            for result in class_results['individual_results']:
                f.write(f"\n{result['image_name']}:\n")
                f.write(f"  Inference Time(ms): {result['inference_time']:.2f}\n")
                f.write(f"  IOU: {result['IOU']:.4f}\n")
                f.write(f"  Dice: {result['Dice']:.4f}\n")
                f.write(f"  F1: {result['F1']:.4f}\n")
                f.write(f"  Precision: {result['Precision']:.4f}\n")
                f.write(f"  Recall: {result['Recall']:.4f}\n")

        # CSV format
        csv_path = os.path.join(class_dir, f"individual_results_{class_name}.csv")
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("image_name,inference_time,IOU,Dice,F1,Precision,Recall\n")
            for result in class_results['individual_results']:
                f.write(f"{result['image_name']},{result['inference_time']:.2f},")
                f.write(f"{result['IOU']:.4f},{result['Dice']:.4f},{result['F1']:.4f},")
                f.write(f"{result['Precision']:.4f},{result['Recall']:.4f}\n")

        print(f"  ✅ {class_name} (Channel {channel_id}) TXT: {txt_path}")
        print(f"  ✅ {class_name} (Channel {channel_id}) CSV: {csv_path}")

    # Save comprehensive JSON
    json_path = os.path.join(output_dir, "evaluation_summary.json")
    summary = {
        'model_type': 'DeepLabV3',
        'backbone': 'ResNet50',
        'evaluation_mode': 'multi_label',
        'prediction_method': 'independent_sigmoid_with_threshold',
        'threshold': threshold,
        'model_complexity': {
            'parameters_m': params_m,
            'flops_g': flops_g,
            'inference_time_ms': inf_time
        },
        'results_by_class': {}
    }

    for class_name, class_results in results['results_by_class'].items():
        summary['results_by_class'][class_name] = {
            'channel_id': class_results['channel_id'],
            'total_images': class_results['total_images'],
            'avg_metrics': class_results['avg_metrics']
        }

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"  ✅ JSON Summary: {json_path}")

# ======================== Run Evaluation ============================
if __name__ == "__main__":
    print(f"\n{'='*60}")
    print("🚀 Starting DeepLabV3 Model Evaluation")
    print(f"{'='*60}")

    results, model = evaluate_model(
        EVAL_CONFIG['model_path'],
        EVAL_CONFIG['test_data_path'],
        EVAL_CONFIG['test_label_paths'],
        EVAL_CONFIG['output_channels'],
        EVAL_CONFIG['threshold']
    )

    print(f"\n{'='*60}")
    print("🎉 DeepLabV3 Evaluation Completed!")
    print(f"{'='*60}")