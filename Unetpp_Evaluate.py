import os
import cv2
import time
import json
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input

if sys.platform == "win32":
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')
    os.environ['PYTHONIOENCODING'] = 'utf-8'


# ======================== Compatibility Model Loader ============================
def load_model_compat(model_path, custom_objects=None, compile=False):
    """Load a model saved as HDF5 even when it carries a .keras extension."""
    import shutil
    is_h5 = False
    try:
        with open(model_path, 'rb') as f:
            if f.read(4) == b'\x89HDF':
                is_h5 = True
    except Exception as e:
        print(f"[WARN] could not read file header: {e}")

    if is_h5 and model_path.lower().endswith('.keras'):
        print("[INFO] HDF5 payload with .keras extension; using a temporary .h5 copy")
        temp_h5 = os.path.join(os.path.dirname(model_path),
                               f"temp_compat_{os.path.basename(model_path)}.h5")
        try:
            shutil.copy(model_path, temp_h5)
            return keras.models.load_model(temp_h5, custom_objects=custom_objects,
                                           compile=compile)
        finally:
            if os.path.exists(temp_h5):
                try:
                    os.remove(temp_h5)
                except Exception as e:
                    print(f"[WARN] could not remove temp file: {e}")
    return keras.models.load_model(model_path, custom_objects=custom_objects,
                                   compile=compile)


# ======================== Model Complexity ============================
def get_model_complexity(model):
    """Parameters (M) and complexity, from each layer's ACTUAL output shape.

    Returns (params_M, flops_G), where FLOPs counts one multiply + one add
    per MAC (flops = 2 * macs).
    """
    total_params = model.count_params() / 1e6
    macs = 0

    def out_shape(layer):
        s = layer.output
        if isinstance(s, list):
            s = s[-1]                       # deep supervision: final head
        return [d for d in s.shape]

    def in_channels(layer):
        s = layer.input
        if isinstance(s, list):
            s = s[0]
        return s.shape[-1]

    for layer in model.layers:
        try:
            o = out_shape(layer)
        except Exception:
            continue

        if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
            kh, kw = layer.kernel_size
            macs += o[1] * o[2] * kh * kw * o[3]
        elif isinstance(layer, tf.keras.layers.Conv2D):
            kh, kw = layer.kernel_size
            macs += o[1] * o[2] * kh * kw * in_channels(layer) * o[3]
        elif isinstance(layer, tf.keras.layers.Dense):
            spatial = 1
            for d in o[1:-1]:
                spatial *= d
            macs += spatial * in_channels(layer) * o[-1]

    return total_params, 2 * macs / 1e9


# ======================== Metrics ============================
def calculate_metrics(y_true, y_pred, threshold=0.5):
    """Segmentation metrics for one image.

    Ground truth is binarised at 0.5; only the prediction uses `threshold`.
    """
    y_pred_binary = (y_pred > threshold).astype(np.uint8)
    y_true_binary = (y_true > 0.5).astype(np.uint8)

    tp = int(np.sum(np.logical_and(y_true_binary, y_pred_binary)))
    union = int(np.sum(np.logical_or(y_true_binary, y_pred_binary)))
    fp = int(np.sum(y_pred_binary)) - tp
    fn = int(np.sum(y_true_binary)) - tp

    iou = tp / union if union > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {'IOU': float(iou), 'F1': float(f1),
            'Precision': float(precision), 'Recall': float(recall)}


def find_label_file(base_name, label_dir):
    if not os.path.exists(label_dir):
        return None
    for candidate in (f"{base_name}_GT.png", f"{base_name}_gt.png",
                      f"{base_name}_label.png", f"{base_name}.png"):
        p = os.path.join(label_dir, candidate)
        if os.path.exists(p):
            return p
    return None


# ======================== Configuration ============================
EVAL_CONFIG = {
    'model_path': r"D:\Diabiet\Single-label experiment 2/V2/UnetPP3\wound_bed_1ch_original_augmented_unetpp\best_model_weights.keras",
    'output_channels': 1,
    'threshold': 0.3,
    'target_class': 'wound_bed',        # 'wound_bed' | 'granulation'
    'test_data_path': r"D:\Diabiet\test_set\images",
    'test_label_paths': {
        'wound_bed': r"D:\Diabiet\test_set\woundbed",
        'granulation': r"D:\Diabiet\test_set\granulation",
    },
}


# For multi-label models, set output_channels=2 and use both entries.
CLASS_NAMES_MULTI = {0: 'wound_bed', 1: 'granulation'}

print(f"\n{'='*60}")
print("UNet++ Evaluation Configuration:")
print(f"  Model: {EVAL_CONFIG['model_path']}")
print(f"  Output channels: {EVAL_CONFIG['output_channels']}")
print(f"  Threshold: {EVAL_CONFIG['threshold']}")
if EVAL_CONFIG['output_channels'] == 1:
    print(f"  Target class: {EVAL_CONFIG['target_class']}")
print(f"{'='*60}\n")


def _predict_final(model, img, is_ds):
    """Run the model and return the final head's output (handles deep supervision)."""
    raw = model.predict(np.expand_dims(img, axis=0), verbose=0)
    if is_ds or isinstance(raw, list):
        return raw[-1][0]
    return raw[0]


def _load_image(img_path, input_size):
    img = load_img(img_path, target_size=(input_size[1], input_size[0]))
    return preprocess_input(img_to_array(img))


def _load_label(label_path, input_size):
    label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
    if label is None:
        return None
    label = cv2.resize(label, input_size, interpolation=cv2.INTER_NEAREST)
    return (label > 127).astype(np.uint8)


def _evaluate_one_class(model, test_images, test_data_path, label_dir,
                        input_size, threshold, channel_id, is_ds):
    metrics_sum = {'IOU': 0.0, 'F1': 0.0, 'Precision': 0.0, 'Recall': 0.0}
    individual_results = []
    total_images = 0

    for img_name in test_images:
        try:
            base_name = os.path.splitext(img_name)[0]
            label_path = find_label_file(base_name, label_dir)
            if label_path is None:
                print(f"[SKIP] no label for {img_name}")
                continue
            label = _load_label(label_path, input_size)
            if label is None:
                print(f"[SKIP] unreadable label for {img_name}")
                continue

            img = _load_image(os.path.join(test_data_path, img_name), input_size)

            start = time.time()
            pred_full = _predict_final(model, img, is_ds)
            inference_time = (time.time() - start) * 1000

            if channel_id >= pred_full.shape[-1]:
                print(f"[SKIP] channel {channel_id} out of range")
                continue
            pred = pred_full[:, :, channel_id]

            metrics = calculate_metrics(label, pred, threshold)
            for k in metrics_sum:
                metrics_sum[k] += metrics[k]
            total_images += 1
            individual_results.append({'image_name': img_name,
                                       'inference_time': inference_time,
                                       **metrics})
            print(f"[OK] {img_name}: IOU={metrics['IOU']:.4f}")
        except Exception as e:
            print(f"[FAIL] {img_name}: {e}")
            continue

    avg = ({k: v / total_images for k, v in metrics_sum.items()}
           if total_images > 0 else {})
    return total_images, avg, individual_results


def evaluate_single_channel(model, test_images, test_data_path, test_label_paths,
                            input_size, threshold, target_class, is_ds):
    print("\n" + "=" * 60)
    print(f"UNet++ Single Channel Evaluation - class: {target_class}")
    if is_ds:
        print("(Deep Supervision - using final head)")
    print("=" * 60)

    label_dir = test_label_paths.get(target_class)
    if label_dir is None or not os.path.exists(label_dir):
        raise FileNotFoundError(
            f"label directory for '{target_class}' not found: {label_dir}")
    print(f"Label directory: {label_dir}")

    total, avg, individual = _evaluate_one_class(
        model, test_images, test_data_path, label_dir, input_size, threshold,
        channel_id=0, is_ds=is_ds)

    print(f"\n{target_class} average results:")
    for m, v in avg.items():
        print(f"  {m}: {v:.4f}")

    return {'type': 'single_channel', 'target_class': target_class,
            'total_images': total, 'avg_metrics': avg,
            'individual_results': individual}


def evaluate_multi_label(model, test_images, test_data_path, test_label_paths,
                         input_size, threshold, is_ds):
    print("\n" + "=" * 60)
    print("UNet++ Multi-Label Evaluation - each channel scored independently")
    if is_ds:
        print("(Deep Supervision - using final head)")
    print("=" * 60)

    results_by_class = {}
    for channel_id, class_name in CLASS_NAMES_MULTI.items():
        print(f"\n--- Channel {channel_id}: {class_name} ---")
        label_dir = test_label_paths.get(class_name)
        if label_dir is None or not os.path.exists(label_dir):
            print(f"[SKIP] no label directory for {class_name}")
            continue
        print(f"Label directory: {label_dir}")

        total, avg, individual = _evaluate_one_class(
            model, test_images, test_data_path, label_dir, input_size,
            threshold, channel_id, is_ds)

        results_by_class[class_name] = {'channel_id': channel_id,
                                        'total_images': total,
                                        'avg_metrics': avg,
                                        'individual_results': individual}
        print(f"\n{class_name} (channel {channel_id}) average results:")
        for m, v in avg.items():
            print(f"  {m}: {v:.4f}")

    return {'type': 'multi_label', 'results_by_class': results_by_class}


# ======================== Main ============================
def evaluate_model(model_path, test_data_path, test_label_paths, output_channels,
                   threshold=0.5, target_class=None):
    print("Loading model...")
    model = load_model_compat(model_path, compile=False)
    print("[OK] Model loaded")

    is_ds = isinstance(model.output, list) and len(model.output) > 1
    if is_ds:
        print(f"[INFO] deep supervision detected ({len(model.output)} outputs); "
              f"using the final head")
        output_shape = model.output[-1].shape
    else:
        output_shape = (model.output[-1].shape if isinstance(model.output, list)
                        else model.output.shape)

    inp = model.input[0] if isinstance(model.input, list) else model.input
    input_size = (inp.shape[2], inp.shape[1])
    detected_channels = output_shape[-1]

    print(f"Model input size: {input_size}")
    print(f"Model output channels: {detected_channels}")

    if output_channels != detected_channels:
        print(f"[WARN] configured channels ({output_channels}) != model output "
              f"({detected_channels}); using the model's value")
        output_channels = detected_channels

    params_m, flops_g = get_model_complexity(model)
    print("\nModel complexity:")
    print(f"  Parameters(M): {params_m:.2f}")
    print(f"  FLOPs(G):      {flops_g:.2f}")

    print("\nMeasuring inference time...")
    dummy = np.random.random((1, input_size[1], input_size[0], 3)).astype(np.float32)
    for _ in range(10):
        _ = model.predict(dummy, verbose=0)
    times = []
    for _ in range(100):
        t0 = time.time()
        _ = model.predict(dummy, verbose=0)
        times.append((time.time() - t0) * 1000)
    inf_time = float(np.mean(times))
    print(f"  Average inference time (ms): {inf_time:.2f}")

    test_images = [f for f in os.listdir(test_data_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"\nFound {len(test_images)} test images")

    if output_channels == 1:
        if not target_class:
            raise ValueError("target_class is required for single-channel models")
        results = evaluate_single_channel(model, test_images, test_data_path,
                                          test_label_paths, input_size,
                                          threshold, target_class, is_ds)
    else:
        results = evaluate_multi_label(model, test_images, test_data_path,
                                       test_label_paths, input_size, threshold, is_ds)

    save_results(results, model_path, params_m, flops_g, inf_time,
                 output_channels, threshold, is_ds)
    return results


# ======================== Save ============================
def _write_metrics(f, params_m, flops_g, inf_time, threshold, total, is_ds):
    f.write("Model Architecture: UNet++\n")
    f.write(f"Deep Supervision: {'Yes (final head)' if is_ds else 'No'}\n")
    f.write(f"Total Images: {total}\n")
    f.write(f"Parameters(M): {params_m:.2f}\n")
    f.write(f"FLOPs(G): {flops_g:.2f}\n")
    f.write(f"Inference Time(ms): {inf_time:.2f}\n")
    f.write(f"Threshold: {threshold}\n\n")


def _write_individual(f, individual):
    f.write("\n========= Individual Image Results =========\n")
    for r in individual:
        f.write(f"\n{r['image_name']}:\n")
        f.write(f"  Inference Time(ms): {r['inference_time']:.2f}\n")
        for m in ('IOU', 'F1', 'Precision', 'Recall'):
            f.write(f"  {m}: {r[m]:.4f}\n")


def _write_csv(path, individual):
    with open(path, 'w', encoding='utf-8') as f:
        f.write("image_name,inference_time,IOU,F1,Precision,Recall\n")
        for r in individual:
            f.write(f"{r['image_name']},{r['inference_time']:.2f},"
                    f"{r['IOU']:.4f},{r['F1']:.4f},"
                    f"{r['Precision']:.4f},{r['Recall']:.4f}\n")


def save_results(results, model_path, params_m, flops_g, inf_time,
                 output_channels, threshold, is_ds):
    output_dir = os.path.join(os.path.dirname(model_path), "evaluation")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nSaving results to: {output_dir}")

    if results['type'] == 'single_channel':
        cls = results['target_class']
        txt_path = os.path.join(output_dir, f"evaluation_results_{cls}.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"========= UNet++ Single Channel ({cls}) Evaluation =========\n")
            _write_metrics(f, params_m, flops_g, inf_time, threshold,
                           results['total_images'], is_ds)
            f.write("Average Metrics:\n")
            for m, v in results['avg_metrics'].items():
                f.write(f"  {m}: {v:.4f}\n")
            _write_individual(f, results['individual_results'])
        _write_csv(os.path.join(output_dir, f"individual_results_{cls}.csv"),
                   results['individual_results'])
        print(f"  [OK] TXT + CSV for {cls}")

        summary = {'model_type': 'UNet++', 'deep_supervision': is_ds,
                   'evaluation_mode': 'single_channel', 'target_class': cls,
                   'threshold': threshold,
                   'model_complexity': {'parameters_m': params_m,
                                        'flops_g': flops_g, 'inference_time_ms': inf_time},
                   'total_images': results['total_images'],
                   'avg_metrics': results['avg_metrics']}
    else:
        for class_name, cr in results['results_by_class'].items():
            class_dir = os.path.join(output_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            cid = cr['channel_id']
            txt_path = os.path.join(class_dir, f"evaluation_results_{class_name}.txt")
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(f"========= UNet++ {class_name.upper()} (Channel {cid}) "
                        f"Evaluation =========\n")
                f.write("Evaluation Mode: Multi-Label\n")
                f.write("Prediction Method: independent sigmoid + threshold\n")
                _write_metrics(f, params_m, flops_g, inf_time, threshold,
                               cr['total_images'], is_ds)
                f.write("Average Metrics:\n")
                for m, v in cr['avg_metrics'].items():
                    f.write(f"  {m}: {v:.4f}\n")
                _write_individual(f, cr['individual_results'])
            _write_csv(os.path.join(class_dir, f"individual_results_{class_name}.csv"),
                       cr['individual_results'])
            print(f"  [OK] {class_name} TXT + CSV")

        summary = {'model_type': 'UNet++', 'deep_supervision': is_ds,
                   'evaluation_mode': 'multi_label',
                   'prediction_method': 'independent_sigmoid_with_threshold',
                   'threshold': threshold,
                   'model_complexity': {'parameters_m': params_m,
                                        'flops_g': flops_g, 'inference_time_ms': inf_time},
                   'results_by_class': {
                       cn: {'channel_id': cr['channel_id'],
                            'total_images': cr['total_images'],
                            'avg_metrics': cr['avg_metrics']}
                       for cn, cr in results['results_by_class'].items()}}

    json_path = os.path.join(output_dir, "evaluation_summary.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  [OK] JSON Summary: {json_path}")


if __name__ == "__main__":
    print(f"\n{'='*60}")
    print("Starting UNet++ Model Evaluation")
    print(f"{'='*60}")
    evaluate_model(EVAL_CONFIG['model_path'], EVAL_CONFIG['test_data_path'],
                   EVAL_CONFIG['test_label_paths'], EVAL_CONFIG['output_channels'],
                   EVAL_CONFIG['threshold'], EVAL_CONFIG.get('target_class'))
    print(f"\n{'='*60}")
    print("UNet++ Evaluation Completed")
    print(f"{'='*60}")