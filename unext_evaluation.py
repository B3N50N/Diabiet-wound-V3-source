import os
import cv2
import time
import json
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import (Conv2D, DepthwiseConv2D, Dense,
                                     LayerNormalization, Add)
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input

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
        print(f"[OK] Successfully detected {len(gpus)} GPU device(s)")
    except RuntimeError as e:
        print(f"[WARN] GPU configuration failed: {e}")

# ======================== Custom Layer Definitions ============================
# IMPORTANT: this must stay byte-identical to the definition in the training
# script, otherwise saved models will not load.
@tf.keras.utils.register_keras_serializable(package="unext")
class ShiftedMLPBlock(layers.Layer):
    """Tokenized shifted-MLP block (matches jeya-maria-jose/UNeXt-pytorch).

        x + fc2(shift_W(GELU(DWConv(fc1(shift_H(norm(x)))))))

    Channel dimension is invariant: `dim` in, `dim` out.
    """

    def __init__(self, dim, mlp_ratio=1, shift_size=5, **kwargs):
        super(ShiftedMLPBlock, self).__init__(**kwargs)
        self.dim = dim
        self.mlp_ratio = mlp_ratio
        self.shift_size = shift_size
        self.pad = shift_size // 2

        hidden = int(dim * mlp_ratio)
        # Named explicitly so weight paths stay unique inside the block.
        # Do NOT add a build() that calls self.fc1.build(...) directly: in
        # Keras 2 that bypasses the sublayer name scopes and HDF5 saving dies
        # with "Unable to synchronously create dataset (name already exists)".
        self.norm = LayerNormalization(epsilon=1e-6, name='norm')
        self.fc1 = Dense(hidden, name='fc1')
        self.dwconv = DepthwiseConv2D(3, padding='same', name='dwconv')
        self.fc2 = Dense(dim, name='fc2')

    def _chunk_sizes(self, channels):
        n = self.shift_size
        step = -(-channels // n)
        if step * (n - 1) >= channels:
            step = channels // n
        return [step] * (n - 1) + [channels - step * (n - 1)]

    def _shift(self, x, axis):
        p = self.pad
        if p == 0:
            return x
        h, w, c = x.shape[1], x.shape[2], x.shape[3]
        padded = tf.pad(x, [[0, 0], [p, p], [p, p], [0, 0]], constant_values=0.0)
        groups = tf.split(padded, self._chunk_sizes(c), axis=-1)
        rolled = [tf.roll(g, shift=s, axis=axis)
                  for g, s in zip(groups, range(-p, p + 1))]
        out = tf.concat(rolled, axis=-1)
        if h is None or w is None:
            shp = tf.shape(x)
            return tf.slice(out, [0, p, p, 0], [-1, shp[1], shp[2], -1])
        return out[:, p:p + h, p:p + w, :]

    def call(self, x):
        h = self.norm(x)
        h = self._shift(h, axis=1)
        h = self.fc1(h)
        h = self.dwconv(h)
        h = tf.nn.gelu(h)
        h = self._shift(h, axis=2)
        h = self.fc2(h)
        return x + h

    def get_config(self):
        config = super(ShiftedMLPBlock, self).get_config()
        config.update({"dim": self.dim,
                       "mlp_ratio": self.mlp_ratio,
                       "shift_size": self.shift_size})
        return config

# ======================== Custom Loss Definitions ============================
# These MUST match the training script. Training uses an UNWEIGHTED sum:
#     loss = BCE + Dice
# The previous evaluation script used 0.5*BCE + 0.5*Dice, which did not match.
# It happened not to matter because models are loaded with compile=False, but
# the mismatch would bite the moment anyone loaded with compile=True.
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1. - (2. * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def combined_loss(y_true, y_pred):
    """BCE + Dice (unweighted), identical to training."""
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def iou_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


CUSTOM_OBJECTS = {
    'ShiftedMLPBlock': ShiftedMLPBlock,
    'combined_loss': combined_loss,
    'dice_loss': dice_loss,
    'dice_coef': dice_coef,
    'iou_coef': iou_coef,
}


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
    """Parameters (M) and complexity, read from each layer's ACTUAL output shape.

    The previous version tracked H and W by walking model.layers in order and
    dividing/multiplying on Conv/Pool/Upsample. That happens to work for a plain
    U-Net, but breaks on nested topologies such as UNet++, where the upsampling
    paths do not form a single chain: the tracked resolution desynchronises from
    reality and the error compounds, inflating the result by orders of
    magnitude. Reading layer.output.shape avoids the problem entirely.

    Returns (params_M, macs_G, flops_G) where flops_G = 2 * macs_G.
    Published papers usually report the MAC figure -- UNeXt's "0.57 GFLOPs"
    is 0.57 G MACs. Use macs_G when comparing against published tables.
    """
    total_params = model.count_params() / 1e6
    macs = 0

    def out_shape(layer):
        s = layer.output.shape
        return [d for d in s]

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

        elif hasattr(layer, 'fc1') and hasattr(layer, 'fc2'):
            # ShiftedMLPBlock: sublayer weights are not exposed as model.layers
            ih, iw, ic = out_shape(layer)[1:4]
            hidden = layer.fc1.units
            macs += ih * iw * ic * hidden                 # fc1
            macs += ih * iw * 9 * hidden                  # dwconv 3x3
            macs += ih * iw * hidden * layer.fc2.units    # fc2

    return total_params, macs / 1e9, 2 * macs / 1e9

# ======================== Configuration ============================
EVAL_CONFIG = {
    'model_path': r"D:\Diabiet\Single-label experiment 2/V3\unext3\UNeXt_granulation_1ch_original_augmented\best_model_weights.keras",
    'output_channels': 1,
    'threshold': 0.3,
    # REQUIRED when output_channels == 1: which class this model predicts.
    # The previous script picked whichever label directory existed first, so a
    # granulation model was silently scored against wound-bed masks.
    'target_class': 'granulation',      # 'wound_bed' | 'granulation' | 'both'
    'test_data_path': r"D:\Diabiet\test_set\images",
    'test_label_paths': {
        'wound_bed': r"D:\Diabiet\test_set\woundbed",
        'granulation': r"D:\Diabiet\test_set\granulation",
    },
}

CLASS_NAMES = {0: 'wound_bed', 1: 'granulation'}

print(f"\n{'='*60}")
print("Evaluation Configuration:")
print(f"  Model: {EVAL_CONFIG['model_path']}")
print(f"  Output Channels: {EVAL_CONFIG['output_channels']}")
print(f"  Threshold: {EVAL_CONFIG['threshold']}")
if EVAL_CONFIG['output_channels'] == 1:
    print(f"  Target class: {EVAL_CONFIG['target_class']}")
print(f"{'='*60}\n")


# ======================== Metrics ============================
def calculate_metrics(y_true, y_pred, threshold=0.5):
    """Segmentation metrics for one image.

    y_true is a 0/1 mask and is binarised at 0.5, NOT at `threshold`.
    The old code applied the prediction threshold to the ground truth as well,
    which silently changes the label set whenever threshold > 1 or < 0.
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


def _load_image(img_path, input_size):
    img = load_img(img_path, target_size=(input_size[1], input_size[0]))
    return preprocess_input(img_to_array(img))


def _load_label(label_path, input_size):
    label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
    if label is None:
        return None
    label = cv2.resize(label, input_size, interpolation=cv2.INTER_NEAREST)
    return (label > 127).astype(np.uint8)


# ======================== Per-class evaluation ============================
def _evaluate_one_class(model, test_images, test_data_path, label_dir,
                        input_size, threshold, channel_id):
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
            pred_full = model.predict(np.expand_dims(img, axis=0), verbose=0)[0]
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
                            input_size, threshold, target_class):
    print("\n" + "=" * 60)
    print(f"Single Channel Model Evaluation - class: {target_class}")
    print("=" * 60)

    label_dir = test_label_paths.get(target_class)
    if label_dir is None or not os.path.exists(label_dir):
        raise FileNotFoundError(
            f"label directory for '{target_class}' not found: {label_dir}")
    print(f"Label directory: {label_dir}")

    total, avg, individual = _evaluate_one_class(
        model, test_images, test_data_path, label_dir, input_size, threshold,
        channel_id=0)

    print(f"\n{target_class} average results:")
    for m, v in avg.items():
        print(f"  {m}: {v:.4f}")

    return {'type': 'single_channel', 'target_class': target_class,
            'total_images': total, 'avg_metrics': avg,
            'individual_results': individual}


def evaluate_multi_label(model, test_images, test_data_path, test_label_paths,
                         input_size, threshold):
    print("\n" + "=" * 60)
    print("Multi-Label Evaluation - each channel scored independently")
    print("=" * 60)

    results_by_class = {}
    for channel_id, class_name in CLASS_NAMES.items():
        print(f"\n--- Channel {channel_id}: {class_name} ---")
        label_dir = test_label_paths.get(class_name)
        if label_dir is None or not os.path.exists(label_dir):
            print(f"[SKIP] no label directory for {class_name}")
            continue
        print(f"Label directory: {label_dir}")

        total, avg, individual = _evaluate_one_class(
            model, test_images, test_data_path, label_dir, input_size,
            threshold, channel_id)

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
    try:
        model = load_model_compat(model_path, custom_objects=CUSTOM_OBJECTS,
                                  compile=False)
        print("[OK] Model loaded")
    except Exception as e:
        print(f"[FAIL] loading model: {e}")
        print("[HINT] the custom layer definition must match the training script")
        raise

    inp = model.input[0] if isinstance(model.input, list) else model.input
    out = model.output[0] if isinstance(model.output, list) else model.output
    input_size = (inp.shape[2], inp.shape[1])          # (width, height)
    detected_channels = out.shape[-1]

    print(f"Model input size: {input_size}")
    print(f"Model output channels: {detected_channels}")

    if output_channels != detected_channels:
        print(f"[WARN] configured channels ({output_channels}) != model output "
              f"({detected_channels}); using the model's value")
        output_channels = detected_channels

    params_m, macs_g, flops_g = get_model_complexity(model)
    print("\nModel complexity:")
    print(f"  Parameters(M): {params_m:.2f}")
    print(f"  MACs(G):       {macs_g:.2f}   <- compare against published tables")
    print(f"  FLOPs(G):      {flops_g:.2f}   (= 2 x MACs)")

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
                                          threshold, target_class)
    else:
        results = evaluate_multi_label(model, test_images, test_data_path,
                                       test_label_paths, input_size, threshold)

    save_results(results, model_path, params_m, macs_g, flops_g, inf_time,
                 output_channels, threshold)
    return results


# ======================== Save ============================
def _write_metric_block(f, params_m, macs_g, flops_g, inf_time, threshold, total):
    f.write(f"Total Images: {total}\n")
    f.write(f"Parameters(M): {params_m:.2f}\n")
    f.write(f"MACs(G): {macs_g:.2f}\n")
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


def save_results(results, model_path, params_m, macs_g, flops_g, inf_time,
                 output_channels, threshold):
    output_dir = os.path.join(os.path.dirname(model_path), "evaluation")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nSaving results to: {output_dir}")

    if results['type'] == 'single_channel':
        cls = results['target_class']
        txt_path = os.path.join(output_dir, f"evaluation_results_{cls}.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"========= Single Channel ({cls}) Evaluation Results =========\n")
            _write_metric_block(f, params_m, macs_g, flops_g, inf_time,
                                threshold, results['total_images'])
            f.write("Average Metrics:\n")
            for m, v in results['avg_metrics'].items():
                f.write(f"  {m}: {v:.4f}\n")
            _write_individual(f, results['individual_results'])

        csv_path = os.path.join(output_dir, f"individual_results_{cls}.csv")
        _write_csv(csv_path, results['individual_results'])
        print(f"  [OK] TXT: {txt_path}")
        print(f"  [OK] CSV: {csv_path}")

        summary = {'evaluation_mode': 'single_channel',
                   'target_class': cls,
                   'threshold': threshold,
                   'model_complexity': {'parameters_m': params_m,
                                        'macs_g': macs_g,
                                        'flops_g': flops_g,
                                        'inference_time_ms': inf_time},
                   'total_images': results['total_images'],
                   'avg_metrics': results['avg_metrics']}
    else:
        for class_name, cr in results['results_by_class'].items():
            class_dir = os.path.join(output_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            cid = cr['channel_id']

            txt_path = os.path.join(class_dir, f"evaluation_results_{class_name}.txt")
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(f"========= {class_name.upper()} (Channel {cid}) "
                        f"Evaluation Results =========\n")
                f.write("Evaluation Mode: Multi-Label\n")
                f.write("Prediction Method: independent sigmoid + threshold per channel\n")
                _write_metric_block(f, params_m, macs_g, flops_g, inf_time,
                                    threshold, cr['total_images'])
                f.write("Average Metrics:\n")
                for m, v in cr['avg_metrics'].items():
                    f.write(f"  {m}: {v:.4f}\n")
                _write_individual(f, cr['individual_results'])

            csv_path = os.path.join(class_dir, f"individual_results_{class_name}.csv")
            _write_csv(csv_path, cr['individual_results'])
            print(f"  [OK] {class_name} TXT: {txt_path}")
            print(f"  [OK] {class_name} CSV: {csv_path}")

        summary = {'evaluation_mode': 'multi_label',
                   'prediction_method': 'independent_sigmoid_with_threshold',
                   'threshold': threshold,
                   'model_complexity': {'parameters_m': params_m,
                                        'macs_g': macs_g,
                                        'flops_g': flops_g,
                                        'inference_time_ms': inf_time},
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
    evaluate_model(EVAL_CONFIG['model_path'],
                   EVAL_CONFIG['test_data_path'],
                   EVAL_CONFIG['test_label_paths'],
                   EVAL_CONFIG['output_channels'],
                   EVAL_CONFIG['threshold'],
                   EVAL_CONFIG.get('target_class'))

    print(f"\n{'='*60}")
    print("Evaluation Complete")
    print(f"{'='*60}")