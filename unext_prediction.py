import os
import cv2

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

# ======================== Model Configuration ============================
MODEL_CONFIG = {
    'model_path': r"D:\Diabiet\Single-label experiment 2/V3\unext3\UNeXt_granulation_1ch_original_augmented\best_model_weights.keras",
    'output_channels': 1,
    'threshold': 0.3,
    # REQUIRED when output_channels == 1: names the output file suffix so a
    # wound-bed run and a granulation run do not overwrite each other.
    'target_class': 'granulation',      # 'wound_bed' | 'granulation' | 'both'
    'test_data_path': r"D:\Diabiet\test_set\images",
}

CLASS_NAMES = {0: 'wound_bed', 1: 'granulation'}

print(f"\n{'='*60}")
print("Model Configuration:")
print(f"  Model Path: {MODEL_CONFIG['model_path']}")
print(f"  Output Channels: {MODEL_CONFIG['output_channels']}")
print(f"  Threshold: {MODEL_CONFIG['threshold']}")
if MODEL_CONFIG['output_channels'] == 1:
    print(f"  Target class: {MODEL_CONFIG['target_class']}")
print(f"{'='*60}\n")

# ======================== Load Model ============================
model_path = MODEL_CONFIG['model_path']
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file '{model_path}' does not exist")

try:
    model = load_model_compat(model_path, custom_objects=CUSTOM_OBJECTS, compile=False)
    print(f"[OK] Loaded model: {model_path}")
except Exception as e:
    print(f"[FAIL] loading model: {e}")
    print("[HINT] verify the custom layer definition matches the training script")
    raise

inp = model.input[0] if isinstance(model.input, list) else model.input
out = model.output[0] if isinstance(model.output, list) else model.output
input_size = (inp.shape[2], inp.shape[1])          # (width, height)
detected_channels = out.shape[-1]

print(f"Model Input Size: {input_size}")
print(f"Model Output Shape: {out.shape}")
print(f"Detected Output Channels: {detected_channels}")

if MODEL_CONFIG['output_channels'] != detected_channels:
    print(f"[WARN] configured channels ({MODEL_CONFIG['output_channels']}) != "
          f"model output ({detected_channels}); using the model's value")
    MODEL_CONFIG['output_channels'] = detected_channels


# ======================== Prediction ============================
def _predict(model, img_array):
    if isinstance(model.input, list):
        inputs = [np.expand_dims(img_array, axis=0)] * len(model.input)
        return model.predict(inputs, verbose=0)[0]
    return model.predict(np.expand_dims(img_array, axis=0), verbose=0)[0]


def predict_single_channel(model, img_array, threshold=0.5):
    """Returns a single 0/255 binary mask."""
    prediction = _predict(model, img_array)[:, :, 0]
    return (prediction > threshold).astype(np.uint8) * 255


def predict_multi_label(model, img_array, threshold=0.5):
    """Each channel thresholded independently (sigmoid, no argmax)."""
    prediction = _predict(model, img_array)
    masks = {}
    for channel_id, class_name in CLASS_NAMES.items():
        if channel_id < prediction.shape[-1]:
            masks[class_name] = (prediction[:, :, channel_id] > threshold
                                 ).astype(np.uint8) * 255
        else:
            print(f"[WARN] channel {channel_id} ({class_name}) out of range")
    return masks


def _load_oriented(image_path):
    """Load an image and apply its EXIF orientation."""
    img = load_img(image_path)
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
    return img


def predict_and_save(model, test_data_path, base_output_path, output_channels,
                     threshold=0.5, target_class=None):
    if output_channels == 1:
        if not target_class:
            raise ValueError("target_class is required for single-channel models")
        output_dirs = {'single': os.path.join(base_output_path, target_class)}
        os.makedirs(output_dirs['single'], exist_ok=True)
        print(f"Output directory: {output_dirs['single']}")
    else:
        output_dirs = {}
        for channel_id, class_name in CLASS_NAMES.items():
            if channel_id < output_channels:
                d = os.path.join(base_output_path, class_name)
                output_dirs[class_name] = d
                os.makedirs(d, exist_ok=True)
                print(f"{class_name} (channel {channel_id}) output: {d}")

    if not os.path.exists(test_data_path):
        print(f"[FAIL] test data path does not exist: {test_data_path}")
        return

    test_image_paths = [os.path.join(test_data_path, f)
                        for f in os.listdir(test_data_path)
                        if f.lower().endswith(('.png', '.jpeg', '.jpg', '.bmp', '.tif'))]
    if not test_image_paths:
        print(f"[FAIL] no images found in {test_data_path}")
        return

    print(f"\nProcessing {len(test_image_paths)} test images...")
    print("-" * 60)

    success_count = 0
    fail_count = 0

    for i, image_path in enumerate(test_image_paths):
        try:
            file_name = os.path.splitext(os.path.basename(image_path))[0]
            print(f"[{i+1}/{len(test_image_paths)}] {file_name}", end=" ... ")

            img = _load_oriented(image_path)
            original_size = img.size                      # (width, height)
            img_array = preprocess_input(img_to_array(img.resize(input_size)))

            if output_channels == 1:
                mask = predict_single_channel(model, img_array, threshold)
                mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(os.path.join(output_dirs['single'],
                                         f"{file_name}_{target_class}.png"), mask)
            else:
                for class_name, mask in predict_multi_label(
                        model, img_array, threshold).items():
                    mask = cv2.resize(mask, original_size,
                                      interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(os.path.join(output_dirs[class_name],
                                             f"{file_name}_{class_name}.png"), mask)

            print("[OK]")
            success_count += 1

        except Exception as e:
            print(f"[FAIL] {e}")
            fail_count += 1
            continue

    print("-" * 60)
    print("\nPrediction complete:")
    print(f"  Success: {success_count}")
    print(f"  Failed:  {fail_count}")

    stats = {'model_path': model_path,
             'output_channels': output_channels,
             'threshold': threshold,
             'target_class': target_class if output_channels == 1 else None,
             'model_type': 'multi_label' if output_channels > 1 else 'single_channel',
             'total_images': len(test_image_paths),
             'success': success_count,
             'failed': fail_count,
             'input_size': list(input_size),
             'class_mapping': CLASS_NAMES}

    stats_path = os.path.join(base_output_path, 'prediction_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"\nStatistics saved to: {stats_path}")


# ======================== Execute ============================
if __name__ == "__main__":
    test_data_path = MODEL_CONFIG['test_data_path']
    base_output_path = os.path.join(os.path.dirname(model_path), "predictions")

    print(f"\n{'='*60}")
    print("Starting Prediction")
    print(f"{'='*60}")
    print(f"Test Data: {test_data_path}")
    print(f"Output Path: {base_output_path}")
    print(f"Mode: {'Multi-Label' if MODEL_CONFIG['output_channels'] > 1 else 'Single Channel'}")
    print(f"{'='*60}\n")

    predict_and_save(model, test_data_path, base_output_path,
                     MODEL_CONFIG['output_channels'], MODEL_CONFIG['threshold'],
                     MODEL_CONFIG.get('target_class'))

    print(f"\n{'='*60}")
    print("All Processing Complete")
    print(f"{'='*60}")
    print(f"\nOutput location: {base_output_path}")
    print("\nNotes:")
    print("  - All outputs are binary images (0 or 255)")
    print(f"  - Each channel thresholded independently at {MODEL_CONFIG['threshold']}")
    print("  - Masks are resized back to the original image dimensions")