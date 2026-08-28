import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import Layer, Conv2D, BatchNormalization
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import json

import sys
if sys.platform == "win32":
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'): sys.stderr.reconfigure(encoding='utf-8')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# ======================== GPU Configuration ============================
CORRECT_CUDA_PATH = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2"
os.environ['CUDA_PATH'] = CORRECT_CUDA_PATH
os.environ['PATH'] = os.path.join(CORRECT_CUDA_PATH, "bin") + os.pathsep + os.environ['PATH']
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Detected {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(f"GPU config failed: {e}")

# ============================================================================
#  CUSTOM LAYERS — must match MedT_LoGo_train.py EXACTLY to load the model
#  (gated axial attention + LoGo patchify/unpatchify). The old MedT layers
#  (PositionalEncoding2D / MHSA GatedAxialAttention / TransformerBlock) are
#  removed — they cannot deserialize a LoGo model.
# ============================================================================
class GatedAxialAttention(Layer):
    def __init__(self, out_planes, num_heads=8, kernel_size=64, axis='width', **kwargs):
        super().__init__(**kwargs)
        self.out_planes = out_planes; self.num_heads = num_heads
        self.kernel_size = kernel_size; self.axis = axis
        assert out_planes % num_heads == 0
        self.gp = out_planes // num_heads
        assert self.gp % 2 == 0

    def build(self, input_shape):
        gp, K = self.gp, self.kernel_size
        self.qkv = layers.Dense(self.out_planes * 2, use_bias=False, name='qkv')
        self.bn_qkv = BatchNormalization(name='bn_qkv')
        self.bn_out = BatchNormalization(name='bn_out')
        self.relative = self.add_weight(name='relative', shape=(gp * 2, 2 * K - 1),
            initializer=tf.random_normal_initializer(stddev=1.0), trainable=True)
        self.f_qr  = self.add_weight(name='f_qr',  shape=(), initializer=tf.constant_initializer(0.1), trainable=True)
        self.f_kr  = self.add_weight(name='f_kr',  shape=(), initializer=tf.constant_initializer(0.1), trainable=True)
        self.f_sve = self.add_weight(name='f_sve', shape=(), initializer=tf.constant_initializer(0.1), trainable=True)
        self.f_sv  = self.add_weight(name='f_sv',  shape=(), initializer=tf.constant_initializer(1.0), trainable=True)
        super().build(input_shape)

    def call(self, x):
        B = tf.shape(x)[0]; H = tf.shape(x)[1]; W = tf.shape(x)[2]
        gp, K, g = self.gp, self.kernel_size, self.num_heads
        if self.axis == 'width':
            xr = x; N = B * H; L = W
        else:
            xr = tf.transpose(x, [0, 2, 1, 3]); N = B * W; L = H
        C = xr.shape[-1]
        flat = tf.reshape(xr, [N, L, C])
        qkv = self.bn_qkv(self.qkv(flat))
        qkv = tf.reshape(qkv, [N, L, g, gp * 2])
        qkv = tf.transpose(qkv, [0, 2, 3, 1])
        q, k, v = tf.split(qkv, [gp // 2, gp // 2, gp], axis=2)
        q_idx = tf.range(K)[None, :]; k_idx = tf.range(K)[:, None]
        flatten_index = tf.reshape(k_idx - q_idx + K - 1, [-1])
        emb = tf.gather(self.relative, flatten_index, axis=1)
        emb = tf.reshape(emb, [gp * 2, K, K])
        q_emb, k_emb, v_emb = tf.split(emb, [gp // 2, gp // 2, gp], axis=0)
        qk = tf.einsum('bgci,bgcj->bgij', q, k)
        qr = tf.einsum('bgci,cij->bgij', q, q_emb) * self.f_qr
        kr = tf.einsum('bgcj,cij->bgij', k, k_emb) * self.f_kr
        kr = tf.transpose(kr, [0, 1, 3, 2])
        logits = (qk + qr + kr) / tf.sqrt(tf.cast(gp, tf.float32))
        attn = tf.nn.softmax(logits, axis=-1)
        sv  = tf.einsum('bgij,bgcj->bgci', attn, v) * self.f_sv
        sve = tf.einsum('bgij,cij->bgci', attn, v_emb) * self.f_sve
        out = sv + sve
        out = tf.transpose(out, [0, 3, 1, 2])
        out = tf.reshape(out, [N, L, self.out_planes])
        out = self.bn_out(out)
        if self.axis == 'width':
            out = tf.reshape(out, [B, H, W, self.out_planes])
        else:
            out = tf.reshape(out, [B, W, H, self.out_planes])
            out = tf.transpose(out, [0, 2, 1, 3])
        return out

    def compute_output_shape(self, s):
        return (s[0], s[1], s[2], self.out_planes)

    def get_config(self):
        c = super().get_config()
        c.update(dict(out_planes=self.out_planes, num_heads=self.num_heads,
                      kernel_size=self.kernel_size, axis=self.axis))
        return c


class GatedAxialBlock(Layer):
    def __init__(self, planes, num_heads=8, kernel_h=64, kernel_w=64, **kwargs):
        super().__init__(**kwargs)
        self.planes = planes; self.num_heads = num_heads
        self.kernel_h = kernel_h; self.kernel_w = kernel_w

    def build(self, input_shape):
        self.proj_in = Conv2D(self.planes, 1, use_bias=False)
        self.bn_in = BatchNormalization()
        self.height_attn = GatedAxialAttention(self.planes, self.num_heads, self.kernel_h, axis='height')
        self.width_attn  = GatedAxialAttention(self.planes, self.num_heads, self.kernel_w, axis='width')
        self.proj_out = Conv2D(self.planes, 1, use_bias=False)
        self.bn_out = BatchNormalization()
        super().build(input_shape)

    def call(self, x):
        identity = x
        out = tf.nn.relu(self.bn_in(self.proj_in(x)))
        out = self.height_attn(out)
        out = self.width_attn(out)
        out = self.bn_out(self.proj_out(out))
        return tf.nn.relu(out + identity)

    def get_config(self):
        c = super().get_config()
        c.update(dict(planes=self.planes, num_heads=self.num_heads,
                      kernel_h=self.kernel_h, kernel_w=self.kernel_w))
        return c


class Patchify(Layer):
    def __init__(self, grid_h, grid_w, **kwargs):
        super().__init__(**kwargs); self.gh = grid_h; self.gw = grid_w
    def call(self, x):
        B = tf.shape(x)[0]; H = tf.shape(x)[1]; W = tf.shape(x)[2]; C = x.shape[-1]
        ph = H // self.gh; pw = W // self.gw
        x = tf.reshape(x, [B, self.gh, ph, self.gw, pw, C])
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        return tf.reshape(x, [B * self.gh * self.gw, ph, pw, C])
    def compute_output_shape(self, s):
        ph = None if s[1] is None else s[1] // self.gh
        pw = None if s[2] is None else s[2] // self.gw
        return (None, ph, pw, s[3])
    def get_config(self):
        c = super().get_config(); c.update(dict(grid_h=self.gh, grid_w=self.gw)); return c


class Unpatchify(Layer):
    def __init__(self, grid_h, grid_w, **kwargs):
        super().__init__(**kwargs); self.gh = grid_h; self.gw = grid_w
    def call(self, x):
        NP = tf.shape(x)[0]; ph = tf.shape(x)[1]; pw = tf.shape(x)[2]; C = x.shape[-1]
        B = NP // (self.gh * self.gw)
        x = tf.reshape(x, [B, self.gh, self.gw, ph, pw, C])
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        return tf.reshape(x, [B, self.gh * ph, self.gw * pw, C])
    def compute_output_shape(self, s):
        return (None, None, None, s[3])
    def get_config(self):
        c = super().get_config(); c.update(dict(grid_h=self.gh, grid_w=self.gw)); return c


# ======================== Loss / Metrics ============================
def dice_loss(y_true, y_pred, smooth=1e-6):
    yt = tf.reshape(y_true, [-1]); yp = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(yt * yp)
    return 1 - (2. * inter + smooth) / (tf.reduce_sum(yt) + tf.reduce_sum(yp) + smooth)

def combined_loss(y_true, y_pred):
    return tf.keras.losses.binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)

def dice_coef(y_true, y_pred, smooth=1e-6):
    yt = tf.reshape(y_true, [-1]); yp = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(yt * yp)
    return (2. * inter + smooth) / (tf.reduce_sum(yt) + tf.reduce_sum(yp) + smooth)

def iou_coef(y_true, y_pred, smooth=1e-6):
    yt = tf.reshape(y_true, [-1]); yp = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(yt * yp)
    union = tf.reduce_sum(yt) + tf.reduce_sum(yp) - inter
    return (inter + smooth) / (union + smooth)

custom_objects = {
    "combined_loss": combined_loss, "dice_loss": dice_loss,
    "dice_coef": dice_coef, "iou_coef": iou_coef,
    "GatedAxialAttention": GatedAxialAttention, "GatedAxialBlock": GatedAxialBlock,
    "Patchify": Patchify, "Unpatchify": Unpatchify,
}
try:
    keras.utils.get_custom_objects().update(custom_objects)
    print("Custom layers registered.")
except Exception as e:
    print(f"Warning: could not register custom objects - {e}")


# ======================== Model Configuration ============================
MODEL_CONFIG = {
    'model_path': r"D:\Diabiet\Single-label experiment 2/V3/MedT_LoGo_d5\MedT_LoGo_d5_granulation_1ch_original_augmented\best_model_weights.keras",
    'output_channels': 1,
    'threshold': 0.3
}

# Class name -> channel index. Use the matching block for your model:
# Single class - Wound Bed:      CLASS_NAMES = {0: 'wound_bed'}
# Single class - Granulation:    CLASS_NAMES = {0: 'granulation'}
# CLASS_NAMES = {
#      0: 'wound_bed'      # Channel 0: Wound Bed
# }

# Single class - Granulation Tissue
CLASS_NAMES = {
     0: 'granulation'    # Channel 0: Granulation
}

# Multi-label
# CLASS_NAMES = {
#     0: 'wound_bed',      # Channel 0: Wound Bed
#     1: 'granulation'     # Channel 1: Granulation Tissue
# }

print(f"\n{'='*60}")
print(f"MedT-LoGo Prediction Script")
print(f"{'='*60}")
print(f"  Model: {MODEL_CONFIG['model_path']}")
print(f"  Output channels: {MODEL_CONFIG['output_channels']}")
print(f"  Threshold: {MODEL_CONFIG['threshold']}")
print(f"  Classes: {CLASS_NAMES}")
print(f"{'='*60}\n")


# ======================== Compatibility Model Loader ============================
def load_model_compat(model_path, custom_objects=None, compile=False):
    """Load native .keras (LoGo) models; also tolerates legacy H5 saved with .keras ext."""
    import shutil
    is_h5 = False
    try:
        with open(model_path, 'rb') as f:
            if f.read(4) == b'\x89HDF':
                is_h5 = True
    except Exception as e:
        print(f"Warning reading file header: {e}")
    if is_h5 and model_path.lower().endswith('.keras'):
        print("Detected HDF5 with .keras extension. Using temp .h5 copy...")
        temp_h5 = os.path.join(os.path.dirname(model_path), f"temp_compat_{os.path.basename(model_path)}.h5")
        try:
            shutil.copy(model_path, temp_h5)
            return keras.models.load_model(temp_h5, custom_objects=custom_objects, compile=compile)
        finally:
            if os.path.exists(temp_h5):
                try: os.remove(temp_h5)
                except Exception as e: print(f"Warning cleaning temp: {e}")
    return keras.models.load_model(model_path, custom_objects=custom_objects, compile=compile)


# ======================== Load Model ============================
model_path = MODEL_CONFIG['model_path']
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file '{model_path}' does not exist.")
try:
    model = load_model_compat(model_path, custom_objects=custom_objects, compile=False)
    print(f"MedT-LoGo model loaded: {model_path}")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Check: (1) custom layers match training script, (2) TF version, (3) file integrity.")
    raise

input_size = (model.input.shape[2], model.input.shape[1])  # (W, H)
output_shape = model.output.shape
print(f"Model input (W,H): {input_size}")
print(f"Model output shape: {output_shape}")

detected_channels = output_shape[-1]
if detected_channels is not None and MODEL_CONFIG['output_channels'] != detected_channels:
    print(f"Adjusting configured channels {MODEL_CONFIG['output_channels']} -> {detected_channels}")
    MODEL_CONFIG['output_channels'] = detected_channels


# ======================== Prediction Functions ============================
def predict_single_channel(model, img, threshold=0.5):
    pred = model.predict(np.expand_dims(img, 0), verbose=0)[0, :, :, 0]
    return (pred > threshold).astype(np.uint8) * 255

def predict_multi_label(model, img, threshold=0.5):
    pred = model.predict(np.expand_dims(img, 0), verbose=0)[0]   # (H,W,C)
    masks = {}
    for cid, cname in CLASS_NAMES.items():
        if cid < pred.shape[-1]:
            masks[cname] = (pred[:, :, cid] > threshold).astype(np.uint8) * 255
        else:
            print(f"Warning: channel {cid} ({cname}) out of range.")
    return masks


def predict_and_save(model, test_data_path, base_output_path, output_channels, threshold=0.5):
    if output_channels == 1:
        output_dirs = {'single': base_output_path}
        os.makedirs(base_output_path, exist_ok=True)
        print(f"Output: {base_output_path}")
    else:
        output_dirs = {}
        for cid, cname in CLASS_NAMES.items():
            if cid < output_channels:
                d = os.path.join(base_output_path, cname)
                output_dirs[cname] = d; os.makedirs(d, exist_ok=True)
                print(f"{cname} (ch {cid}) -> {d}")

    if not os.path.exists(test_data_path):
        print(f"Error: test path missing: {test_data_path}"); return

    test_image_paths = [os.path.join(test_data_path, f) for f in os.listdir(test_data_path)
                        if f.lower().endswith(('.png', '.jpeg', '.jpg', '.bmp', '.tif'))]
    if not test_image_paths:
        print(f"Error: no images in {test_data_path}"); return

    print(f"\nProcessing {len(test_image_paths)} images...\n" + "-"*60)
    ok = fail = 0
    for i, image_path in enumerate(test_image_paths):
        try:
            name = os.path.splitext(os.path.basename(image_path))[0]
            print(f"[{i+1}/{len(test_image_paths)}] {name}", end=" ... ")
            img = load_img(image_path)
            try:
                exif = img._getexif()
                orientation = exif.get(0x0112, 1) if exif else 1
            except (AttributeError, TypeError):
                orientation = 1
            if orientation == 3:   img = img.rotate(180, expand=True)
            elif orientation == 6: img = img.rotate(270, expand=True)
            elif orientation == 8: img = img.rotate(90, expand=True)

            original_size = img.size
            img = img.resize(input_size)
            arr = preprocess_input(img_to_array(img))

            if output_channels == 1:
                mask = predict_single_channel(model, arr, threshold)
                mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(os.path.join(output_dirs['single'], f"{name}_prediction.png"), mask)
            else:
                for cname, mask in predict_multi_label(model, arr, threshold).items():
                    mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(os.path.join(output_dirs[cname], f"{name}_{cname}.png"), mask)
            print("OK"); ok += 1
        except Exception as e:
            print(f"Error: {e}"); fail += 1; continue

    print("-"*60)
    print(f"\nSuccess: {ok}  Failed: {fail}")
    stats = {
        'model_path': model_path, 'output_channels': output_channels, 'threshold': threshold,
        'model_type': 'MedT-LoGo',
        'prediction_mode': 'multi_label' if output_channels > 1 else 'single_channel',
        'total_images': len(test_image_paths), 'success': ok, 'failed': fail,
        'input_size': input_size, 'class_mapping': CLASS_NAMES
    }
    with open(os.path.join(base_output_path, 'prediction_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"Stats: {os.path.join(base_output_path, 'prediction_stats.json')}")


# ======================== Run ============================
if __name__ == "__main__":
    test_data_path = r"D:\Diabiet\Red object sprinkled_test\images"
    model_dir = os.path.dirname(model_path)
    base_output_path = os.path.join(model_dir, "predictions_Red object sprinkled_test")

    print(f"\n{'='*60}\nStarting Prediction\n{'='*60}")
    print(f"Test: {test_data_path}\nOutput: {base_output_path}")
    print(f"Mode: {'Multi-Label' if MODEL_CONFIG['output_channels'] > 1 else 'Single-Channel'}\n{'='*60}\n")

    predict_and_save(model, test_data_path, base_output_path,
                     MODEL_CONFIG['output_channels'], MODEL_CONFIG['threshold'])

    print(f"\n{'='*60}\nDone. Output: {base_output_path}\n{'='*60}")
    print("Note: outputs are binary masks (0/255), resized back to original dimensions.")