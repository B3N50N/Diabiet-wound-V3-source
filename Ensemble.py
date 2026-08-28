import os
import cv2
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import (Conv2D, DepthwiseConv2D, Dense,
                                      LayerNormalization, Add)
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input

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

# ======================== Custom Layer Definitions (Required for UNeXt) ============================
class ShiftedMLP(layers.Layer):
    """Shifted MLP - required for UNeXt model loading"""
    def __init__(self, num_shifts=5, shift_axis='width', **kwargs):
        super(ShiftedMLP, self).__init__(**kwargs)
        self.num_shifts = num_shifts
        self.shift_axis = shift_axis

    def call(self, x):
        _, H, W, C = x.shape
        channels_per_shift = C // self.num_shifts
        shifted_features = []
        for i in range(self.num_shifts):
            start_c = i * channels_per_shift
            end_c = start_c + channels_per_shift if i < self.num_shifts - 1 else C
            feature_slice = x[:, :, :, start_c:end_c]
            if self.shift_axis == 'width':
                shifted = tf.roll(feature_slice, shift=i, axis=2)
            else:
                shifted = tf.roll(feature_slice, shift=i, axis=1)
            shifted_features.append(shifted)
        return tf.concat(shifted_features, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({"num_shifts": self.num_shifts, "shift_axis": self.shift_axis})
        return config


class TokenizedMLPBlock(layers.Layer):
    """Tokenized MLP Block - required for UNeXt model loading"""
    def __init__(self, embed_dim, num_tokens, mlp_ratio=4, num_shifts=5, **kwargs):
        super(TokenizedMLPBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_tokens = num_tokens
        self.mlp_ratio = mlp_ratio
        self.num_shifts = num_shifts

        self.shift_width  = ShiftedMLP(num_shifts=num_shifts, shift_axis='width')
        self.shift_height = ShiftedMLP(num_shifts=num_shifts, shift_axis='height')
        self.tokenize_1   = Conv2D(embed_dim, kernel_size=3, padding='same', use_bias=False)
        self.tokenize_2   = Conv2D(embed_dim, kernel_size=3, padding='same', use_bias=False)
        hidden_dim        = int(embed_dim * mlp_ratio)
        self.mlp_1        = Dense(hidden_dim)
        self.mlp_2        = Dense(embed_dim)
        self.dwconv       = DepthwiseConv2D(kernel_size=3, padding='same', use_bias=False)
        self.norm         = LayerNormalization(epsilon=1e-6)
        self.projection   = Conv2D(embed_dim, kernel_size=1, padding='same', use_bias=False)

    def call(self, x):
        identity = x
        B, H, W, C = x.shape
        E = self.embed_dim

        x_shifted_w  = self.shift_width(x)
        tokens_w     = self.tokenize_1(x_shifted_w)
        _, Ht, Wt, Et = tokens_w.shape
        tokens_flat  = tf.reshape(tokens_w, [-1, Ht * Wt, Et])
        mlp_out      = self.mlp_1(tokens_flat)
        _, _, hidden = mlp_out.shape
        mlp_out      = tf.reshape(mlp_out, [-1, Ht, Wt, hidden])
        pos_encoded  = self.dwconv(mlp_out)
        activated    = tf.nn.gelu(pos_encoded)

        x_shifted_h   = self.shift_height(activated)
        tokens_h      = self.tokenize_2(x_shifted_h)
        tokens_flat_h = tf.reshape(tokens_h, [-1, Ht * Wt, E])
        mlp_out_h     = self.mlp_2(tokens_flat_h)
        mlp_out_h     = tf.reshape(mlp_out_h, [-1, Ht, Wt, E])

        if C != E:
            identity = self.projection(identity)
        output = Add()([identity, mlp_out_h])
        return self.norm(output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_tokens": self.num_tokens,
            "mlp_ratio": self.mlp_ratio,
            "num_shifts": self.num_shifts,
        })
        return config


# ======================== Custom Layer Definitions (Required for MedT) ============================
class PositionalEncoding2D(layers.Layer):
    """2D Positional Encoding Layer - required for MedT model loading"""
    def __init__(self, **kwargs):
        super(PositionalEncoding2D, self).__init__(**kwargs)

    def build(self, input_shape):
        _, h, w, c = input_shape
        self.pe = self.add_weight(
            name='positional_encoding',
            shape=(1, h, w, c),
            initializer='zeros',
            trainable=True
        )
        super(PositionalEncoding2D, self).build(input_shape)

    def call(self, x):
        return x + self.pe

    def get_config(self):
        return super(PositionalEncoding2D, self).get_config()


class GatedAxialAttention(layers.Layer):
    """Gated Axial-Attention - required for MedT-LoGo model loading"""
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
        self.bn_qkv = layers.BatchNormalization(name='bn_qkv')
        self.bn_out = layers.BatchNormalization(name='bn_out')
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


class GatedAxialBlock(layers.Layer):
    """Gated Axial Block - required for MedT-LoGo model loading"""
    def __init__(self, planes, num_heads=8, kernel_h=64, kernel_w=64, **kwargs):
        super().__init__(**kwargs)
        self.planes = planes; self.num_heads = num_heads
        self.kernel_h = kernel_h; self.kernel_w = kernel_w

    def build(self, input_shape):
        self.proj_in = layers.Conv2D(self.planes, 1, use_bias=False)
        self.bn_in = layers.BatchNormalization()
        self.height_attn = GatedAxialAttention(self.planes, self.num_heads, self.kernel_h, axis='height')
        self.width_attn  = GatedAxialAttention(self.planes, self.num_heads, self.kernel_w, axis='width')
        self.proj_out = layers.Conv2D(self.planes, 1, use_bias=False)
        self.bn_out = layers.BatchNormalization()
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


class Patchify(layers.Layer):
    """Patchify layer - required for MedT-LoGo model loading"""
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


class Unpatchify(layers.Layer):
    """Unpatchify layer - required for MedT-LoGo model loading"""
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



class TransformerBlock(layers.Layer):
    """Transformer Block - required for MedT model loading"""
    def __init__(self, num_heads=8, key_dim=64, ff_dim=512, dropout_rate=0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        _, h, w, c = input_shape
        self.gated_attention = GatedAxialAttention(
            num_heads=self.num_heads, key_dim=self.key_dim)
        self.dense1 = Dense(self.ff_dim, activation='relu')
        self.dropout_ffn1 = layers.Dropout(self.dropout_rate)
        self.dense2 = Dense(c)
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(self.dropout_rate)
        self.dropout2 = layers.Dropout(self.dropout_rate)
        super(TransformerBlock, self).build(input_shape)

    def call(self, x, training=None):
        attn_output = self.gated_attention(x)
        attn_output = self.dropout1(attn_output, training=training)
        x1 = self.norm1(x + attn_output)
        ffn_output = self.dense1(x1)
        ffn_output = self.dropout_ffn1(ffn_output, training=training)
        ffn_output = self.dense2(ffn_output)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.norm2(x1 + ffn_output)

    def get_config(self):
        config = super(TransformerBlock, self).get_config()
        config.update({
            "num_heads": self.num_heads,
            "key_dim": self.key_dim,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate,
        })
        return config


# ======================== Custom Loss Functions ============================
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f  = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f  = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    score = (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)
    return 1. - score

def combined_loss(y_true, y_pred, bce_weight=0.5):
    bce  = keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return bce_weight * tf.reduce_mean(bce) + (1. - bce_weight) * dice

def dice_coef(y_true, y_pred, smooth=1e-6):
    """Dice Coefficient metric - required for MedT model loading"""
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def iou_coef(y_true, y_pred, smooth=1e-6):
    """Intersection over Union metric - required for model loading"""
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


CUSTOM_OBJECTS = {
    # UNeXt
    'ShiftedMLP': ShiftedMLP,
    'TokenizedMLPBlock': TokenizedMLPBlock,
    # MedT (both standard and LoGo versions)
    'PositionalEncoding2D': PositionalEncoding2D,
    'GatedAxialAttention': GatedAxialAttention,
    'GatedAxialBlock': GatedAxialBlock,
    'Patchify': Patchify,
    'Unpatchify': Unpatchify,
    'TransformerBlock': TransformerBlock,
    # Loss functions & metrics
    'combined_loss': combined_loss,
    'dice_loss': dice_loss,
    'dice_coef': dice_coef,
    'iou_coef': iou_coef,
}

# ======================== Ensemble Configuration ============================
# -----------------------------------------------------------------------
#  SETUP INSTRUCTIONS
#  1. Fill in the model paths for all models you want to ensemble.
#  2. Set output_channels (1 = wound_bed only, 2 = both classes).
#  3. Choose ensemble_strategy:
#       'avg'      - Simple average of all model probability maps  (recommended to start)
#       'weighted' - Weighted average (set weights list below)
#       'vote'     - Majority voting after applying per-model threshold
#  4. Adjust threshold and output paths as needed.
# -----------------------------------------------------------------------

ENSEMBLE_CONFIG = {
    # --- Models to ensemble ---
    # Each entry: {'path': <model .keras file>, 'weight': <float, used only for 'weighted' strategy>}
    'models': [
        {
            'name': 'UNet_5L_both',
            'path': r"D:\Diabiet\Multi-label Experiment 2\V2\Unet5\both_2ch_original_augmented\best_model_weights.keras",
            'weight': 1.0,
        },
        {
            'name': 'ResUNet_4L_single',
            'path': r"D:\Diabiet\Single-label experiment 2\V2\resunet4\granulation_1ch_original_augmented\best_model_weights.keras",
            'weight': 1.0,
        },
        {
            'name': 'MedT_5L_both',
            'path': r"D:\Diabiet\Multi-label Experiment 2\V2\MedT_LoGo_d5\MedT_LoGo_d5_both_2ch_original_augmented\best_model_weights.h5",
            'weight': 1.0,
        },
        {
            'name': 'Unext_5L_single',
            'path': r"D:\Diabiet\Single-label experiment 2\V2\unext5\UNeXt_granulation_1ch_original_augmented\best_model_weights.keras",
            'weight': 1.0,
        },
        {
            'name': 'UNetPP_4L_both',
            'path': r"D:\Diabiet\Multi-label Experiment 2\V2\UnetPP4\both_2ch_original_augmented_unetpp\best_model_weights.keras",
            'weight': 1.0,
        },
        {
            'name': 'DeeplabV3_both',
            'path': r"D:\Diabiet\Multi-label Experiment 2\V2\Deeplabv3\both_2ch_original_augmented\best_model_weights.keras",
            'weight': 1.0,
        },
        # {
        #     'name': 'UNet_5L_both',
        #     'path': r"D:\Diabiet\Multi-label Experiment 2\V2\Unet5\both_2ch_original_augmented\best_model_weights.keras",
        #     'weight': 1.0,
        # },
        # {
        #     'name': 'ResUNet_5L_single',
        #     'path': r"D:\Diabiet\Single-label experiment 2\V2\resunet5\wound_bed_1ch_original_augmented\best_model_weights.keras",
        #     'weight': 1.0,
        # },
        # {
        #     'name': 'MedT_4L_single',
        #     'path': r"D:\Diabiet\Single-label experiment 2\V2\MedT_LoGo_d4\MedT_LoGo_d4_wound_bed_1ch_original_augmented\best_model_weights.keras",
        #     'weight': 1.0,
        # },
        # {
        #     'name': 'Unext_5L_single',
        #     'path': r"D:\Diabiet\Single-label experiment 2\V2\unext5\UNeXt_wound_bed_1ch_original_augmented\best_model_weights.keras",
        #     'weight': 1.0,
        # },
        # {
        #     'name': 'UnetPP_5L_both',
        #     'path': r"D:\Diabiet\Multi-label Experiment 2\V2\UnetPP5\both_2ch_original_augmented_unetpp\best_model_weights.keras",
        #     'weight': 1.0,
        # },
        # {
        #     'name': 'DeeplabV3_single',
        #     'path': r"D:\Diabiet\Single-label experiment 2\V2\Deeplabv3\wound_bed_1ch_original_augmented\best_model_weights.keras",
        #     'weight': 1.0,
        # },
        
    ],

    # --- Output channels ---
    # 1 = single class (wound_bed), 2 = multi-label (wound_bed + granulation)
    'output_channels': 2,

    # --- Ensemble strategy ---
    # 'avg'      : simple probability average
    # 'weighted' : weighted probability average (uses 'weight' field above)
    # 'vote'     : majority voting (each model votes 0/1 using threshold)
    'ensemble_strategy': 'avg',

    # --- Decision threshold (applied after fusion) ---
    'threshold': 0.3,

    # --- Paths ---
    'test_data_path': r"D:\Diabiet\test_set\images",
    'test_label_paths': {
        'wound_bed':   r"D:\Diabiet\test_set\woundbed",
        'granulation': r"D:\Diabiet\test_set\granulation",
    },
    'output_dir': r"D:\Diabiet\Ensemble_results\V2\granulation_ensemble",
}

# Class mapping (channel index -> class name)
# CLASS_NAMES = {
#     0: 'wound_bed'
# }
# Class mapping (channel index -> class name)
CLASS_NAMES = {
     1: 'granulation'    
}
# Class mapping (channel index -> class name)
# CLASS_NAMES = {
#     0: 'wound_bed',
#     1: 'granulation',
# }


# ======================== Helper Functions ============================
def load_model_safe(model_cfg):
    """Load a Keras model with all custom objects.
    Supports three fallback strategies for models with Lambda layers (e.g. DeepLabV3).
    Note: Python 3 deletes 'except ... as e' variables after the except block,
    so we store error messages in plain strings to avoid UnboundLocalError.
    """
    path = model_cfg['path']
    name = model_cfg['name']
    if not os.path.exists(path):
        raise FileNotFoundError(f"[{name}] Model not found: {path}")

    # Check if the file is an HDF5 file (magic bytes: \x89HDF)
    is_h5 = False
    try:
        with open(path, 'rb') as f:
            header = f.read(4)
            if header == b'\x89HDF':
                is_h5 = True
    except Exception as e:
        print(f"  ⚠️  [{name}] Warning checking file header: {e}")

    temp_path = None
    load_path = path
    if is_h5 and path.lower().endswith('.keras'):
        print(f"  💡  [{name}] Legacy H5 format with .keras extension detected. Mapping to temporary .h5 path...")
        temp_dir = os.path.dirname(path)
        temp_path = os.path.join(temp_dir, f"temp_ensemble_{name}_{os.path.basename(path)}.h5")
        import shutil
        try:
            shutil.copy(path, temp_path)
            load_path = temp_path
        except Exception as e:
            print(f"  ⚠️  [{name}] Failed to create temp H5 copy: {e}")
            load_path = path

    err1 = err2 = err3 = None

    try:
        # Strategy 1: standard load with custom_objects
        try:
            model = keras.models.load_model(load_path, custom_objects=CUSTOM_OBJECTS)
            print(f"  ✅ [{name}] Loaded: {path}")
            return model
        except Exception as e:
            err1 = f"{type(e).__name__}: {e}"
            print(f"  ⚠️  [{name}] Standard load failed ({type(e).__name__}), trying safe_mode=False ...")

        # Strategy 2: safe_mode=False (required for models with Lambda layers, e.g. DeepLabV3)
        try:
            model = keras.models.load_model(load_path, custom_objects=CUSTOM_OBJECTS,
                                            safe_mode=False)
            print(f"  ✅ [{name}] Loaded (safe_mode=False): {path}")
            return model
        except Exception as e:
            err2 = f"{type(e).__name__}: {e}"
            print(f"  ⚠️  [{name}] safe_mode=False failed ({type(e).__name__}), trying compile=False ...")

        # Strategy 3: compile=False then recompile (last resort)
        try:
            model = keras.models.load_model(load_path, custom_objects=CUSTOM_OBJECTS,
                                            compile=False)
            model.compile(optimizer='adam', loss='binary_crossentropy')
            print(f"  ✅ [{name}] Loaded (compile=False): {path}")
            return model
        except Exception as e:
            err3 = f"{type(e).__name__}: {e}"
            print(f"  ⚠️  [{name}] compile=False failed ({type(e).__name__}), trying H5 config patch ...")

        # Strategy 4: H5 config JSON patching
        # Fixes Keras version mismatch: 'batch_shape' (newer) vs 'batch_input_shape' (older).
        # Reads the config JSON from the H5 file, patches it, rebuilds the model, then loads weights.
        err4 = None
        if load_path.lower().endswith(('.h5', '.hdf5')):
            try:
                import h5py, json

                with h5py.File(load_path, 'r') as f:
                    cfg_raw = f.attrs.get('model_config')
                if cfg_raw is None:
                    raise ValueError("No 'model_config' found in H5 file.")
                if isinstance(cfg_raw, bytes):
                    cfg_raw = cfg_raw.decode('utf-8')

                cfg_dict = json.loads(cfg_raw)
                inner_errors = []

                def _patch_keys(obj, old, new):
                    """Recursively rename dict keys."""
                    if isinstance(obj, dict):
                        return {(new if k == old else k): _patch_keys(v, old, new)
                                for k, v in obj.items()}
                    if isinstance(obj, list):
                        return [_patch_keys(i, old, new) for i in obj]
                    return obj

                def _remove_dtype_policy(obj):
                    """Replace Keras 3.x DTypePolicy objects with their name string."""
                    if isinstance(obj, dict):
                        if (obj.get('class_name') == 'DTypePolicy'
                                and isinstance(obj.get('config'), dict)):
                            return obj['config'].get('name', 'float32')
                        return {k: _remove_dtype_policy(v) for k, v in obj.items()}
                    if isinstance(obj, list):
                        return [_remove_dtype_policy(i) for i in obj]
                    return obj

                for old_key, new_key in [
                    ('batch_shape', 'batch_input_shape'),  # newer → older Keras
                    ('batch_input_shape', 'batch_shape'),  # older → newer Keras
                ]:
                    patched_dict = _patch_keys(cfg_dict, old_key, new_key)
                    patched_dict = _remove_dtype_policy(patched_dict)

                    stripped_keys = []
                    for _attempt in range(10):
                        try:
                            model = keras.models.model_from_json(
                                json.dumps(patched_dict),
                                custom_objects=CUSTOM_OBJECTS)
                            model.load_weights(load_path)
                            note = (f" + stripped={stripped_keys}"
                                    if stripped_keys else "")
                            print(f"  ✅ [{name}] Loaded (H5 config patch "
                                  f"'{old_key}→{new_key}'{note}): {path}")
                            return model
                        except TypeError as te:
                            msg = str(te)
                            if 'Keyword argument not understood' in msg:
                                parts = msg.split("'")
                                bad_key = parts[-2] if len(parts) >= 2 else None
                                if bad_key and bad_key not in stripped_keys:
                                    stripped_keys.append(bad_key)
                                    patched_dict = _strip_layer_key(
                                        patched_dict, bad_key)
                                    continue
                            inner_errors.append(
                                f"  patch({old_key}→{new_key}): "
                                f"{type(te).__name__}: {te}")
                            break
                        except Exception as inner_e:
                            inner_errors.append(
                                f"  patch({old_key}→{new_key}): "
                                f"{type(inner_e).__name__}: {inner_e}")
                            break
                raise ValueError(
                    "Config patch did not resolve the loading error.\n"
                    + "\n".join(inner_errors))
            except Exception as e:
                err4 = f"{type(e).__name__}: {e}"
                print(f"  ⚠️  [{name}] H5 config patch failed:\n     {err4}")
        try:
            # Determine num_classes (out_ch) for the dynamic builder
            # If the model is single-label (1-channel), it should be built with 1 class
            model_out_ch = 1 if ('single' in name.lower() or '1ch' in name.lower() or 'single' in path.lower() or '1ch' in path.lower()) else 2
            
            def load_keras3_weights_compat(model, h5_path):
                import h5py
                from collections import defaultdict
                import re
                with h5py.File(h5_path, 'r') as f:
                    if 'layers' not in f:
                        model.load_weights(h5_path)
                        return

                    def load_layer_weights(layer, g_path):
                        g = f[g_path]
                        if isinstance(layer, keras.models.Model):
                            h5_layers = list(g.keys())
                            h5_sub_models = []
                            h5_reg_layers = []
                            for k in h5_layers:
                                if 'layers' in g[k]:
                                    h5_sub_models.append(k)
                                elif 'vars' in g[k]:
                                    h5_reg_layers.append(k)
                            def get_index(k):
                                parts = k.split('_')
                                if parts[-1].isdigit():
                                    return int(parts[-1])
                                return 0
                            h5_sub_models.sort(key=get_index)
                            
                            model_sub_models = [l for l in layer.layers if isinstance(l, keras.models.Model)]
                            for m_sm, f_sm in zip(model_sub_models, h5_sub_models):
                                load_layer_weights(m_sm, f'{g_path}/{f_sm}/layers')
                                
                            def get_layer_category(l):
                                name = type(l).__name__.lower()
                                if 'conv2d' in name:
                                    return 'conv2d'
                                if 'batchnormalization' in name:
                                    return 'batch_normalization'
                                return name.replace('_', '').replace(' ', '')
                            model_reg_layers = [l for l in layer.layers if (not isinstance(l, keras.models.Model)) and len(l.weights) > 0]
                            model_layers_by_cat = defaultdict(list)
                            for l in model_reg_layers:
                                cat = get_layer_category(l)
                                model_layers_by_cat[cat].append(l)
                                
                            def get_file_category(k):
                                k_lower = k.lower()
                                if k_lower.startswith('conv2d'):
                                    return 'conv2d'
                                if k_lower.startswith('batch_normalization') or k_lower.startswith('batchnormalization'):
                                    return 'batch_normalization'
                                parts = k_lower.split('_')
                                if len(parts) > 1 and parts[-1].isdigit():
                                    return ''.join(parts[:-1])
                                return k_lower.replace('_', '')
                            file_keys_by_cat = defaultdict(list)
                            for k in h5_reg_layers:
                                cat = get_file_category(k)
                                file_keys_by_cat[cat].append(k)
                            for cat in file_keys_by_cat:
                                file_keys_by_cat[cat].sort(key=get_index)
                                
                            for cat in model_layers_by_cat:
                                m_list = model_layers_by_cat[cat]
                                f_list = file_keys_by_cat[cat]
                                if len(m_list) != len(f_list):
                                    raise ValueError(f'Category {cat} length mismatch under {g_path}: model has {len(m_list)}, file has {len(f_list)}')
                                for m_l, f_k in zip(m_list, f_list):
                                    load_layer_weights(m_l, f'{g_path}/{f_k}')
                        else:
                            sub_groups = [k for k in g.keys() if k != 'vars']
                            sub_layers_mapped = []
                            for sg in sub_groups:
                                if hasattr(layer, sg):
                                    sub_layer = getattr(layer, sg)
                                    if isinstance(sub_layer, layers.Layer):
                                        load_layer_weights(sub_layer, f'{g_path}/{sg}')
                                        sub_layers_mapped.append(sub_layer)
                                        
                            if 'vars' in g and len(g['vars'].keys()) > 0:
                                sub_weights_ids = set()
                                for sl in sub_layers_mapped:
                                    for w in sl.weights:
                                        sub_weights_ids.add(id(w))
                                own_weights = [w for w in layer.weights if id(w) not in sub_weights_ids]
                                
                                w_vars = g['vars']
                                if len(own_weights) != len(w_vars.keys()):
                                    raise ValueError(f'Own weights count mismatch for {type(layer).__name__} at {g_path}: layer has {len(own_weights)}, file has {len(w_vars.keys())}')
                                
                                import tensorflow.keras.backend as K
                                for i, w in enumerate(own_weights):
                                    val = w_vars[str(i)][()]
                                    K.set_value(w, val)

                    load_layer_weights(model, 'layers')

            if 'medt' in name.lower() or 'medt' in path.lower():
                print(f"  💡  [{name}] Standard loading failed. Instantiating MedT LoGo model architecture and loading weights...")
                
                # Clear session to reset layer name counters
                keras.backend.clear_session()
                
                def build_gax_unet_local(in_h, in_w, depth, n_axial_blocks, num_heads, base_filters, name_prefix):
                    n_pool = depth - 1
                    filters = [base_filters * (2 ** i) for i in range(depth)]
                    bh = in_h // (2 ** n_pool); bw = in_w // (2 ** n_pool)
                    inp = layers.Input(shape=(in_h, in_w, 3), name=f'{name_prefix}_in')
                    
                    def cb(x, f, n):
                        x = layers.Conv2D(f, 3, padding='same', name=f'{n}_conv')(x)
                        x = layers.BatchNormalization(name=f'{n}_bn')(x)
                        return layers.Activation('relu', name=f'{n}_relu')(x)
                        
                    x = inp; skips = []
                    for i in range(n_pool):
                        x = cb(x, filters[i], f'{name_prefix}_enc{i+1}_1')
                        x = cb(x, filters[i], f'{name_prefix}_enc{i+1}_2')
                        skips.append(x)
                        x = layers.MaxPooling2D(2, name=f'{name_prefix}_pool{i+1}')(x)
                    x = cb(x, filters[-1], f'{name_prefix}_bridge')
                    for b in range(n_axial_blocks):
                        x = GatedAxialBlock(filters[-1], num_heads=num_heads,
                                            kernel_h=bh, kernel_w=bw, name=f'{name_prefix}_gax{b+1}')(x)
                    for i in reversed(range(n_pool)):
                        x = layers.UpSampling2D(2, name=f'{name_prefix}_up{i+1}')(x)
                        x = cb(x, filters[i], f'{name_prefix}_dec{i+1}_up')
                        x = layers.concatenate([skips[i], x], name=f'{name_prefix}_merge{i+1}')
                        x = cb(x, filters[i], f'{name_prefix}_dec{i+1}_1')
                        x = cb(x, filters[i], f'{name_prefix}_dec{i+1}_2')
                    feat = cb(x, base_filters, f'{name_prefix}_feat')
                    return keras.models.Model(inp, feat, name=name_prefix)

                def create_medt_logo_local(input_size, num_classes, depth=5, n_axial_blocks=1, num_heads=4,
                                           base_filters=32, global_downsample=4, patch_grid=(4, 4)):
                    W_in, H_in = input_size[0], input_size[1]
                    gh, gw = patch_grid
                    ph, pw = H_in // gh, W_in // gw
                    gH, gW = H_in // global_downsample, W_in // global_downsample

                    inp = layers.Input(shape=(H_in, W_in, 3), name='logo_in')
                    g = layers.AveragePooling2D(global_downsample, name='global_ds')(inp)
                    global_branch = build_gax_unet_local(gH, gW, depth, n_axial_blocks, num_heads, base_filters, name_prefix='global')
                    g = global_branch(g)
                    g = layers.UpSampling2D(global_downsample, name='global_us')(g)

                    patches = Patchify(gh, gw, name='patchify')(inp)
                    local_branch = build_gax_unet_local(ph, pw, depth, n_axial_blocks, num_heads, base_filters, name_prefix='local')
                    lp = local_branch(patches)
                    l = Unpatchify(gh, gw, name='unpatchify')(lp)

                    fused = layers.Add(name='logo_fuse')([g, l])
                    
                    def cb(x, f, n):
                        x = layers.Conv2D(f, 3, padding='same', name=f'{n}_conv')(x)
                        x = layers.BatchNormalization(name=f'{n}_bn')(x)
                        return layers.Activation('relu', name=f'{n}_relu')(x)
                        
                    fused = cb(fused, base_filters, 'fuse_conv')
                    out = layers.Conv2D(num_classes, 1, activation='sigmoid', name='output')(fused)
                    return keras.models.Model(inp, out, name=f'MedT_LoGo_d{depth}')

                # Detect depth from path
                depth = 5
                if 'medt3' in path.lower() or 'medt_logo_d3' in path.lower():
                    depth = 3
                elif 'medt4' in path.lower() or 'medt_logo_d4' in path.lower():
                    depth = 4

                input_size = (1024, 1024)
                model = create_medt_logo_local(input_size, model_out_ch, depth=depth)
                
                is_zip = False
                with open(path, 'rb') as f_bin:
                    if f_bin.read(4) == b'PK\x03\x04':
                        is_zip = True
                
                if is_zip:
                    import zipfile, tempfile
                    with zipfile.ZipFile(path, 'r') as z:
                        temp_fd, temp_w_path = tempfile.mkstemp(suffix='.h5')
                        try:
                            os.write(temp_fd, z.read('model.weights.h5'))
                            os.close(temp_fd)
                            load_keras3_weights_compat(model, temp_w_path)
                        finally:
                            if os.path.exists(temp_w_path):
                                os.remove(temp_w_path)
                else:
                    load_keras3_weights_compat(model, path)
                
                print(f"  ✅ [{name}] Model weights loaded successfully via dynamic builder!")
                return model
                
            elif 'unetpp' in name.lower() or 'unetpp' in path.lower():
                print(f"  💡  [{name}] Standard loading failed. Instantiating UNet++ model architecture and loading weights...")
                
                # Clear session to reset layer name counters
                keras.backend.clear_session()

                def create_unetpp_local(input_size, num_classes, depth=4, deep_supervision=False):
                    def cb(inputs, filters):
                        x = layers.Conv2D(filters, 3, padding='same', kernel_initializer='he_normal')(inputs)
                        x = layers.BatchNormalization()(x)
                        x = layers.Activation('relu')(x)
                        x = layers.Conv2D(filters, 3, padding='same', kernel_initializer='he_normal')(x)
                        x = layers.BatchNormalization()(x)
                        x = layers.Activation('relu')(x)
                        return x

                    inputs = layers.Input(shape=(input_size[1], input_size[0], 3))
                    
                    enc = {}
                    x = inputs
                    for d in range(depth):
                        f = 32 * (2 ** d)
                        x = cb(x, f)
                        enc[f"{d}0"] = x
                        if d < depth - 1:
                            x = layers.MaxPooling2D((2, 2))(x)
                            
                    dec = {}
                    for d in range(depth):
                        dec[f"{d}0"] = enc[f"{d}0"]
                        
                    for j in range(1, depth):
                        for i in reversed(range(depth - j)):
                            up_node = dec[f"{i+1}{j-1}"]
                            up_feat = layers.UpSampling2D((2, 2))(up_node)
                            concat_list = [dec[f"{i}{k}"] for k in range(j)] + [up_feat]
                            f = 32 * (2 ** i)
                            dec[f"{i}{j}"] = cb(layers.concatenate(concat_list), f)
                            
                    if deep_supervision:
                        outputs = []
                        for j in range(1, depth):
                            out_name = f"output{j}"
                            outputs.append(layers.Conv2D(num_classes, 1, activation='sigmoid', name=out_name)(dec[f"0{j}"]))
                        return keras.models.Model(inputs=[inputs], outputs=outputs)
                    else:
                        out = layers.Conv2D(num_classes, 1, activation='sigmoid', name='output')(dec[f"0{depth-1}"])
                        return keras.models.Model(inputs=[inputs], outputs=[out])

                is_zip = False
                with open(path, 'rb') as f_bin:
                    if f_bin.read(4) == b'PK\x03\x04':
                        is_zip = True

                # Detect depth from path
                depth = 4
                if 'unetpp5' in path.lower() or 'unetpp_5l' in path.lower():
                    depth = 5

                last_err = None
                for ds in [True, False]:
                    try:
                        input_size = (512, 512)
                        model = create_unetpp_local(input_size, model_out_ch, depth=depth, deep_supervision=ds)
                        
                        if is_zip:
                            import zipfile, tempfile
                            with zipfile.ZipFile(path, 'r') as z:
                                temp_fd, temp_w_path = tempfile.mkstemp(suffix='.h5')
                                try:
                                    os.write(temp_fd, z.read('model.weights.h5'))
                                    os.close(temp_fd)
                                    load_keras3_weights_compat(model, temp_w_path)
                                finally:
                                    if os.path.exists(temp_w_path):
                                        os.remove(temp_w_path)
                        else:
                            load_keras3_weights_compat(model, path)
                        
                        print(f"  ✅ [{name}] Model weights loaded successfully via dynamic builder (depth={depth}, deep_supervision={ds})!")
                        return model
                    except Exception as e:
                        last_err = e
                        continue
                if last_err:
                    print(f"  ⚠️  [{name}] Dynamic UNet++ instantiation failed: {last_err}")
        except Exception as e:
            print(f"  ⚠️  [{name}] Dynamic weights-only fallback strategy failed: {e}")

        print(f"  ❌ [{name}] All loading strategies failed.")
        raise RuntimeError(
            f"[{name}] Could not load model from: {path}\n"
            f"  Strategy 1 (standard)      : {err1}\n"
            f"  Strategy 2 (safe_mode=F)   : {err2}\n"
            f"  Strategy 3 (compile=False) : {err3}\n"
            f"  Strategy 4 (H5 cfg patch)  : {err4}\n"
            f"  💡 The model was likely saved with a different Keras version than the local env.\n"
            f"     In Colab, re-export with: model.save('path/', save_format='tf')  (SavedModel format)\n"
            f"     Then copy the whole folder and point 'path' to that folder (no extension)."
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as e:
                print(f"  ⚠️  [{name}] Warning cleaning up temp compat file: {e}")


def get_input_size(model):
    """Extract (W, H) from model input tensor. Returns (None, None) for dynamic shapes."""
    inp = model.input[0] if isinstance(model.input, list) else model.input
    w = inp.shape[2]
    h = inp.shape[1]
    # Convert TF Dimension objects to plain int; keep None if dynamic
    w = int(w) if w is not None else None
    h = int(h) if h is not None else None
    return (w, h)   # (W, H)


def preprocess_image(image_path, input_size):
    """Load, resize, and preprocess an image for model inference."""
    img = load_img(image_path)

    # Handle EXIF orientation
    try:
        exif = img._getexif()
        orientation = exif.get(0x0112, 1) if exif else 1
    except AttributeError:
        orientation = 1
    rotation_map = {3: 180, 6: 270, 8: 90}
    if orientation in rotation_map:
        img = img.rotate(rotation_map[orientation], expand=True)

    original_size = img.size   # (W, H)
    img = img.resize(input_size)
    img_array = img_to_array(img)
    return preprocess_input(img_array), original_size


def predict_proba(model, img_array):
    """Run inference; return raw probability map shape (H, W, C).
    Handles both single-output and multi-output (deep supervision) models.
    """
    inp = np.expand_dims(img_array, axis=0)
    if isinstance(model.input, list):
        inp = [inp] * len(model.input)
    pred = model.predict(inp, verbose=0)
    # Deep supervision models (e.g. UNet++ deepsup) return a list of outputs.
    # Use the last output which is the highest-quality prediction.
    if isinstance(pred, list):
        pred = pred[-1]   # (batch, H, W, C)
    return pred[0]   # (H, W, C) - first batch element


def calculate_metrics(y_true, y_pred_prob, threshold=0.5):
    """Compute IOU, F1, Precision, Recall from probability map vs binary label."""
    y_pred  = (y_pred_prob > threshold).astype(np.uint8)
    y_true  = (y_true > 0.5).astype(np.uint8)

    tp = int(np.sum(np.logical_and(y_true, y_pred)))
    fp = int(np.sum(y_pred)) - tp
    fn = int(np.sum(y_true)) - tp
    union = int(np.sum(np.logical_or(y_true, y_pred)))

    iou       = tp / union              if union > 0            else 0.0
    precision = tp / (tp + fp)          if (tp + fp) > 0        else 0.0
    recall    = tp / (tp + fn)          if (tp + fn) > 0        else 0.0
    f1        = 2 * precision * recall / (precision + recall) \
                                         if (precision + recall) > 0 else 0.0
    return {'IOU': iou, 'F1': f1, 'Precision': precision, 'Recall': recall}


# ======================== Ensemble Strategies ============================
def ensemble_avg(prob_maps):
    """Simple average of probability maps. prob_maps: list of (H,W,C) arrays."""
    return np.mean(np.stack(prob_maps, axis=0), axis=0)


def ensemble_weighted(prob_maps, weights):
    """Weighted average. weights: list of floats (same length as prob_maps)."""
    weights = np.array(weights, dtype=np.float32)
    weights /= weights.sum()
    stacked = np.stack(prob_maps, axis=0)   # (N, H, W, C)
    # broadcast weights: (N,) -> (N, 1, 1, 1)
    return np.sum(stacked * weights[:, None, None, None], axis=0)


def ensemble_vote(prob_maps, threshold):
    """Majority voting. Each model votes 0/1; final = fraction > 0.5."""
    binary = [(p > threshold).astype(np.float32) for p in prob_maps]
    avg    = np.mean(np.stack(binary, axis=0), axis=0)
    return avg   # values in [0,1]; apply threshold again downstream


def fuse_predictions(prob_maps, weights, strategy, threshold):
    """Dispatch to the correct ensemble strategy."""
    if strategy == 'avg':
        return ensemble_avg(prob_maps)
    elif strategy == 'weighted':
        return ensemble_weighted(prob_maps, weights)
    elif strategy == 'vote':
        return ensemble_vote(prob_maps, threshold)
    else:
        raise ValueError(f"Unknown ensemble_strategy: '{strategy}'. "
                         "Choose from 'avg', 'weighted', 'vote'.")


# ======================== Main Ensemble Pipeline ============================
def run_ensemble(config):
    """Full ensemble pipeline: load models -> predict -> fuse -> evaluate -> save."""

    strategy    = config['ensemble_strategy']
    threshold   = config['threshold']
    out_ch      = config['output_channels']
    test_path   = config['test_data_path']
    label_paths = config['test_label_paths']
    output_dir  = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Load all models ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f" Ensemble Model Loading  ({len(config['models'])} models)")
    print(f"{'='*60}")
    models  = []
    weights = []
    names   = []
    for cfg in config['models']:
        m = load_model_safe(cfg)
        models.append(m)
        weights.append(cfg.get('weight', 1.0))
        names.append(cfg['name'])

    # Use the input size of the first model as the reference
    # Scan all models for a valid (non-None) fixed size
    input_size = None
    for _m in models:
        _sz = get_input_size(_m)
        if _sz[0] is not None and _sz[1] is not None:
            input_size = (int(_sz[0]), int(_sz[1]))
            break
    if input_size is None:
        input_size = (512, 512)   # fallback for fully-dynamic models
        print("⚠️  All models have dynamic input shapes; using 512×512 as reference.")
    print(f"\nReference input size (W×H): {input_size[0]}×{input_size[1]}")
    print(f"Ensemble strategy  : {strategy}")
    print(f"Decision threshold : {threshold}")
    print(f"Output channels    : {out_ch}")

    # ── 2. Collect test images ──────────────────────────────────────────
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test data path not found: {test_path}")
    image_files = [f for f in os.listdir(test_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))]
    if not image_files:
        raise FileNotFoundError(f"No images found in: {test_path}")
    print(f"\nFound {len(image_files)} test images\n")

    # Create output directories — always per-class subdirs (consistent regardless of class count)
    pred_dir = os.path.join(output_dir, 'predictions')
    for cls in CLASS_NAMES.values():
        os.makedirs(os.path.join(pred_dir, cls), exist_ok=True)

    # ── 3. Predict + Fuse ───────────────────────────────────────────────
    print(f"{'='*60}")
    print(f" Running Ensemble Predictions")
    print(f"{'='*60}")

    # Storage for metrics
    metrics_sum   = {cls: {'IOU': 0, 'F1': 0, 'Precision': 0, 'Recall': 0}
                     for cls in CLASS_NAMES.values()}
    metrics_count = {cls: 0 for cls in CLASS_NAMES.values()}
    all_results   = []

    for idx, img_file in enumerate(image_files, 1):
        img_path  = os.path.join(test_path, img_file)
        base_name = os.path.splitext(img_file)[0]
        print(f"[{idx:3d}/{len(image_files)}] {img_file}", end=" ... ")

        try:
            # Preprocess image for the reference model size
            img_array, original_size = preprocess_image(img_path, input_size)

            # Collect probability maps from each model
            # H_ref/W_ref are derived from the FIRST model's actual prediction
            # (avoids relying on possibly-None dynamic shape metadata)
            H_ref, W_ref = None, None
            prob_maps = []
            for m in models:
                m_size = get_input_size(m)
                # If model has a valid fixed size, re-preprocess; otherwise reuse img_array
                if m_size[0] is not None and m_size[1] is not None and m_size != input_size:
                    img_arr_m, _ = preprocess_image(img_path, m_size)
                    p = predict_proba(m, img_arr_m)
                else:
                    p = predict_proba(m, img_array)

                # ── Normalize to 3-D (H, W, C) ──────────────────────────
                if p.ndim == 2:
                    p = np.expand_dims(p, axis=-1)   # (H, W) → (H, W, 1)

                # ── Set reference size from the first model's real output ─
                if H_ref is None:
                    H_ref, W_ref = p.shape[0], p.shape[1]

                # ── Resize spatial dims to reference size if needed ──────
                if p.shape[0] != H_ref or p.shape[1] != W_ref:
                    ref_dsize = (int(W_ref), int(H_ref))   # cv2 takes (W, H)
                    if p.shape[2] == 1:
                        p = cv2.resize(p[:, :, 0], ref_dsize,
                                       interpolation=cv2.INTER_LINEAR)
                        p = np.expand_dims(p, axis=-1)
                    else:
                        p = cv2.resize(p, ref_dsize,
                                       interpolation=cv2.INTER_LINEAR)
                        if p.ndim == 2:          # cv2 may squeeze single-ch
                            p = np.expand_dims(p, axis=-1)

                # ── Align channel count: must cover all CLASS_NAMES keys ─────
                # e.g. CLASS_NAMES={1:'granulation'} needs at least 2 channels
                need_ch = max(out_ch, max(CLASS_NAMES.keys()) + 1)
                c = p.shape[2]
                if c < need_ch:
                    pad = np.repeat(p[:, :, -1:], need_ch - c, axis=2)
                    p = np.concatenate([p, pad], axis=2)
                elif c > need_ch:
                    p = p[:, :, :need_ch]

                prob_maps.append(p)

            # Fuse
            fused = fuse_predictions(prob_maps, weights, strategy, threshold)
            # fused shape: (H, W, C)

            image_result = {'image': img_file, 'metrics': {}}

            # ── Save predictions & evaluate per selected class ────────
            # Driven by CLASS_NAMES: key = channel index, value = class name
            for ch_id, cls in CLASS_NAMES.items():
                prob_map = fused[:, :, ch_id]  # (H, W)

                # Binary mask
                binary_mask = (prob_map > threshold).astype(np.uint8) * 255

                # Resize back to original image size
                mask_resized = cv2.resize(binary_mask, original_size,
                                          interpolation=cv2.INTER_NEAREST)

                # Save — always in per-class subfolder for consistent naming
                save_path = os.path.join(pred_dir, cls,
                                         f"{base_name}_{cls}_ensemble.png")
                cv2.imwrite(save_path, mask_resized)

                # Evaluate (if label exists)
                label_dir = label_paths.get(cls)
                if label_dir and os.path.exists(label_dir):
                    label_path = _find_label(base_name, label_dir)
                    if label_path:
                        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
                        # Resize label to match fused prob_map spatial size
                        label = cv2.resize(label,
                                           (int(W_ref), int(H_ref)),
                                           interpolation=cv2.INTER_NEAREST)
                        label = (label > 127).astype(np.float32)
                        m_vals = calculate_metrics(label, prob_map, threshold)
                        image_result['metrics'][cls] = m_vals
                        for k in metrics_sum[cls]:
                            metrics_sum[cls][k] += m_vals[k]
                        metrics_count[cls] += 1

            all_results.append(image_result)
            print("✅")

        except Exception as e:
            print(f"❌  {e}")
            continue

    # ── 4. Compute & display average metrics ────────────────────────────
    print(f"\n{'='*60}")
    print(f" Ensemble Evaluation Summary")
    print(f"{'='*60}")

    avg_metrics = {}
    for cls in CLASS_NAMES.values():
        n = metrics_count[cls]
        if n > 0:
            avg = {k: v / n for k, v in metrics_sum[cls].items()}
            avg_metrics[cls] = avg
            print(f"\n[{cls}]  (evaluated on {n} images)")
            print(f"  IOU       : {avg['IOU']:.4f}")
            print(f"  F1        : {avg['F1']:.4f}")
            print(f"  Precision : {avg['Precision']:.4f}")
            print(f"  Recall    : {avg['Recall']:.4f}")

    # ── 5. Save results to files ─────────────────────────────────────────
    _save_results(config, names, avg_metrics, all_results, output_dir)

    print(f"\n{'='*60}")
    print(f"🎉 Ensemble Pipeline Complete!")
    print(f"   Output directory: {output_dir}")
    print(f"{'='*60}")

    return avg_metrics


# ======================== Label Search Helper ============================
def _find_label(base_name, label_dir):
    """Return first matching label file path, or None."""
    candidates = [
        f"{base_name}_GT.png",
        f"{base_name}_gt.png",
        f"{base_name}_label.png",
        f"{base_name}.png",
    ]
    for c in candidates:
        p = os.path.join(label_dir, c)
        if os.path.exists(p):
            return p
    return None


# ======================== Save Results ============================
def _save_results(config, model_names, avg_metrics, all_results, output_dir):
    """Save TXT, CSV, and JSON summaries."""

    strategy  = config['ensemble_strategy']
    threshold = config['threshold']
    out_ch    = config['output_channels']

    # ── TXT summary ──────────────────────────────────────────────────────
    txt_path = os.path.join(output_dir, 'ensemble_summary.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("========== Ensemble Model Evaluation Summary ==========\n\n")
        f.write(f"Strategy  : {strategy}\n")
        f.write(f"Threshold : {threshold}\n")
        f.write(f"Channels  : {out_ch}\n\n")

        f.write("Models used:\n")
        for i, (name, cfg) in enumerate(zip(model_names, config['models'])):
            f.write(f"  [{i+1}] {name}  (weight={cfg.get('weight',1.0)})\n")
            f.write(f"       {cfg['path']}\n")

        f.write("\n--- Average Metrics ---\n")
        for cls, metrics in avg_metrics.items():
            f.write(f"\n[{cls}]\n")
            for k, v in metrics.items():
                f.write(f"  {k}: {v:.4f}\n")

        f.write("\n--- Per-Image Results ---\n")
        for r in all_results:
            f.write(f"\n{r['image']}:\n")
            for cls, m in r['metrics'].items():
                f.write(f"  [{cls}] IOU={m['IOU']:.4f}  F1={m['F1']:.4f}  "
                        f"Prec={m['Precision']:.4f}  Rec={m['Recall']:.4f}\n")
    print(f"  ✅ TXT: {txt_path}")

    # ── CSV per class ─────────────────────────────────────────────────────
    for cls in CLASS_NAMES.values():
        rows = [(r['image'], r['metrics'][cls])
                for r in all_results if cls in r.get('metrics', {})]
        if not rows:
            continue
        csv_path = os.path.join(output_dir, f'results_{cls}.csv')
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("image,IOU,F1,Precision,Recall\n")
            for img_name, m in rows:
                f.write(f"{img_name},{m['IOU']:.4f},{m['F1']:.4f},"
                        f"{m['Precision']:.4f},{m['Recall']:.4f}\n")
        print(f"  ✅ CSV [{cls}]: {csv_path}")

    # ── JSON full summary ─────────────────────────────────────────────────
    json_path = os.path.join(output_dir, 'ensemble_summary.json')
    summary = {
        'strategy'      : strategy,
        'threshold'     : threshold,
        'output_channels': out_ch,
        'models'        : [{'name': n, 'path': c['path'], 'weight': c.get('weight', 1.0)}
                           for n, c in zip(model_names, config['models'])],
        'avg_metrics'   : avg_metrics,
        'per_image'     : all_results,
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  ✅ JSON: {json_path}")


# ======================== Entry Point ============================
if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"  Ensemble Segmentation Model")
    print(f"{'='*60}")
    print(f"  Strategy : {ENSEMBLE_CONFIG['ensemble_strategy']}")
    print(f"  Models   : {len(ENSEMBLE_CONFIG['models'])}")
    for m in ENSEMBLE_CONFIG['models']:
        print(f"    - {m['name']}  (weight={m.get('weight', 1.0)})")
    print(f"  Channels : {ENSEMBLE_CONFIG['output_channels']}")
    print(f"  Threshold: {ENSEMBLE_CONFIG['threshold']}")
    print(f"  Output   : {ENSEMBLE_CONFIG['output_dir']}")
    print(f"{'='*60}\n")

    run_ensemble(ENSEMBLE_CONFIG)
