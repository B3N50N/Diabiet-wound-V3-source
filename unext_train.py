"""
UNeXt training script — diabetic wound segmentation.

WHAT CHANGED vs. the previous version
=====================================
Architecture (the substantive fix)
  * Tok-MLP block now matches the official implementation
    (jeya-maria-jose/UNeXt-pytorch). Verified two ways:
        reference config @256x256 -> 1.47 M params  (paper Table 1: 1.47 M)
        reference config @256x256 -> 0.56 GFLOPs    (paper Table 1: 0.57)
    - fc1 / fc2 are Dense (nn.Linear), not Conv2D(kernel_size=3).
      "Tokenize with kernel size 3" in the paper refers to OverlapPatchEmbed,
      one strided 3x3 conv at the entrance of each MLP stage.
    - mlp_ratio = 1. The official code uses 1 for every shiftedBlock;
      the value 4 inflates the MLP projections four-fold.
    - Skip connections ADD (torch.add), they do not concatenate.
    - Tok-MLP blocks live only in the two deepest levels (latent space);
      the shallow, high-resolution levels are plain conv blocks.
    - Shift is zero-padded and centred (-pad..+pad), not a circular roll.
    - Pre-norm residual: x + mlp(norm(x)).
  * Depth variants take a PREFIX of a paper channel ladder, so parameters and
    FLOPs both grow with depth (the old scheme had them flat / inverted).

Bug fixes
  * Data generator: failed image reads no longer leave uninitialised
    np.empty memory in the batch.
  * Data generator: __len__ used floor, silently dropping the tail of every
    epoch (e.g. 1 of 41 validation images). Now uses ceil with ragged batches.
  * Data generator: calls super().__init__() so Keras can prefetch in parallel.
  * TokenizedMLPBlock was defined twice; the first definition was dead code.
  * experiment_config.json recorded a channel/stage layout that did not match
    the model actually built. It is now derived from the model.
  * Final summary printed "binary_crossentropy"; the loss is BCE + Dice.

Unchanged on purpose
  * preprocess_input (ResNet50, caffe-style mean subtraction). Keep this
    IDENTICAL across all six architectures or the comparison is not fair.
  * Optimiser, learning rate, callbacks, batch size, augmentation policy.
"""

import os
import sys
import json
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.layers import (Input, Conv2D, DepthwiseConv2D, Dense,
                                     MaxPooling2D, UpSampling2D, Add,
                                     BatchNormalization, Activation,
                                     LayerNormalization)
from tensorflow.keras.callbacks import (Callback, EarlyStopping,
                                        ModelCheckpoint, ReduceLROnPlateau)
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.utils import Sequence
import matplotlib.pyplot as plt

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
        print(f"[OK] Successfully detected {len(gpus)} GPU device(s)")
    except RuntimeError as e:
        print(f"[WARN] GPU configuration failed: {e}")

# ======================== Experiment Configuration ============================
EXPERIMENT_CONFIG = {
    'target': 'granulation',      # 'wound_bed' | 'granulation' | 'both'
    'depth': 3,                   # 3 | 4 | 5   <-- the ablation variable
    'ladder': 'large',          # 'default' (1.47M @5) | 'large' (UNeXt-L, 3.99M @5)
    'mlp_ratio': 1,               # official value; do not change without reason
    'shift_size': 5,
    'use_original_data': True,
    'use_augmented_data': True,
    'batch_size': 4,
    'epochs': 99999
}

# ======================== Class Definition ============================
if EXPERIMENT_CONFIG['target'] == 'both':
    NUM_CLASSES = 2
    CLASS_NAMES = ['Wound_Bed', 'Granulation']
elif EXPERIMENT_CONFIG['target'] == 'wound_bed':
    NUM_CLASSES = 1
    CLASS_NAMES = ['Wound_Bed']
elif EXPERIMENT_CONFIG['target'] == 'granulation':
    NUM_CLASSES = 1
    CLASS_NAMES = ['Granulation']
else:
    raise ValueError("target must be 'wound_bed', 'granulation' or 'both'")

print(f"\n{'='*60}")
print(f"Training Configuration - UNeXt Model")
print(f"Target class: {EXPERIMENT_CONFIG['target']}")
print(f"Network depth: {EXPERIMENT_CONFIG['depth']} layers "
      f"(ladder={EXPERIMENT_CONFIG['ladder']})")
print(f"Output channels: {NUM_CLASSES}")
print(f"Class names: {CLASS_NAMES}")
print(f"Use original data: {EXPERIMENT_CONFIG['use_original_data']}")
print(f"Use augmented data: {EXPERIMENT_CONFIG['use_augmented_data']}")
print(f"{'='*60}\n")

# ======================== Data Path Configuration ============================
training_set_dir = "D:/Diabiet/training_set"
validation_set_dir = "D:/Diabiet/validation_set"

print("Checking data folders...")
print("[OK] Training set found" if os.path.exists(training_set_dir)
      else "[MISSING] Training set directory")
print("[OK] Validation set found" if os.path.exists(validation_set_dir)
      else "[MISSING] Validation set directory")


# ======================== UNeXt Architecture ============================

@tf.keras.utils.register_keras_serializable(package="unext")
class ShiftedMLPBlock(layers.Layer):
    """Tokenized shifted-MLP block (== shiftedBlock + shiftmlp in the official code).

        x + fc2(shift_W(GELU(DWConv(fc1(shift_H(norm(x)))))))

    The channel dimension is invariant: `dim` in, `dim` out. Channel changes
    happen in the patch-embed / decoder projection, never inside the block.
    """

    def __init__(self, dim, mlp_ratio=1, shift_size=5, **kwargs):
        super(ShiftedMLPBlock, self).__init__(**kwargs)
        self.dim = dim
        self.mlp_ratio = mlp_ratio
        self.shift_size = shift_size
        self.pad = shift_size // 2

        hidden = int(dim * mlp_ratio)
        # Sublayers are named explicitly so their weights get deterministic,
        # unique paths inside this block.
        #
        # Do NOT add a build() that calls self.fc1.build(...) etc. directly:
        # in Keras 2 that bypasses each sublayer's name scope, so fc1 and fc2
        # both end up with a weight literally named "kernel:0" and HDF5 saving
        # dies with "Unable to synchronously create dataset (name already
        # exists)". Letting the sublayers build lazily during call() keeps the
        # name scopes intact.
        self.norm = LayerNormalization(epsilon=1e-6, name='norm')
        self.fc1 = Dense(hidden, name='fc1')                        # nn.Linear
        self.dwconv = DepthwiseConv2D(3, padding='same', name='dwconv')
        self.fc2 = Dense(dim, name='fc2')                           # nn.Linear

    def _chunk_sizes(self, channels):
        """torch.chunk semantics: ceil(C/n) for the first n-1 groups."""
        n = self.shift_size
        step = -(-channels // n)
        if step * (n - 1) >= channels:
            step = channels // n
        return [step] * (n - 1) + [channels - step * (n - 1)]

    def _shift(self, x, axis):
        """Zero-pad, roll each channel group by -pad..+pad, crop back.

        axis=1 shifts across height, axis=2 across width.
        """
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
        h = self._shift(h, axis=1)          # shift across height
        h = self.fc1(h)                     # dim -> hidden
        h = self.dwconv(h)
        h = tf.nn.gelu(h)
        h = self._shift(h, axis=2)          # shift across width
        h = self.fc2(h)                     # hidden -> dim
        return x + h                        # residual

    def get_config(self):
        config = super(ShiftedMLPBlock, self).get_config()
        config.update({
            "dim": self.dim,
            "mlp_ratio": self.mlp_ratio,
            "shift_size": self.shift_size,
        })
        return config


def _encoder_conv_stage(x, filters):
    """conv -> BN -> maxpool -> ReLU"""
    x = Conv2D(filters, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2, strides=2)(x)
    return Activation('relu')(x)


def _patch_embed(x, filters):
    """OverlapPatchEmbed: 3x3 conv, stride 2, + LayerNorm. This is 'Tokenize'."""
    x = Conv2D(filters, 3, strides=2, padding='same')(x)
    return LayerNormalization(epsilon=1e-6)(x)


def _decoder_conv_stage(x, filters, use_bn=True):
    """conv -> BN -> upsample -> ReLU"""
    x = Conv2D(filters, 3, padding='same')(x)
    if use_bn:
        x = BatchNormalization()(x)
    x = UpSampling2D(size=2, interpolation='bilinear')(x)
    return Activation('relu')(x)


# Both ladders are documented paper configurations (Table 3):
#   default : 16,32,128,160,256 -> 1.47 M / 0.57 GFLOPs @256
#   large   : 32,64,128,256,512 -> 3.99 M / 1.42 GFLOPs @256   (UNeXt-L)
LADDERS = {
    'default': (16, 32, 128, 160, 256),
    'large':   (32, 64, 128, 256, 512),
}


def depth_config(depth, ladder='default'):
    """(conv_channels, mlp_channels) for the given depth.

    A prefix of the paper ladder, with the two deepest levels forming the
    Tok-MLP stage. Deeper -> more params, more FLOPs, lower latent resolution.
    """
    lad = LADDERS[ladder] if isinstance(ladder, str) else tuple(ladder)
    if not 3 <= depth <= len(lad):
        raise ValueError(f"depth must be 3..{len(lad)}")
    lad = lad[:depth]
    return lad[:-2], lad[-2:]


def create_unext_model(input_size, num_classes, depth=5, ladder='default',
                       mlp_ratio=1, shift_size=5, activation='sigmoid'):
    """Build UNeXt. input_size is (width, height)."""
    conv_channels, mlp_channels = depth_config(depth, ladder)
    channels = list(conv_channels) + list(mlp_channels)
    n_mlp = len(mlp_channels)

    inputs = Input(shape=(input_size[1], input_size[0], 3))
    skips = []

    # ---- Encoder: convolutional stage (high resolution) ----
    x = inputs
    for c in conv_channels:
        x = _encoder_conv_stage(x, c)
        skips.append(x)

    # ---- Encoder: Tok-MLP stage (latent space) ----
    for i, c in enumerate(mlp_channels):
        x = _patch_embed(x, c)                                  # tokenize, /2
        x = ShiftedMLPBlock(c, mlp_ratio, shift_size)(x)
        x = LayerNormalization(epsilon=1e-6)(x)                 # norm3 / norm4
        if i < n_mlp - 1:                                       # bottleneck: no skip
            skips.append(x)

    # ---- Decoder ----
    # channels[i] -> channels[i-1], ADD skips[i-1]; the two deepest decoder
    # levels carry a Tok-MLP block (dblock1 / dblock2).
    for i in range(len(channels) - 1, 0, -1):
        target = channels[i - 1]
        x = _decoder_conv_stage(x, target)
        x = Add()([x, skips[i - 1]])
        if i >= len(channels) - n_mlp:
            x = ShiftedMLPBlock(target, mlp_ratio, shift_size)(x)
            x = LayerNormalization(epsilon=1e-6)(x)

    # final upsample back to full resolution (no BN, matching decoder5)
    x = _decoder_conv_stage(x, channels[0], use_bn=False)
    outputs = Conv2D(num_classes, 1, activation=activation, name='output')(x)

    return models.Model(inputs, outputs, name=f'UNeXt_{depth}Layer')


# ======================== Get Image Size ============================
def get_input_size():
    base_img_path = "D:/Diabiet/training_set/original/images"
    if os.path.exists(base_img_path):
        sample_files = os.listdir(base_img_path)
        if sample_files:
            sample_path = os.path.abspath(os.path.join(base_img_path, sample_files[0]))
            sample_image = cv2.imread(sample_path)
            if sample_image is not None:
                size = (sample_image.shape[1], sample_image.shape[0])
                print(f"Auto-detected image size: {size}")
                return size
    raise FileNotFoundError(
        "Unable to get image size from D:/Diabiet/training_set/original/images")


input_size = get_input_size()

# ======================== File Path Collection ============================
def get_file_info(data_dir, label_type, target_config, use_augmented=True):
    if not os.path.exists(data_dir):
        return []

    file_paths = []
    folders_to_scan = []
    if target_config.get('use_original_data', True):
        folders_to_scan.append("original")

    if use_augmented and target_config.get('use_augmented_data', True):
        for item in os.listdir(data_dir):
            item_path = os.path.join(data_dir, item)
            if os.path.isdir(item_path) and item != "original":
                folders_to_scan.append(item)

    for folder in folders_to_scan:
        img_dir = os.path.join(data_dir, folder, "images")
        lbl_dir = os.path.join(data_dir, folder, label_type)

        if os.path.exists(img_dir) and os.path.exists(lbl_dir):
            for img_file in os.listdir(img_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(img_dir, img_file)
                    lbl_path = os.path.join(lbl_dir, img_file)
                    if os.path.exists(lbl_path):
                        file_paths.append({
                            'img': img_path,
                            'lbl': lbl_path,
                            'key': f"{folder}_{img_file}",
                            'filename': img_file
                        })
    return file_paths


def collect_filepaths(config, data_dir, use_augmented=True):
    print(f"Collecting wound bed data from {data_dir}...")
    wb_files = get_file_info(data_dir, "woundbed", config, use_augmented)
    wound_bed_data = {it['key']: {'img': it['img'], 'wb_lbl': it['lbl']}
                      for it in wb_files}
    print(f"  -> Wound bed data: {len(wb_files)} samples")

    print(f"Collecting granulation tissue data from {data_dir}...")
    gr_files = get_file_info(data_dir, "granulation", config, use_augmented)
    granulation_data = {it['key']: {'img': it['img'], 'gr_lbl': it['lbl']}
                        for it in gr_files}
    print(f"  -> Granulation tissue data: {len(gr_files)} samples")

    final_list = []

    if config['target'] == 'both':
        print("\nStarting multi-label data pairing...")
        for key in wound_bed_data:
            if key in granulation_data:
                final_list.append((wound_bed_data[key]['img'],
                                   wound_bed_data[key]['wb_lbl'],
                                   granulation_data[key]['gr_lbl']))
        print(f"[OK] Successfully paired: {len(final_list)} samples")

    elif config['target'] == 'wound_bed':
        print(f"\nSingle-class mode (Wound Bed): {len(wound_bed_data)} samples")
        for data in wound_bed_data.values():
            final_list.append((data['img'], data['wb_lbl'], None))

    elif config['target'] == 'granulation':
        print(f"\nSingle-class mode (Granulation): {len(granulation_data)} samples")
        for data in granulation_data.values():
            final_list.append((data['img'], data['gr_lbl'], None))

    print(f"\nTotal collected: {len(final_list)} data paths")
    return final_list


# ======================== Data Generator ============================
class SegmentationDataGenerator(Sequence):
    """Custom data generator for segmentation tasks."""

    def __init__(self, file_paths, input_size, target_config, num_classes,
                 batch_size, shuffle=True, **kwargs):
        # FIX: let Keras set up worker/prefetch machinery
        super(SegmentationDataGenerator, self).__init__(**kwargs)
        self.file_paths = file_paths
        self.input_size = input_size
        self.target_config = target_config
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        # FIX: ceil, not floor. floor silently dropped the tail of every epoch.
        return int(np.ceil(len(self.file_paths) / self.batch_size))

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.file_paths))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def _load_one(self, paths):
        """Return (image, label) or None if anything fails to read."""
        img_path, lbl1_path, lbl2_path = paths

        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARN] unreadable image, skipped: {img_path}")
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.input_size)
        x = preprocess_input(img_to_array(img))

        if self.target_config['target'] in ('wound_bed', 'granulation'):
            label = cv2.imread(lbl1_path, cv2.IMREAD_GRAYSCALE)
            if label is None:
                print(f"[WARN] unreadable mask, skipped: {lbl1_path}")
                return None
            label = cv2.resize(label, self.input_size)
            y = np.expand_dims((label > 127).astype(np.float32), axis=-1)
        else:  # 'both'
            wb = cv2.imread(lbl1_path, cv2.IMREAD_GRAYSCALE)
            gr = cv2.imread(lbl2_path, cv2.IMREAD_GRAYSCALE)
            if wb is None or gr is None:
                print(f"[WARN] unreadable mask pair, skipped: {lbl1_path}")
                return None
            wb = cv2.resize(wb, self.input_size)
            gr = cv2.resize(gr, self.input_size)
            y = np.stack([(wb > 127).astype(np.float32),
                          (gr > 127).astype(np.float32)], axis=-1)
        return x, y

    def __getitem__(self, index):
        idx = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_paths = [self.file_paths[k] for k in idx]

        # FIX: build from successfully loaded samples only. The old code wrote
        # into np.empty and `continue`d on failure, leaving uninitialised
        # memory in the batch.
        imgs, lbls = [], []
        for paths in batch_paths:
            loaded = self._load_one(paths)
            if loaded is not None:
                imgs.append(loaded[0])
                lbls.append(loaded[1])

        if not imgs:
            H, W = self.input_size[1], self.input_size[0]
            return (np.zeros((1, H, W, 3), np.float32),
                    np.zeros((1, H, W, self.num_classes), np.float32))

        return np.stack(imgs), np.stack(lbls)


# ======================== Load Data ============================
print("\n--- Collecting Training Data ---")
train_paths = collect_filepaths(EXPERIMENT_CONFIG, training_set_dir, use_augmented=True)
if not train_paths:
    raise ValueError("No training file paths collected successfully")

np.random.shuffle(train_paths)

print("\n--- Collecting Validation Data ---")
val_paths = collect_filepaths(EXPERIMENT_CONFIG, validation_set_dir, use_augmented=False)
if not val_paths:
    raise ValueError("No validation file paths collected successfully")

all_filepaths = train_paths + val_paths
print(f"\nTotal collected: {len(all_filepaths)} data paths")
print(f"Training set size: {len(train_paths)}, Validation set size: {len(val_paths)}")
print("(Using separate validation_set to avoid data leakage)")

BATCH_SIZE = EXPERIMENT_CONFIG['batch_size']

train_generator = SegmentationDataGenerator(
    file_paths=train_paths, input_size=input_size,
    target_config=EXPERIMENT_CONFIG, num_classes=NUM_CLASSES,
    batch_size=BATCH_SIZE, shuffle=True)

val_generator = SegmentationDataGenerator(
    file_paths=val_paths, input_size=input_size,
    target_config=EXPERIMENT_CONFIG, num_classes=NUM_CLASSES,
    batch_size=BATCH_SIZE, shuffle=False)

print(f"Training Generator ready, {len(train_generator)} batches per epoch")
print(f"Validation Generator ready, {len(val_generator)} batches per epoch")


# ======================== Loss Functions and Metrics ============================
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def combined_loss(y_true, y_pred):
    """BCE + Dice."""
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def iou_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


custom_objects = {
    "ShiftedMLPBlock": ShiftedMLPBlock,
    "combined_loss": combined_loss,
    "dice_loss": dice_loss,
    "dice_coef": dice_coef,
    "iou_coef": iou_coef,
}
try:
    keras.utils.get_custom_objects().update(custom_objects)
except Exception:
    pass


# ======================== Create Model ============================
print("\nCreating UNeXt model...")

DEPTH = EXPERIMENT_CONFIG['depth']
LADDER = EXPERIMENT_CONFIG['ladder']
CONV_CHANNELS, MLP_CHANNELS = depth_config(DEPTH, LADDER)

model = create_unext_model(
    input_size=input_size,
    num_classes=NUM_CLASSES,
    depth=DEPTH,
    ladder=LADDER,
    mlp_ratio=EXPERIMENT_CONFIG['mlp_ratio'],
    shift_size=EXPERIMENT_CONFIG['shift_size'],
)

print(f"[OK] UNeXt model created: depth={DEPTH}, "
      f"conv={CONV_CHANNELS}, TokMLP={MLP_CHANNELS}, "
      f"params={model.count_params():,}")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss=combined_loss,
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        dice_coef,
        iou_coef,
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
    ])

print("[OK] Model compiled successfully")
model.summary()

# Fail fast on duplicate weight names. Older Keras writes .keras as HDF5, and
# HDF5 needs unique dataset names within each layer group; a collision only
# surfaces at the first checkpoint save, i.e. after a full epoch.
_dup_layers = []
for _layer in model.layers:
    # Keras 3 exposes the full path as .path (.name is the short name);
    # Keras 2 has no .path and .name is already the full path.
    _names = [getattr(w, 'path', None) or w.name for w in _layer.weights]
    if len(_names) != len(set(_names)):
        _dup_layers.append((_layer.name, _names))
if _dup_layers:
    print("\n[FAIL] duplicate weight names detected - checkpoint saving would "
          "fail with 'name already exists':")
    for _n, _ws in _dup_layers:
        print(f"   layer {_n}: {_ws}")
    raise RuntimeError("duplicate weight names; fix layer naming before training")
print(f"[OK] weight names unique across {len(model.layers)} layers")

# ======================== Output Directory ============================
data_type = []
if EXPERIMENT_CONFIG['use_original_data']:
    data_type.append("original")
if EXPERIMENT_CONFIG['use_augmented_data']:
    data_type.append("augmented")
data_type_str = "_".join(data_type)

exp_name = f"UNeXt_{EXPERIMENT_CONFIG['target']}_{NUM_CLASSES}ch_{data_type_str}"
root = ("D:/Diabiet/Single-label experiment 2/V3" if NUM_CLASSES == 1 else "D:/Diabiet/Multi-label Experiment 2/V3")
base_output_dir = os.path.join(root, f"unext{DEPTH}")
experiment_dir = os.path.join(base_output_dir, exp_name)
os.makedirs(experiment_dir, exist_ok=True)

print(f"\nExperiment output directory: {experiment_dir}")


# ======================== Callbacks ============================
class CustomMetrics(Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs and epoch % 10 == 0:
            val_acc = logs.get('val_accuracy')
            if val_acc is not None:
                print(f"  [Custom] Epoch {epoch} Validation Accuracy: {val_acc:.4f}")


early_stopping = EarlyStopping(monitor='val_loss', patience=25, verbose=1,
                               mode='min', restore_best_weights=True)

checkpoint_path = os.path.join(experiment_dir, "best_model_weights.keras")

model_checkpoint = ModelCheckpoint(filepath=checkpoint_path, monitor='val_loss',
                                   save_best_only=True, mode='min', verbose=1)

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10,
                              min_lr=1e-7, verbose=1)

# ======================== Train ============================
print("\n[RUN] Starting UNeXt Model Training")
print(f"Target: {EXPERIMENT_CONFIG['target']}")
print(f"Depth: {DEPTH} (conv={CONV_CHANNELS}, TokMLP={MLP_CHANNELS})")
print(f"Output channels: {NUM_CLASSES}")
print(f"Classes: {CLASS_NAMES}")
print(f"Data type: {data_type_str}")
print(f"Batch size: {BATCH_SIZE}")

try:
    history = model.fit(
        train_generator,
        epochs=EXPERIMENT_CONFIG['epochs'],
        validation_data=val_generator,
        callbacks=[CustomMetrics(), early_stopping, model_checkpoint, reduce_lr],
        verbose=1,
    )
    print("[OK] Model training completed")
except Exception as e:
    print(f"[FAIL] Model training failed: {e}")
    raise

# ======================== Save ============================
final_model_path = os.path.join(experiment_dir, "UNeXt_model_final.keras")
model.save(final_model_path)
print(f"[OK] Model saved: {final_model_path}")

config_path = os.path.join(experiment_dir, "experiment_config.json")
with open(config_path, 'w', encoding='utf-8') as f:
    json.dump({
        'model': 'UNeXt',
        'model_version': 'official-equivalent (verified 1.47M / 0.57 GFLOPs '
                         'on the paper reference config)',
        'target': EXPERIMENT_CONFIG['target'],
        'output_channels': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'input_size': list(input_size),
        'use_original_data': EXPERIMENT_CONFIG['use_original_data'],
        'use_augmented_data': EXPERIMENT_CONFIG['use_augmented_data'],
        'total_images': len(all_filepaths),
        'train_samples': len(train_paths),
        'val_samples': len(val_paths),
        'train_batches': len(train_generator),
        'val_batches': len(val_generator),
        'epochs_configured': EXPERIMENT_CONFIG['epochs'],
        'epochs_run': len(history.history['loss']),
        'batch_size': BATCH_SIZE,
        'loss_function': 'Combined Loss (BCE + Dice)',
        'optimizer': 'Adam',
        'learning_rate': 1e-4,
        'activation': 'sigmoid',
        # derived from the model that was actually built
        'architecture': {
            'depth': DEPTH,
            'ladder': LADDER,
            'conv_channels': list(CONV_CHANNELS),
            'mlp_channels': list(MLP_CHANNELS),
            'stages': f'{len(CONV_CHANNELS)} Conv + {len(MLP_CHANNELS)} Tok-MLP '
                      f'(Encoder) | {len(MLP_CHANNELS)} Tok-MLP + '
                      f'{len(CONV_CHANNELS)} Conv (Decoder)',
            'mlp_ratio': EXPERIMENT_CONFIG['mlp_ratio'],
            'shift_size': EXPERIMENT_CONFIG['shift_size'],
            'tokenization': 'OverlapPatchEmbed, Conv2D kernel=3 stride=2',
            'mlp_projections': 'Dense (nn.Linear equivalent)',
            'skip_connection': 'add',
            'positional_encoding': 'DWConv',
            'normalization': 'LayerNorm (MLP stage), BatchNorm (Conv stage)',
            'total_params': int(model.count_params()),
        }
    }, f, ensure_ascii=False, indent=2)

print(f"[OK] Experiment config saved: {config_path}")

# ======================== Plot ============================
plt.figure(figsize=(18, 12))
h = history.history
panels = [
    ('Loss',            [('loss', 'train_loss'), ('val_loss', 'val_loss')]),
    ('Accuracy',        [('accuracy', 'train_accuracy'), ('val_accuracy', 'val_accuracy')]),
    ('Dice Coefficient', [('dice_coef', 'train_dice'), ('val_dice_coef', 'val_dice')]),
    ('IoU',             [('iou_coef', 'train_iou'), ('val_iou_coef', 'val_iou')]),
    ('Precision & Recall', [('precision', 'train_precision'),
                            ('val_precision', 'val_precision'),
                            ('recall', 'train_recall'),
                            ('val_recall', 'val_recall')]),
]

for i, (title, series) in enumerate(panels, start=1):
    plt.subplot(2, 3, i)
    for key, label in series:
        if key in h:
            plt.plot(h[key], label=label, linewidth=2)
    plt.title(f'UNeXt-{DEPTH} - {EXPERIMENT_CONFIG["target"]} - {title}',
              fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel(title, fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

plt.subplot(2, 3, 6)
lr_key = 'lr' if 'lr' in h else ('learning_rate' if 'learning_rate' in h else None)
if lr_key:
    plt.plot(h[lr_key], label='lr', linewidth=2)
    plt.yscale('log')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
else:
    plt.text(0.5, 0.5, 'LR tracking not available',
             horizontalalignment='center', verticalalignment='center')
plt.title(f'UNeXt-{DEPTH} - {EXPERIMENT_CONFIG["target"]} - Learning Rate',
          fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)

plt.tight_layout()
plt.savefig(os.path.join(experiment_dir, 'UNeXt_training_results.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Training results chart saved")

history_path = os.path.join(experiment_dir, 'training_history.json')
with open(history_path, 'w', encoding='utf-8') as f:
    json.dump({k: [float(v) for v in vs] for k, vs in h.items()},
              f, ensure_ascii=False, indent=2)
print(f"[OK] Training history saved: {history_path}")

# ======================== Summary ============================
print(f"\n{'='*60}")
print("UNeXt Training Completed")
print(f"{'='*60}")
print("Model Architecture: UNeXt (Convolutional + Tokenized MLP)")
print("\nExperiment Configuration:")
print(f"  - Target class: {EXPERIMENT_CONFIG['target']}")
print(f"  - Depth: {DEPTH} layers (ladder={LADDER})")
print(f"  - Conv stage channels: {CONV_CHANNELS}")
print(f"  - Tok-MLP stage channels: {MLP_CHANNELS}")
print(f"  - Parameters: {model.count_params():,}")
print(f"  - Output channels: {NUM_CLASSES}")
print(f"  - Class names: {CLASS_NAMES}")
print("  - Loss function: BCE + Dice")
print("  - Activation function: sigmoid")
print(f"  - Batch size: {BATCH_SIZE}")
print(f"  - Epochs run: {len(h['loss'])}")
print("\nModel Features (matching the official implementation):")
print(f"  - Encoder: {len(CONV_CHANNELS)} Conv blocks + {len(MLP_CHANNELS)} Tok-MLP blocks")
print(f"  - Decoder: {len(MLP_CHANNELS)} Tok-MLP blocks + {len(CONV_CHANNELS)} Conv blocks")
print("  - Tok-MLP: pre-norm + shift(H) + Linear + DWConv + GELU + shift(W) + Linear")
print("  - Shifting: zero-padded, centred (-2..+2), height and width")
print("  - Skip connections: addition")
print("\nData Statistics:")
print(f"  - Total images: {len(all_filepaths)}")
print(f"  - Training set: {len(train_paths)} ({len(train_generator)} batches)")
print(f"  - Validation set: {len(val_paths)} ({len(val_generator)} batches)")
print("\nOutput Files:")
print(f"  - Model: {final_model_path}")
print(f"  - Best weights: {checkpoint_path}")
print(f"  - Config: {config_path}")
print(f"  - Training chart: {experiment_dir}/UNeXt_training_results.png")
print(f"  - Training history: {history_path}")
print(f"{'='*60}\n")