import os
import json
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, UpSampling2D,
                                    AveragePooling2D, concatenate, Add,
                                    BatchNormalization, Activation, Layer)
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.utils import Sequence
import matplotlib.pyplot as plt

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

# ======================== Experiment Configuration ============================
EXPERIMENT_CONFIG = {
    'target': 'granulation',     # 'wound_bed' / 'granulation' / 'both'
    'output_channels': 1,
    'use_original_data': True,
    'use_augmented_data': True,
    'batch_size': 2,           # LoGo is heavy: local branch processes batch*patches. Start small.
    'epochs': 99999,
    # ---- MedT / LoGo settings ----
    'depth': 5,                # 3 / 4 / 5  (ablation switch)
    'n_axial_blocks': 1,       # gated-axial blocks at each branch bottleneck
    'num_heads': 4,
    'base_filters': 32,
    'global_downsample': 4,    # global branch input is downsampled by this factor
    'patch_grid': (4, 4),      # local branch: split image into 4x4 = 16 patches
}

if EXPERIMENT_CONFIG['target'] == 'both':
    NUM_CLASSES = 2;  CLASS_NAMES = ['Wound_Bed', 'Granulation']
elif EXPERIMENT_CONFIG['target'] == 'wound_bed':
    NUM_CLASSES = 1;  CLASS_NAMES = ['Wound_Bed']
elif EXPERIMENT_CONFIG['target'] == 'granulation':
    NUM_CLASSES = 1;  CLASS_NAMES = ['Granulation']
else:
    raise ValueError("target must be 'wound_bed', 'granulation' or 'both'")

DEPTH = EXPERIMENT_CONFIG['depth']

print(f"\n{'='*64}")
print(f"MedT (FULL) = Gated Axial-Attention + LoGo (Local-Global)")
print(f"Depth MedT{DEPTH} | target {EXPERIMENT_CONFIG['target']} | out ch {NUM_CLASSES}")
print(f"global_downsample={EXPERIMENT_CONFIG['global_downsample']}  patch_grid={EXPERIMENT_CONFIG['patch_grid']}")
print(f"batch_size={EXPERIMENT_CONFIG['batch_size']}")
print(f"{'='*64}\n")

training_set_dir = "D:/Diabiet/training_set"
validation_set_dir = "D:/Diabiet/validation_set"
print("Training set OK" if os.path.exists(training_set_dir) else "Training set MISSING!")
print("Validation set OK" if os.path.exists(validation_set_dir) else "Validation set MISSING!")


# ============================================================================
#                    GATED AXIAL-ATTENTION (single axis)
# ============================================================================
class GatedAxialAttention(Layer):
    """Gated axial attention along ONE axis (Valanarasu et al. 2021):
    relative positional encoding + four learnable gates G_Q,G_K,G_V1,G_V2."""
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
    """height-axial -> width-axial gated attention, with residual."""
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


# ============================================================================
#                    LoGo: patch split / merge layers
# ============================================================================
class Patchify(Layer):
    """[B,H,W,C] -> [B*gh*gw, ph, pw, C] (row-major patch order)."""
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
    """[B*gh*gw, ph, pw, C] -> [B,H,W,C]."""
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


# ============================================================================
#                    Branch + Full LoGo MedT builders
# ============================================================================
def conv_block(x, filters, name=None):
    x = Conv2D(filters, 3, padding='same', name=f'{name}_conv' if name else None)(x)
    x = BatchNormalization(name=f'{name}_bn' if name else None)(x)
    return Activation('relu', name=f'{name}_relu' if name else None)(x)


def build_gax_unet(in_h, in_w, depth, n_axial_blocks, num_heads, base_filters, name):
    """Gated-axial U-Net. (in_h,in_w,3) -> (in_h,in_w,base_filters) feature map."""
    n_pool = depth - 1
    filters = [base_filters * (2 ** i) for i in range(depth)]
    bh = in_h // (2 ** n_pool); bw = in_w // (2 ** n_pool)
    inp = Input(shape=(in_h, in_w, 3), name=f'{name}_in')
    x = inp; skips = []
    for i in range(n_pool):
        x = conv_block(x, filters[i], name=f'{name}_enc{i+1}_1')
        x = conv_block(x, filters[i], name=f'{name}_enc{i+1}_2')
        skips.append(x); x = MaxPooling2D(2, name=f'{name}_pool{i+1}')(x)
    x = conv_block(x, filters[-1], name=f'{name}_bridge')
    for b in range(n_axial_blocks):
        x = GatedAxialBlock(filters[-1], num_heads=num_heads,
                            kernel_h=bh, kernel_w=bw, name=f'{name}_gax{b+1}')(x)
    for i in reversed(range(n_pool)):
        x = UpSampling2D(2, name=f'{name}_up{i+1}')(x)
        x = conv_block(x, filters[i], name=f'{name}_dec{i+1}_up')
        x = concatenate([skips[i], x], name=f'{name}_merge{i+1}')
        x = conv_block(x, filters[i], name=f'{name}_dec{i+1}_1')
        x = conv_block(x, filters[i], name=f'{name}_dec{i+1}_2')
    feat = conv_block(x, base_filters, name=f'{name}_feat')
    return models.Model(inp, feat, name=name)


def create_medt_logo(input_size, num_classes, depth=3, n_axial_blocks=2, num_heads=8,
                     base_filters=32, global_downsample=4, patch_grid=(4, 4)):
    """
    Full MedT: Gated Axial-Attention + LoGo (Local-Global).
    input_size = (W, H).
      Global branch: input downsampled by global_downsample -> gated-axial U-Net
                     -> upsampled back. Coarse whole-image context.
      Local branch : input split into patch_grid patches; ONE shared gated-axial
                     U-Net applied to all patches; reassembled. Fine local detail.
      Fuse (add) -> 1x1 conv -> sigmoid.
    NOTE: kernel sizes are fixed from sizes, so input must be a fixed resolution.
    """
    W_in, H_in = input_size[0], input_size[1]
    gh, gw = patch_grid
    ph, pw = H_in // gh, W_in // gw
    gH, gW = H_in // global_downsample, W_in // global_downsample

    inp = Input(shape=(H_in, W_in, 3), name='logo_in')

    # ---- global branch ----
    g = AveragePooling2D(global_downsample, name='global_ds')(inp)
    global_branch = build_gax_unet(gH, gW, depth, n_axial_blocks, num_heads, base_filters, name='global')
    g = global_branch(g)
    g = UpSampling2D(global_downsample, name='global_us')(g)

    # ---- local branch (weight-shared over patches) ----
    patches = Patchify(gh, gw, name='patchify')(inp)
    local_branch = build_gax_unet(ph, pw, depth, n_axial_blocks, num_heads, base_filters, name='local')
    lp = local_branch(patches)
    l = Unpatchify(gh, gw, name='unpatchify')(lp)

    # ---- fuse ----
    fused = Add(name='logo_fuse')([g, l])
    fused = conv_block(fused, base_filters, name='fuse_conv')
    out = Conv2D(num_classes, 1, activation='sigmoid', name='output')(fused)
    return models.Model(inp, out, name=f'MedT_LoGo_d{depth}')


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
except Exception:
    print("Warning: could not register custom objects")


# ======================== Input Size ============================
def get_input_size():
    base_img_path = "D:/Diabiet/training_set/original/images"
    if os.path.exists(base_img_path):
        files = os.listdir(base_img_path)
        if files:
            img = cv2.imread(os.path.abspath(os.path.join(base_img_path, files[0])))
            if img is not None:
                sz = (img.shape[1], img.shape[0])  # (W, H)
                print(f"Auto-detected image size (W,H): {sz}")
                return sz
    raise FileNotFoundError("Cannot read image size from training_set/original/images")

input_size = get_input_size()

# divisibility checks for LoGo + axial kernels
gh, gw = EXPERIMENT_CONFIG['patch_grid']
gds = EXPERIMENT_CONFIG['global_downsample']
np_ = DEPTH - 1
W_in, H_in = input_size
ph, pw = H_in // gh, W_in // gw
gH, gW = H_in // gds, W_in // gds
errs = []
if H_in % gh or W_in % gw: errs.append(f"input {input_size} not divisible by patch_grid {(gh,gw)}")
if H_in % gds or W_in % gds: errs.append(f"input {input_size} not divisible by global_downsample {gds}")
if ph % (2**np_) or pw % (2**np_): errs.append(f"patch {(ph,pw)} not divisible by {2**np_} (depth {DEPTH})")
if gH % (2**np_) or gW % (2**np_): errs.append(f"global {(gH,gW)} not divisible by {2**np_} (depth {DEPTH})")
if errs:
    raise ValueError("LoGo size config invalid:\n  - " + "\n  - ".join(errs))


# ======================== File Path Collection ============================
def get_file_info(data_dir, label_type, cfg, use_augmented=True):
    if not os.path.exists(data_dir): return []
    out = []; folders = []
    if cfg.get('use_original_data', True): folders.append("original")
    if use_augmented and cfg.get('use_augmented_data', True):
        for item in os.listdir(data_dir):
            p = os.path.join(data_dir, item)
            if os.path.isdir(p) and item != "original": folders.append(item)
    for folder in folders:
        img_dir = os.path.join(data_dir, folder, "images")
        lbl_dir = os.path.join(data_dir, folder, label_type)
        if os.path.exists(img_dir) and os.path.exists(lbl_dir):
            for f in os.listdir(img_dir):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    lp = os.path.join(lbl_dir, f)
                    if os.path.exists(lp):
                        out.append({'img': os.path.join(img_dir, f), 'lbl': lp,
                                    'key': f"{folder}_{f}", 'filename': f})
    return out


def collect_filepaths(cfg, data_dir, use_augmented=True):
    wb = {item['key']: {'img': item['img'], 'wb_lbl': item['lbl']}
          for item in get_file_info(data_dir, "woundbed", cfg, use_augmented)}
    gr = {item['key']: {'img': item['img'], 'gr_lbl': item['lbl']}
          for item in get_file_info(data_dir, "granulation", cfg, use_augmented)}
    print(f"  {data_dir}: woundbed={len(wb)} granulation={len(gr)}")
    final = []
    if cfg['target'] == 'both':
        for key in wb:
            if key in gr:
                final.append((wb[key]['img'], wb[key]['wb_lbl'], gr[key]['gr_lbl']))
    elif cfg['target'] == 'wound_bed':
        for key, d in wb.items(): final.append((d['img'], d['wb_lbl'], None))
    elif cfg['target'] == 'granulation':
        for key, d in gr.items(): final.append((d['img'], d['gr_lbl'], None))
    print(f"  collected {len(final)} paths")
    return final


# ======================== Data Generator ============================
class SegmentationDataGenerator(Sequence):
    def __init__(self, file_paths, input_size, target_config, num_classes,
                 batch_size, shuffle=True, **kwargs):
        super().__init__(**kwargs)            # required for multi-worker prefetch
        self.file_paths = file_paths; self.input_size = input_size
        self.target_config = target_config; self.num_classes = num_classes
        self.batch_size = batch_size; self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.file_paths) / self.batch_size))

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.file_paths))
        if self.shuffle: np.random.shuffle(self.indexes)

    def __getitem__(self, index):
        idxs = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        bp = [self.file_paths[k] for k in idxs]
        H, W = self.input_size[1], self.input_size[0]
        X = np.empty((self.batch_size, H, W, 3), dtype=np.float32)
        Y = np.empty((self.batch_size, H, W, self.num_classes), dtype=np.float32)
        for i, (img_path, lbl1, lbl2) in enumerate(bp):
            img = cv2.imread(img_path)
            if img is None: continue
            img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), self.input_size)
            X[i,] = preprocess_input(img_to_array(img))
            if self.target_config['target'] in ['wound_bed', 'granulation']:
                lb = cv2.imread(lbl1, cv2.IMREAD_GRAYSCALE)
                if lb is None: continue
                lb = cv2.resize(lb, self.input_size)
                Y[i,] = np.expand_dims((lb > 127).astype(np.float32), -1)
            else:
                wbm = cv2.imread(lbl1, cv2.IMREAD_GRAYSCALE)
                grm = cv2.imread(lbl2, cv2.IMREAD_GRAYSCALE)
                if wbm is None or grm is None: continue
                wbm = cv2.resize(wbm, self.input_size); grm = cv2.resize(grm, self.input_size)
                Y[i,] = np.stack([(wbm > 127).astype(np.float32),
                                  (grm > 127).astype(np.float32)], -1)
        return X, Y


# ======================== Collect Data ============================
print("\n--- Training data ---")
train_paths = collect_filepaths(EXPERIMENT_CONFIG, training_set_dir, use_augmented=True)
if not train_paths: raise ValueError("No training paths")
np.random.shuffle(train_paths)

print("\n--- Validation data ---")
val_paths = collect_filepaths(EXPERIMENT_CONFIG, validation_set_dir, use_augmented=False)
if not val_paths: raise ValueError("No validation paths")

all_filepaths = train_paths + val_paths
print(f"\nTrain {len(train_paths)}  Val {len(val_paths)} (separate validation_set, no leakage)")

BATCH_SIZE = EXPERIMENT_CONFIG['batch_size']
train_generator = SegmentationDataGenerator(train_paths, input_size, EXPERIMENT_CONFIG, NUM_CLASSES, BATCH_SIZE, True)
val_generator   = SegmentationDataGenerator(val_paths,   input_size, EXPERIMENT_CONFIG, NUM_CLASSES, BATCH_SIZE, False)
print(f"Train batches {len(train_generator)}  Val batches {len(val_generator)}")


# ======================== Build Model ============================
print(f"\nBuilding MedT-LoGo (depth {DEPTH})...")
model = create_medt_logo(
    input_size, NUM_CLASSES,
    depth=DEPTH,
    n_axial_blocks=EXPERIMENT_CONFIG['n_axial_blocks'],
    num_heads=EXPERIMENT_CONFIG['num_heads'],
    base_filters=EXPERIMENT_CONFIG['base_filters'],
    global_downsample=EXPERIMENT_CONFIG['global_downsample'],
    patch_grid=EXPERIMENT_CONFIG['patch_grid'],
)
print(f"Params: {model.count_params():,}")
print(f"  global branch on {gH}x{gW} (bottleneck {gH//2**np_})")
print(f"  local  branch: {gh*gw} patches of {ph}x{pw} (bottleneck {ph//2**np_}), weight-shared")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss=combined_loss,
    metrics=[tf.keras.metrics.BinaryAccuracy(name='accuracy'),
             dice_coef, iou_coef,
             tf.keras.metrics.Precision(name='precision'),
             tf.keras.metrics.Recall(name='recall')]
)
print("Compiled.")
model.summary()


# ======================== Output Dir ============================
data_type = []
if EXPERIMENT_CONFIG['use_original_data']:  data_type.append("original")
if EXPERIMENT_CONFIG['use_augmented_data']: data_type.append("augmented")
data_type_str = "_".join(data_type)
exp_name = f"MedT_LoGo_d{DEPTH}_{EXPERIMENT_CONFIG['target']}_{NUM_CLASSES}ch_{data_type_str}"
base_output_dir = (f"D:/Diabiet/Single-label experiment 2/V3/MedT_LoGo_d{DEPTH}"if NUM_CLASSES == 1 else f"D:/Diabiet/Multi-label Experiment 2/V3/MedT_LoGo_d{DEPTH}")
experiment_dir = os.path.join(base_output_dir, exp_name)
os.makedirs(experiment_dir, exist_ok=True)
print(f"\nOutput dir: {experiment_dir}")


# ======================== Callbacks ============================
class CustomMetrics(Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs and epoch % 10 == 0:
            va = logs.get('val_accuracy'); vd = logs.get('val_dice_coef')
            if va is not None:
                print(f"\n--- Epoch {epoch} --- val_acc={va:.4f}" +
                      (f"  val_dice={vd:.4f}" if vd is not None else ""))

early_stopping = EarlyStopping(monitor='val_loss', patience=25, verbose=1, mode='min', restore_best_weights=True)
checkpoint_path = os.path.join(experiment_dir, "best_model_weights.keras")
model_checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, mode='min', verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7, verbose=1)


# ======================== Train ============================
print(f"\n{'='*64}\nTraining MedT-LoGo depth {DEPTH}\n{'='*64}")
try:
    history = model.fit(
        train_generator,
        epochs=EXPERIMENT_CONFIG['epochs'],
        validation_data=val_generator,
        callbacks=[CustomMetrics(), early_stopping, model_checkpoint, reduce_lr],
        verbose=1,
        workers=4, use_multiprocessing=False, max_queue_size=10,
    )
    print("Training done.")
except Exception as e:
    print(f"Training failed: {e}")
    raise


# ======================== Save ============================
final_model_path = os.path.join(experiment_dir, f"medt_logo_d{DEPTH}_final.keras")
model.save(final_model_path)
print(f"Saved: {final_model_path}")

with open(os.path.join(experiment_dir, "experiment_config.json"), 'w', encoding='utf-8') as f:
    json.dump({
        'model_type': 'MedT (FULL): Gated Axial-Attention + LoGo (Local-Global)',
        'attention': 'Gated axial attention (relative pos encoding + 4 learnable gates G_Q,G_K,G_V1,G_V2)',
        'architecture': 'Dual-branch LoGo: global (downsampled whole image) + local (shared U-Net over patches), fused by addition',
        'depth': DEPTH,
        'n_axial_blocks': EXPERIMENT_CONFIG['n_axial_blocks'],
        'num_heads': EXPERIMENT_CONFIG['num_heads'],
        'base_filters': EXPERIMENT_CONFIG['base_filters'],
        'global_downsample': EXPERIMENT_CONFIG['global_downsample'],
        'patch_grid': list(EXPERIMENT_CONFIG['patch_grid']),
        'target': EXPERIMENT_CONFIG['target'],
        'output_channels': NUM_CLASSES, 'class_names': CLASS_NAMES,
        'input_size': input_size,
        'train_samples': len(train_paths), 'val_samples': len(val_paths),
        'batch_size': BATCH_SIZE, 'loss_function': 'Combined (BCE + Dice)',
        'optimizer': 'Adam', 'learning_rate': 0.0001,
    }, f, ensure_ascii=False, indent=2)


# ======================== Plot ============================
plt.figure(figsize=(18, 12))
def _plot(pos, keys, title, ylabel, logy=False):
    plt.subplot(2, 3, pos)
    for label, key in keys:
        if key in history.history: plt.plot(history.history[key], label=label, linewidth=2)
    if logy: plt.yscale('log')
    plt.title(f'MedT-LoGo d{DEPTH} - {title}', fontweight='bold')
    plt.xlabel('Epoch'); plt.ylabel(ylabel); plt.legend(); plt.grid(True, alpha=0.3)
_plot(1, [('Train Loss','loss'),('Val Loss','val_loss')], 'Loss', 'Loss')
_plot(2, [('Train Acc','accuracy'),('Val Acc','val_accuracy')], 'Accuracy', 'Accuracy')
_plot(3, [('Train Dice','dice_coef'),('Val Dice','val_dice_coef')], 'Dice', 'Dice')
_plot(4, [('Train IoU','iou_coef'),('Val IoU','val_iou_coef')], 'IoU', 'IoU')
_plot(5, [('Train P','precision'),('Val P','val_precision'),
          ('Train R','recall'),('Val R','val_recall')], 'Precision & Recall', 'Value')
_plot(6, [('LR','lr')], 'Learning Rate', 'LR', logy=True)
plt.tight_layout()
plt.savefig(os.path.join(experiment_dir, f'medt_logo_d{DEPTH}_results.png'), dpi=300, bbox_inches='tight')
plt.close()

with open(os.path.join(experiment_dir, 'training_history.json'), 'w', encoding='utf-8') as f:
    json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, ensure_ascii=False, indent=2)

print(f"\n{'='*64}\nMedT-LoGo depth {DEPTH} complete. Output: {experiment_dir}\n{'='*64}\n")