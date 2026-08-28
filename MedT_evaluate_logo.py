import os
import cv2
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import Layer, Conv2D, BatchNormalization
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input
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
#  CUSTOM LAYERS — must match MedT_LoGo_train.py EXACTLY (gated axial + LoGo).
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


# ======================== Configuration ============================
EVAL_CONFIG = {
    'model_path': r"D:\Diabiet\Single-label experiment 2\V2\MedT_LoGo_d5\MedT_LoGo_d5_granulation_1ch_original_augmented\best_model_weights.keras",
    'output_channels': 1,
    'threshold': 0.3,
    'test_data_path': r"D:\Diabiet\test_set\images",
    'test_label_paths': {
        'wound_bed': r"D:\Diabiet\test_set\woundbed",
        'granulation': r"D:\Diabiet\test_set\granulation"
    }
}

# Class name -> channel index. Match this to the model you are evaluating:
# Single class - Wound Bed:    CLASS_NAMES = {0: 'wound_bed'}
# Single class - Granulation:  CLASS_NAMES = {0: 'granulation'}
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
print(f"MedT-LoGo Evaluation")
print(f"{'='*60}")
print(f"  Model: {EVAL_CONFIG['model_path']}")
print(f"  Output channels: {EVAL_CONFIG['output_channels']}")
print(f"  Threshold: {EVAL_CONFIG['threshold']}")
print(f"  Classes: {CLASS_NAMES}")
print(f"{'='*60}\n")


# ======================== Metrics ============================
def calculate_metrics(y_true, y_pred, threshold=0.5):
    yp = (y_pred > threshold).astype(np.uint8)
    yt = (y_true > threshold).astype(np.uint8)
    inter = np.logical_and(yt, yp); union = np.logical_or(yt, yp)
    tp = np.sum(inter); fp = np.sum(yp) - tp; fn = np.sum(yt) - tp
    iou = tp / np.sum(union) if np.sum(union) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {'IOU': float(iou), 'F1': float(f1), 'Precision': float(precision), 'Recall': float(recall)}


# ======================== Model Complexity (FIXED for nested LoGo branches) ============================
def get_model_complexity(model):
    """Params (exact) + approximate conv-only FLOPs.
    Recurses into nested Models (global/local branches) and reads each Conv2D's
    actual output shape, so the LoGo branch structure is handled. NOTE: this is
    an APPROXIMATION - it counts convolutions only (attention/dense excluded),
    and the weight-shared local branch is counted once (not x16 patches)."""
    total_params = model.count_params() / 1e6
    flops = 0
    def visit(m):
        nonlocal flops
        for layer in getattr(m, 'layers', []):
            if isinstance(layer, tf.keras.Model):
                visit(layer)
            elif isinstance(layer, tf.keras.layers.Conv2D):
                try:
                    out = layer.output.shape
                    oh, ow = out[1], out[2]
                    ic = layer.input.shape[-1]
                    kh, kw = layer.kernel_size
                    if None not in (oh, ow, ic):
                        flops += 2 * oh * ow * ic * kh * kw * layer.filters
                except Exception:
                    pass
    visit(model)
    return total_params, flops / 1e9


# ======================== Label Loading ============================
def find_label_file(base_name, label_dir):
    if not os.path.exists(label_dir):
        return None
    for cand in [f"{base_name}_GT.png", f"{base_name}_gt.png",
                 f"{base_name}_label.png", f"{base_name}.png"]:
        p = os.path.join(label_dir, cand)
        if os.path.exists(p):
            return p
    return None


# ======================== Compatibility Loader ============================
def load_model_compat(model_path, custom_objects=None, compile=False):
    import shutil
    is_h5 = False
    try:
        with open(model_path, 'rb') as f:
            if f.read(4) == b'\x89HDF':
                is_h5 = True
    except Exception as e:
        print(f"Warning reading header: {e}")
    if is_h5 and model_path.lower().endswith('.keras'):
        temp_h5 = os.path.join(os.path.dirname(model_path), f"temp_compat_{os.path.basename(model_path)}.h5")
        try:
            shutil.copy(model_path, temp_h5)
            return keras.models.load_model(temp_h5, custom_objects=custom_objects, compile=compile)
        finally:
            if os.path.exists(temp_h5):
                try: os.remove(temp_h5)
                except Exception as e: print(f"Warning cleaning temp: {e}")
    return keras.models.load_model(model_path, custom_objects=custom_objects, compile=compile)


# ======================== Main Evaluation ============================
def evaluate_model(model_path, test_data_path, test_label_paths, output_channels, threshold=0.5):
    print("Loading MedT-LoGo model...")
    try:
        model = load_model_compat(model_path, custom_objects=custom_objects, compile=False)
        print("Model loaded.")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

    input_size = (model.input.shape[2], model.input.shape[1])
    print(f"Model input (W,H): {input_size}")
    output_shape = model.output.shape
    detected_channels = output_shape[-1]
    print(f"Model output channels: {detected_channels}")
    if detected_channels is not None and output_channels != detected_channels:
        print(f"Using model's actual output channels: {detected_channels}")
        output_channels = detected_channels

    print("\nComputing complexity...")
    try:
        params_m, flops_g = get_model_complexity(model)
        print(f"  Params(M): {params_m:.2f}")
        print(f"  FLOPs(G, approx conv-only): {flops_g:.2f}")
    except Exception as e:
        print(f"  FLOPs error: {e}")
        params_m = model.count_params() / 1e6; flops_g = 0
        print(f"  Params only: {params_m:.2f}M")

    print("\nMeasuring inference time...")
    dummy = np.random.random((1, input_size[1], input_size[0], 3)).astype(np.float32)
    for _ in range(10):
        _ = model.predict(dummy, verbose=0)
    times = []
    for _ in range(100):
        t = time.time(); _ = model.predict(dummy, verbose=0); times.append((time.time() - t) * 1000)
    inf_time = float(np.mean(times))
    print(f"  Avg inference time(ms): {inf_time:.2f}")

    if not os.path.exists(test_data_path):
        print(f"Error: test path missing: {test_data_path}"); return None
    test_images = [f for f in os.listdir(test_data_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))]
    print(f"\nFound {len(test_images)} test images")
    if not test_images:
        print("Error: no test images"); return None

    if output_channels == 1:
        results = evaluate_single_channel(model, test_images, test_data_path, test_label_paths, input_size, threshold)
    else:
        results = evaluate_multi_label(model, test_images, test_data_path, test_label_paths, input_size, threshold)
    if results is None:
        print("Evaluation failed"); return None

    save_results(results, model_path, params_m, flops_g, inf_time, output_channels, threshold)
    return results


# ======================== Single Channel Evaluation (LABEL-DIR BUG FIXED) ============================
def evaluate_single_channel(model, test_images, test_data_path, test_label_paths, input_size, threshold):
    print("\n" + "="*60 + "\nSingle Channel Evaluation\n" + "="*60)

    # FIX: choose the label dir that matches the class this model predicts
    # (CLASS_NAMES[0]), NOT just the first existing directory. The old code
    # picked whichever path existed first, so a granulation model could be
    # wrongly scored against wound_bed labels.
    target_class = CLASS_NAMES[0]
    label_dir = test_label_paths.get(target_class)
    if label_dir is None or not os.path.exists(label_dir):
        print(f"No label directory for target class '{target_class}'.")
        print("Available label paths:")
        for name, path in test_label_paths.items():
            print(f"  {name}: {path} - {'exists' if os.path.exists(path) else 'MISSING'}")
        return None
    print(f"Target class: {target_class}  |  label dir: {label_dir}")

    metrics_sum = {'IOU': 0, 'F1': 0, 'Precision': 0, 'Recall': 0}
    individual_results = []; total = 0

    for img_name in test_images:
        try:
            base = os.path.splitext(img_name)[0]
            label_path = find_label_file(base, label_dir)
            if label_path is None:
                print(f"Label not found for {img_name}, skip"); continue
            img = preprocess_input(img_to_array(
                load_img(os.path.join(test_data_path, img_name), target_size=(input_size[1], input_size[0]))))
            label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            if label is None:
                print(f"Cannot read label for {img_name}, skip"); continue
            label = (cv2.resize(label, input_size, interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)

            t = time.time()
            pred = model.predict(np.expand_dims(img, 0), verbose=0)[0, :, :, 0]
            inf_t = (time.time() - t) * 1000

            m = calculate_metrics(label, pred, threshold)
            for k in metrics_sum: metrics_sum[k] += m[k]
            total += 1
            individual_results.append({'image_name': img_name, 'inference_time': inf_t, **m})
            print(f"{img_name}: IOU={m['IOU']:.4f}, F1={m['F1']:.4f}")
        except Exception as e:
            print(f"Error {img_name}: {e}"); continue

    if total == 0:
        print("No images processed"); return None
    avg = {k: v/total for k, v in metrics_sum.items()}
    print(f"\nProcessed {total}/{len(test_images)}")
    for k, v in avg.items(): print(f"  {k}: {v:.4f}")
    return {'type': 'single_channel', 'class_name': target_class,
            'total_images': total, 'avg_metrics': avg, 'individual_results': individual_results}


# ======================== Multi-Label Evaluation ============================
def evaluate_multi_label(model, test_images, test_data_path, test_label_paths, input_size, threshold):
    print("\n" + "="*60 + "\nMulti-Label Evaluation (independent channels)\n" + "="*60)
    results_by_class = {}

    for channel_id, class_name in CLASS_NAMES.items():
        print(f"\n--- Channel {channel_id}: {class_name} ---")
        label_dir = test_label_paths.get(class_name)
        if label_dir is None or not os.path.exists(label_dir):
            print(f"Label dir for {class_name} missing, skip"); continue
        print(f"Label dir: {label_dir}")

        metrics_sum = {'IOU': 0, 'F1': 0, 'Precision': 0, 'Recall': 0}
        individual_results = []; total = 0
        for img_name in test_images:
            try:
                base = os.path.splitext(img_name)[0]
                label_path = find_label_file(base, label_dir)
                if label_path is None:
                    continue
                img = preprocess_input(img_to_array(
                    load_img(os.path.join(test_data_path, img_name), target_size=(input_size[1], input_size[0]))))
                label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
                if label is None:
                    continue
                label = (cv2.resize(label, input_size, interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)

                t = time.time()
                pred_full = model.predict(np.expand_dims(img, 0), verbose=0)[0]
                inf_t = (time.time() - t) * 1000
                if channel_id >= pred_full.shape[-1]:
                    print(f"Channel {channel_id} out of range, skip"); continue
                pred_channel = pred_full[:, :, channel_id]

                m = calculate_metrics(label, pred_channel, threshold)
                for k in metrics_sum: metrics_sum[k] += m[k]
                total += 1
                individual_results.append({'image_name': img_name, 'inference_time': inf_t, **m})
                print(f"{img_name}: IOU={m['IOU']:.4f}, F1={m['F1']:.4f}")
            except Exception as e:
                print(f"Error {img_name}: {e}"); continue

        if total == 0:
            print(f"No images processed for {class_name}"); continue
        avg = {k: v/total for k, v in metrics_sum.items()}
        results_by_class[class_name] = {'channel_id': channel_id, 'total_images': total,
                                        'avg_metrics': avg, 'individual_results': individual_results}
        print(f"\n{class_name} (ch {channel_id}) averages:")
        for k, v in avg.items(): print(f"  {k}: {v:.4f}")

    if not results_by_class:
        print("No classes processed"); return None
    return {'type': 'multi_label', 'results_by_class': results_by_class}


# ======================== Save Results ============================
def save_results(results, model_path, params_m, flops_g, inf_time, output_channels, threshold):
    output_dir = os.path.join(os.path.dirname(model_path), "evaluation")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nSaving to: {output_dir}")
    if results['type'] == 'single_channel':
        save_single_channel_results(results, output_dir, params_m, flops_g, inf_time, threshold)
    else:
        save_multi_label_results(results, output_dir, params_m, flops_g, inf_time, threshold)


def save_single_channel_results(results, output_dir, params_m, flops_g, inf_time, threshold):
    cname = results.get('class_name', 'single')
    txt_path = os.path.join(output_dir, "evaluation_results.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("========= MedT-LoGo Single Channel Evaluation =========\n")
        f.write(f"Model Type: MedT-LoGo\nClass: {cname}\n")
        f.write(f"Total Images: {results['total_images']}\n")
        f.write(f"Parameters(M): {params_m:.2f}\nFLOPs(G, approx conv-only): {flops_g:.2f}\n")
        f.write(f"Inference Time(ms): {inf_time:.2f}\nThreshold: {threshold}\n\n")
        f.write("Average Metrics:\n")
        for m, v in results['avg_metrics'].items(): f.write(f"  {m}: {v:.4f}\n")
        f.write("\n========= Individual =========\n")
        for r in results['individual_results']:
            f.write(f"\n{r['image_name']}:\n  Inference(ms): {r['inference_time']:.2f}\n")
            f.write(f"  IOU: {r['IOU']:.4f}\n  F1: {r['F1']:.4f}\n")
            f.write(f"  Precision: {r['Precision']:.4f}\n  Recall: {r['Recall']:.4f}\n")
    csv_path = os.path.join(output_dir, "individual_results.csv")
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("image_name,inference_time,IOU,F1,Precision,Recall\n")
        for r in results['individual_results']:
            f.write(f"{r['image_name']},{r['inference_time']:.2f},{r['IOU']:.4f},{r['F1']:.4f},{r['Precision']:.4f},{r['Recall']:.4f}\n")
    json_path = os.path.join(output_dir, "evaluation_summary.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'model_type': 'MedT-LoGo', 'evaluation_mode': 'single_channel',
                   'class_name': cname, 'threshold': threshold,
                   'model_complexity': {'parameters_m': params_m, 'flops_g_approx': flops_g, 'inference_time_ms': inf_time},
                   'total_images': results['total_images'], 'avg_metrics': results['avg_metrics']},
                  f, ensure_ascii=False, indent=2)
    print(f"  TXT: {txt_path}\n  CSV: {csv_path}\n  JSON: {json_path}")


def save_multi_label_results(results, output_dir, params_m, flops_g, inf_time, threshold):
    for class_name, cr in results['results_by_class'].items():
        class_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        cid = cr['channel_id']
        txt_path = os.path.join(class_dir, f"evaluation_results_{class_name}.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"========= {class_name.upper()} (Channel {cid}) =========\n")
            f.write(f"Model Type: MedT-LoGo\nEvaluation Mode: Multi-Label\n")
            f.write(f"Prediction: independent channel sigmoid + threshold\n")
            f.write(f"Total Images: {cr['total_images']}\n")
            f.write(f"Parameters(M): {params_m:.2f}\nFLOPs(G, approx conv-only): {flops_g:.2f}\n")
            f.write(f"Inference Time(ms): {inf_time:.2f}\nThreshold: {threshold}\n\n")
            f.write("Average Metrics:\n")
            for m, v in cr['avg_metrics'].items(): f.write(f"  {m}: {v:.4f}\n")
            f.write("\n========= Individual =========\n")
            for r in cr['individual_results']:
                f.write(f"\n{r['image_name']}:\n  Inference(ms): {r['inference_time']:.2f}\n")
                f.write(f"  IOU: {r['IOU']:.4f}\n  F1: {r['F1']:.4f}\n")
                f.write(f"  Precision: {r['Precision']:.4f}\n  Recall: {r['Recall']:.4f}\n")
        csv_path = os.path.join(class_dir, f"individual_results_{class_name}.csv")
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("image_name,inference_time,IOU,F1,Precision,Recall\n")
            for r in cr['individual_results']:
                f.write(f"{r['image_name']},{r['inference_time']:.2f},{r['IOU']:.4f},{r['F1']:.4f},{r['Precision']:.4f},{r['Recall']:.4f}\n")
        print(f"  {class_name}: {txt_path}")
    json_path = os.path.join(output_dir, "evaluation_summary.json")
    summary = {'model_type': 'MedT-LoGo', 'evaluation_mode': 'multi_label',
               'prediction_method': 'independent_sigmoid_with_threshold', 'threshold': threshold,
               'model_complexity': {'parameters_m': params_m, 'flops_g_approx': flops_g, 'inference_time_ms': inf_time},
               'results_by_class': {}}
    for class_name, cr in results['results_by_class'].items():
        summary['results_by_class'][class_name] = {'channel_id': cr['channel_id'],
            'total_images': cr['total_images'], 'avg_metrics': cr['avg_metrics']}
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  JSON Summary: {json_path}")


# ======================== Run ============================
if __name__ == "__main__":
    print(f"\n{'='*60}\nStarting MedT-LoGo Evaluation\n{'='*60}\n")
    try:
        results = evaluate_model(
            EVAL_CONFIG['model_path'], EVAL_CONFIG['test_data_path'],
            EVAL_CONFIG['test_label_paths'], EVAL_CONFIG['output_channels'],
            EVAL_CONFIG['threshold'])
        print(f"\n{'='*60}\n{'Evaluation Complete' if results else 'Evaluation Failed'}\n{'='*60}")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback; traceback.print_exc()