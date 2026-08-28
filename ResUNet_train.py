import os
import json
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.layers import Input, Conv2D, Conv2DTranspose, MaxPooling2D, UpSampling2D, concatenate, BatchNormalization, Activation
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.utils import Sequence # Import Keras Sequence
import matplotlib.pyplot as plt
import datetime
from tqdm import tqdm
import tensorflow as tf
tf.keras.backend.clear_session()
import sys
# Fix Windows encoding issue
if sys.platform == "win32":
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# ======================== GPU Detection & Configuration ============================
print(f"\n{'='*60}")
print("💻 Hardware & TensorFlow Configuration Check")
CORRECT_CUDA_PATH = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2"
CORRECT_CUDNN_BIN_PATH = os.path.join(CORRECT_CUDA_PATH, "bin")

os.environ['CUDA_PATH'] = CORRECT_CUDA_PATH
os.environ['PATH'] = CORRECT_CUDNN_BIN_PATH + os.pathsep + os.environ['PATH']
# 1. Detect available GPU devices
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Set memory growth to avoid OOM errors
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        
        # Report detected GPU count and names
        print(f"✅ Successfully detected {len(gpus)} GPU device(s):")
        for i, gpu in enumerate(gpus):
            print(f"  - GPU {i}: {gpu.name}")

    except RuntimeError as e:
        # Memory growth must be set at startup
        print(f"⚠️ GPU configuration failed: {e}")
        print("Will use CPU for training.")
else:
    print("❌ No GPU detected, will use CPU for training.")

# 2. Report TensorFlow version
print(f"TensorFlow version: {tf.__version__}")
print(f"{'='*60}\n")

# ======================== Experiment Configuration ============================
EXPERIMENT_CONFIG = {
    'target': 'granulation', # 'wound_bed' or 'granulation' or 'both'
    'output_channels': 1, # Single class only needs 1 output channel
    'use_original_data': True, # Use original data
    'use_augmented_data': True, # Use augmented data
    'batch_size': 4, # Batch size configuration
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
print(f"Training Configuration")
print(f"Target class: {EXPERIMENT_CONFIG['target']}")
print(f"Output channels: {NUM_CLASSES}")
print(f"Class names: {CLASS_NAMES}")
print(f"Use original data: {EXPERIMENT_CONFIG['use_original_data']}")
print(f"Use augmented data: {EXPERIMENT_CONFIG['use_augmented_data']}")
print(f"{'='*60}\n")

# ======================== Data Path Configuration ============================
training_set_dir = "D:/Diabiet/training_set"
validation_set_dir = "D:/Diabiet/validation_set"

print("Checking data folders...")
if os.path.exists(training_set_dir):
    print("✅ Training set data directory is available")
else:
    print("❌ Training set data directory is missing!")
if os.path.exists(validation_set_dir):
    print("✅ Validation set data directory is available")
else:
    print("❌ Validation set data directory is missing!")

# ======================== Get Image Size ============================
def get_input_size():
    base_img_path = "D:/Diabiet/training_set/original/images"
    if os.path.exists(base_img_path):
        sample_files = os.listdir(base_img_path)
        if sample_files:
            sample_path = os.path.abspath(os.path.join(base_img_path, sample_files[0]))
            sample_image = cv2.imread(sample_path)
            if sample_image is not None:
                input_size = (sample_image.shape[1], sample_image.shape[0])
                print(f"Auto-detected image size: {input_size}")
                return input_size
    raise FileNotFoundError("Unable to get image size from D:/Diabiet/training_set/original/images")

input_size = get_input_size()

# ======================== File Path Collection Functions ============================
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
                        key = f"{folder}_{img_file}"
                        file_paths.append({
                            'img': img_path,
                            'lbl': lbl_path,
                            'key': key,
                            'filename': img_file
                        })
    return file_paths

def collect_filepaths(config, data_dir, use_augmented=True):
    wound_bed_data = {}

    print(f"Collecting wound bed data from {data_dir}...")
    wb_files = get_file_info(data_dir, "woundbed", config, use_augmented=use_augmented)
    for item in wb_files:
        wound_bed_data[item['key']] = {
            'img': item['img'],
            'wb_lbl': item['lbl']
        }
    print(f"  → Wound bed data: {len(wb_files)} samples")

    granulation_data = {}

    print(f"Collecting granulation tissue data from {data_dir}...")
    gr_files = get_file_info(data_dir, "granulation", config, use_augmented=use_augmented)
    for item in gr_files:
        granulation_data[item['key']] = {
            'img': item['img'],
            'gr_lbl': item['lbl']
        }
    print(f"  → Granulation tissue data: {len(gr_files)} samples")

    final_list = []

    if config['target'] == 'both':
        print("\nStarting multi-label data pairing...")
        matched_count = 0
        for key in wound_bed_data.keys():
            if key in granulation_data:
                img_path = wound_bed_data[key]['img']
                wb_lbl_path = wound_bed_data[key]['wb_lbl']
                gr_lbl_path = granulation_data[key]['gr_lbl']
                final_list.append((img_path, wb_lbl_path, gr_lbl_path))
                matched_count += 1
        print(f"✅ Successfully paired: {matched_count} samples")

        if matched_count == 0:
            print("\n⚠️ Warning: No paired data found!")
            print("\nWound bed key examples (first 5):")
            for i, key in enumerate(list(wound_bed_data.keys())[:5]):
                print(f"  {key}")
            print("\nGranulation tissue key examples (first 5):")
            for i, key in enumerate(list(granulation_data.keys())[:5]):
                print(f"  {key}")

    elif config['target'] == 'wound_bed':
        print(f"\nSingle-class mode (Wound Bed): {len(wound_bed_data)} samples")
        for key, data in wound_bed_data.items():
            final_list.append((data['img'], data['wb_lbl'], None))

    elif config['target'] == 'granulation':
        print(f"\nSingle-class mode (Granulation Tissue): {len(granulation_data)} samples")
        for key, data in granulation_data.items():
            final_list.append((data['img'], data['gr_lbl'], None))

    print(f"\nTotal collected: {len(final_list)} data paths")
    return final_list

# ======================== Data Generator Class ============================

class SegmentationDataGenerator(Sequence):
    """
    Custom data generator for segmentation tasks.
    Implements on-the-fly loading during training for memory efficiency.
    """
    def __init__(self, file_paths, input_size, target_config, num_classes, batch_size, shuffle=True):
        self.file_paths = file_paths # Format: [(img_path, lbl1_path, lbl2_path)]
        self.input_size = input_size # (W, H)
        self.target_config = target_config
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        """Return number of batches per epoch"""
        return int(np.floor(len(self.file_paths) / self.batch_size))

    def on_epoch_end(self):
        """Update indexes at end of each epoch"""
        self.indexes = np.arange(len(self.file_paths))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)

    def __getitem__(self, index):
        """Generate one batch of data"""
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        batch_paths = [self.file_paths[k] for k in indexes]

        H, W = self.input_size[1], self.input_size[0]
        X = np.empty((self.batch_size, H, W, 3), dtype=np.float32)
        Y = np.empty((self.batch_size, H, W, self.num_classes), dtype=np.float32)

        for i, paths in enumerate(batch_paths):
            img_path, lbl1_path, lbl2_path = paths # lbl1: primary label (WB/GR), lbl2: GR (if target='both')

            # --- Image processing ---
            img = cv2.imread(img_path)
            if img is None: continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.input_size)
            img_array = img_to_array(img)
            X[i,] = preprocess_input(img_array)

            # --- Label processing ---
            if self.target_config['target'] in ['wound_bed', 'granulation']:
                # Single class mode
                label = cv2.imread(lbl1_path, cv2.IMREAD_GRAYSCALE)
                if label is None: continue
                label = cv2.resize(label, self.input_size)
                label_binary = (label > 127).astype(np.float32)
                Y[i,] = np.expand_dims(label_binary, axis=-1)

            elif self.target_config['target'] == 'both':
                # Multi-label mode (lbl1=WB, lbl2=GR)
                # 1. Wound Bed
                wb_label = cv2.imread(lbl1_path, cv2.IMREAD_GRAYSCALE)
                # 2. Granulation
                gr_label = cv2.imread(lbl2_path, cv2.IMREAD_GRAYSCALE)

                if wb_label is None or gr_label is None: continue

                wb_label = cv2.resize(wb_label, self.input_size)
                gr_label = cv2.resize(gr_label, self.input_size)

                wb_binary = (wb_label > 127).astype(np.float32)
                gr_binary = (gr_label > 127).astype(np.float32)

                Y[i,] = np.stack([wb_binary, gr_binary], axis=-1)
        return X, Y


# ======================== Model Definition ============================
def residual_block(x, filters, kernel_size=(3, 3)):
    res = x
    x = Conv2D(filters, kernel_size, activation=None, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters, kernel_size, activation=None, padding='same')(x)
    if res.shape[-1] != x.shape[-1]:
        res = Conv2D(filters, (1, 1), activation=None, padding='same')(res)
    x = layers.add([x, res])
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x

def create_model(input_size, num_classes):
    """
    Create segmentation model
    - num_classes = 1: Single class (sigmoid)
    - num_classes = 2: Multi-label (sigmoid)
    """
    inputs = Input(shape=(input_size[0], input_size[1], 3))

    # Encoder
    conv1 = residual_block(inputs, 32, kernel_size=(3, 3))
    pool1 = MaxPooling2D((2, 2))(conv1)

    conv2 = residual_block(pool1, 64, kernel_size=(3, 3))
    pool2 = MaxPooling2D((2, 2))(conv2)

    # Center
    conv3 = residual_block(pool2, 128, kernel_size=(3, 3))

    # Decoder
    up2 = UpSampling2D((2, 2))(conv3)
    concat2 = concatenate([conv2, up2], axis=-1)
    conv4 = residual_block(concat2, 64)

    up3 = UpSampling2D((2, 2))(conv4)
    concat3 = concatenate([conv1, up3], axis=-1)
    conv5 = residual_block(concat3, 32)

    # Output layer - uniformly use sigmoid
    outputs = Conv2D(num_classes, (1, 1), activation='sigmoid', name='output')(conv5)

    model = models.Model(inputs, outputs)
    return model



# ======================== Loss Functions and Metrics ============================

def dice_loss(y_true, y_pred, smooth=1e-6):
    """Dice Loss"""
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def combined_loss(y_true, y_pred):
    """Combined Loss: BCE + Dice Loss"""
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return bce + dice


def dice_coef(y_true, y_pred, smooth=1e-6):
    """Dice Coefficient (Metric)"""
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def iou_coef(y_true, y_pred, smooth=1e-6):
    """Intersection over Union (Metric)"""
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


# Register custom objects
custom_objects = {
    "combined_loss": combined_loss,
    "dice_loss": dice_loss,
    "dice_coef": dice_coef,
    "iou_coef": iou_coef
}

try:
    keras.utils.get_custom_objects().update(custom_objects)
except:
    pass

# ======================== Load Data (Using Generator) ============================
# Collect training data (with augmented data from training_set)
print("\n--- Collecting Training Data ---")
train_paths = collect_filepaths(EXPERIMENT_CONFIG, training_set_dir, use_augmented=True)

if not train_paths:
    raise ValueError("No training file paths collected successfully")

# Randomly shuffle path list
np.random.shuffle(train_paths)

# Collect validation data (only original data from validation_set, no augmentation)
print("\n--- Collecting Validation Data ---")
val_paths = collect_filepaths(EXPERIMENT_CONFIG, validation_set_dir, use_augmented=False)

if not val_paths:
    raise ValueError("No validation file paths collected successfully")

all_filepaths = train_paths + val_paths
print(f"\nTotal collected: {len(all_filepaths)} data paths")
print(f"Training set size: {len(train_paths)}, Validation set size: {len(val_paths)}")
print(f"(Using separate validation_set to avoid data leakage)")

# Create Data Generator
BATCH_SIZE = EXPERIMENT_CONFIG['batch_size']

train_generator = SegmentationDataGenerator(
    file_paths=train_paths,
    input_size=input_size,
    target_config=EXPERIMENT_CONFIG,
    num_classes=NUM_CLASSES,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_generator = SegmentationDataGenerator(
    file_paths=val_paths,
    input_size=input_size,
    target_config=EXPERIMENT_CONFIG,
    num_classes=NUM_CLASSES,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print(f"Training Generator ready, {len(train_generator)} batches per epoch")
print(f"Validation Generator ready, {len(val_generator)} batches per epoch")


# ======================== Create ResUNet Model (Keep original function) ============================
model = create_model(
    input_size=input_size,
    num_classes=NUM_CLASSES
)

print(f"✅ ResUNet 4-layer model created successfully")

# Compile model
model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss=combined_loss,
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        dice_coef,
        iou_coef,
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall')
    ]
)

print("✅ Model compiled successfully")
model.summary()

# ======================== Output Directory Setup (Keep original logic) ============================
data_type = []
if EXPERIMENT_CONFIG['use_original_data']:
    data_type.append("original")
if EXPERIMENT_CONFIG['use_augmented_data']:
    data_type.append("augmented")
data_type_str = "_".join(data_type)

exp_name = f"{EXPERIMENT_CONFIG['target']}_{NUM_CLASSES}ch_{data_type_str}"
base_output_dir = "D:/Diabiet/Single-label experiment 2/V2/resunet3" if NUM_CLASSES == 1 else "D:/Diabiet/Multi-label Experiment 2/V2/resunet3"
experiment_dir = os.path.join(base_output_dir, exp_name)
os.makedirs(experiment_dir, exist_ok=True)

print(f"\nExperiment output directory: {experiment_dir}")


# ======================== Custom Callbacks (Simplified) ============================
# Since Generator already handles validation data, we can directly use 'val_accuracy' from logs
class CustomMetrics(Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs and epoch % 10 == 0:
            # In standard mode, logs will have 'val_accuracy'
            val_acc = logs.get('val_accuracy')
            if val_acc is not None:
                print(f"  [Custom] Epoch {epoch} Validation Accuracy: {val_acc:.4f}")

# 1. Early stopping
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=25,  # Increased to 30, giving model more chances
    verbose=1,
    mode='min',
    restore_best_weights=True
)
checkpoint_path = os.path.join(experiment_dir, "best_model_weights.keras")
# 2. Model checkpoint
model_checkpoint = ModelCheckpoint(
    filepath=checkpoint_path,
    monitor='val_loss',
    save_best_only=True,
    mode='min',
    verbose=1
)

# 3. Learning rate scheduler (optional)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,        # Reduce learning rate to 50% each time
    patience=10,       # Tolerate 15 epochs without improvement
    min_lr=1e-7,    
    verbose=1
)

# ======================== Start Training (Adjusted model.fit) ============================
print(f"\n🚀 Starting ResUNet 3-layer Training (Using Data Generator)")
print(f"Target: {EXPERIMENT_CONFIG['target']}")
print(f"Output channels: {NUM_CLASSES}")
print(f"Classes: {CLASS_NAMES}")
print(f"Data type: {data_type_str}")
print(f"Batch size: {BATCH_SIZE}")


try:
    # Combine all Callbacks
    callbacks_list = [
        CustomMetrics(),
        early_stopping,
        model_checkpoint,
        reduce_lr # Can be removed if not needed
    ]
    history = model.fit(
        train_generator,
        epochs=EXPERIMENT_CONFIG['epochs'],
        validation_data=val_generator,
        callbacks=callbacks_list,
        verbose=1,
    )
    print("✅ Model training completed")
except Exception as e:
    print(f"Model training failed: {str(e)}")
    raise

# ======================== Save Model ============================
final_model_path = os.path.join(experiment_dir, f"resunet_model_final.keras")

model.save(final_model_path)
print(f"✅ Model saved: {final_model_path}")

# Save experiment configuration
config_path = os.path.join(experiment_dir, "experiment_config.json")
with open(config_path, 'w', encoding='utf-8') as f:
    json.dump({
        'model_type': 'ResUNet_4Layer',
        'target': EXPERIMENT_CONFIG['target'],
        'output_channels': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'input_size': input_size,
        'use_original_data': EXPERIMENT_CONFIG['use_original_data'],
        'use_augmented_data': EXPERIMENT_CONFIG['use_augmented_data'],
        'total_images': len(all_filepaths),
        'train_batches': len(train_generator),
        'val_batches': len(val_generator),
        'epochs': EXPERIMENT_CONFIG['epochs'],
        'batch_size': BATCH_SIZE,
        'loss_function': 'Combined Loss (BCE + Dice)',
        'activation': 'sigmoid'
    }, f, ensure_ascii=False, indent=2)

print(f"✅ Experiment config saved: {config_path}")

# ======================== Plot Training Results (Updated to 6-panel grid) ============================
plt.figure(figsize=(18, 12))

train_loss = history.history['loss']
val_loss = history.history['val_loss']
train_acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
train_dice = history.history['dice_coef']
val_dice = history.history['val_dice_coef']
train_iou = history.history['iou_coef']
val_iou = history.history['val_iou_coef']
train_precision = history.history['precision']
val_precision = history.history['val_precision']
train_recall = history.history['recall']
val_recall = history.history['val_recall']

# 1. Loss
plt.subplot(2, 3, 1)
plt.plot(train_loss, label='train_loss')
plt.plot(val_loss, label='val_loss')
plt.title(f'ResUNet {EXPERIMENT_CONFIG["target"]} - Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# 2. Accuracy
plt.subplot(2, 3, 2)
plt.plot(train_acc, label='train_accuracy')
plt.plot(val_acc, label='val_accuracy')
plt.title(f'ResUNet {EXPERIMENT_CONFIG["target"]} - Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# 3. Dice Coefficient
plt.subplot(2, 3, 3)
plt.plot(train_dice, label='train_dice')
plt.plot(val_dice, label='val_dice')
plt.title(f'ResUNet {EXPERIMENT_CONFIG["target"]} - Dice Coefficient')
plt.xlabel('Epoch')
plt.ylabel('Dice Coef')
plt.legend()
plt.grid(True)

# 4. IoU
plt.subplot(2, 3, 4)
plt.plot(train_iou, label='train_iou')
plt.plot(val_iou, label='val_iou')
plt.title(f'ResUNet {EXPERIMENT_CONFIG["target"]} - IoU')
plt.xlabel('Epoch')
plt.ylabel('IoU')
plt.legend()
plt.grid(True)

# 5. Precision & Recall
plt.subplot(2, 3, 5)
plt.plot(train_precision, label='train_precision')
plt.plot(val_precision, label='val_precision')
plt.plot(train_recall, label='train_recall')
plt.plot(val_recall, label='val_recall')
plt.title(f'ResUNet {EXPERIMENT_CONFIG["target"]} - Precision & Recall')
plt.xlabel('Epoch')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# 6. Learning Rate
plt.subplot(2, 3, 6)
if 'lr' in history.history:
    plt.plot(history.history['lr'], label='lr')
    plt.yscale('log')
    plt.title(f'ResUNet {EXPERIMENT_CONFIG["target"]} - Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.legend()
    plt.grid(True)
else:
    plt.text(0.5, 0.5, 'LR tracking not available', horizontalalignment='center', verticalalignment='center')
    plt.title(f'ResUNet {EXPERIMENT_CONFIG["target"]} - Learning Rate')

plt.tight_layout()
plt.savefig(os.path.join(experiment_dir, 'training_results.png'), dpi=150, bbox_inches='tight')
plt.close()

print("✅ Training results chart saved")

# Save training history
history_path = os.path.join(experiment_dir, 'training_history.json')
history_dict = {}

# Save all output training history
for key in history.history.keys():
    history_dict[key] = [float(x) for x in history.history[key]]

with open(history_path, 'w', encoding='utf-8') as f:
    json.dump(history_dict, f, ensure_ascii=False, indent=2)

print(f"✅ Training history saved: {history_path}")

# ======================== Experiment Summary (Updated statistics) ============================
print(f"\n{'='*60}")
print(f"🎉 ResUNet 4-layer Training Completed!")
print(f"{'='*60}")
print(f"Experiment Configuration:")
print(f"  - Model architecture: ResUNet (4-layer)")
print(f"  - Target class: {EXPERIMENT_CONFIG['target']}")
print(f"  - Use original data: {EXPERIMENT_CONFIG['use_original_data']}")
print(f"  - Use augmented data: {EXPERIMENT_CONFIG['use_augmented_data']}")
print(f"\nData Statistics (path count):")
print(f"  - Total images: {len(all_filepaths)}")
print(f"  - Training set: {len(train_paths)} ({len(train_generator)} batches)")
print(f"  - Validation set: {len(val_paths)} ({len(val_generator)} batches)")
print(f"\nModel Features:")
print(f"  - Using tf.keras.utils.Sequence for efficient on-the-fly data loading")
print(f"\nOutput Files:")
print(f"  - Model: {final_model_path}")
print(f"  - Config: {config_path}")
print(f"  - Training chart: {experiment_dir}/training_results.png")
print(f"  - Training history: {history_path}")
print(f"{'='*60}\n")