========================================================================

========================================================================
1. 專案資料夾結構 (Folder Structure)
2. 核心程式碼說明 (Python Scripts)
3. 使用與運行指南 (Usage Guide)

------------------------------------------------------------------------
1. 專案資料夾結構
------------------------------------------------------------------------

訓練集 training_set/ 底下會先分增強類型,包含 original(沒動過的原圖)、brightness、elastic、flip、histogram、mosaic、perspective、rotation、zoom 這幾種。每一種增強類型的資料夾裡面,固定都是三個子資料夾:images/ 放輸入影像,woundbed/ 放傷口床標籤,granulation/ 放肉芽組織標籤。

驗證集 validation_set/ 結構跟訓練集一樣,只是底下只有 original/ 這一組——驗證集刻意不做增強,免得訓練跟驗證之間出現資料洩漏。

測試集 test_set/ 就直接是 images/、woundbed/、granulation/ 三個資料夾,沒有再多包一層。

最後是兩個原始增強資料的來源資料夾:smart_augmented_dataset_aiselect_傷口床/ 和 smart_augmented_dataset_aiselect_肉芽組織/。這兩個是 training_set 和 validation_set 的上游,整理腳本會從這裡把資料撈過去。

專案目錄結構已進行全面規範化，移除了所有中文路徑嵌套，並統一了原圖與標籤命名：

📁 training_set/                  # 訓練集 (包含各種資料增強版本)
   └── [augmentation_type]/       # 增強類型 
       ├── images/                # 原始/增強後的輸入影像
       ├── woundbed/              # 傷口床分割標籤 (Wound Bed GT)
       └── granulation/           # 肉芽組織分割標籤 (Granulation GT)

📁 validation_set/                # 驗證集 (僅包含原始影像)
   └── original/
       ├── images/                # 驗證輸入影像
       ├── woundbed/              # 驗證傷口床分割標籤
       └── granulation/           # 驗證肉芽組織分割標籤

📁 test_set/                      # 標準測試集 (僅包含原始影像)
   ├── images/                    # 測試輸入影像
   ├── woundbed/                  # 測試傷口床標籤
   └── granulation/               # 測試肉芽組織標籤

📁 smart_augmented_dataset_aiselect_傷口床/   # 原始傷口床增強資料來源
📁 smart_augmented_dataset_aiselect_肉芽組織/ # 原始肉芽組織增強資料來源





------------------------------------------------------------------------
2. 核心程式碼說明
------------------------------------------------------------------------

【資料集整理】
* organize_dataset_v4.py
  - 功能：將原始傷口床與肉芽組織資料集的資料清理並自動分類、複製到 training_set 與 validation_set，並將類別資料夾規範化。

【模型訓練 (Training Scripts)】
* Unet_train.py           - UNet 模型訓練
* ResUNet_train.py        - ResUNet 模型訓練
* UnetPP_train.py         - UNet++ 模型訓練 (支援 Deep Supervision)
* unext_train.py          - UNeXt 模型訓練
* DeeplabV3.py            - DeepLabV3 (Backbone: ResNet50) 模型訓練
* MedT_teain_logo.py      - MedT (Medical Transformer / LoGo) 模型訓練

【模型預測 (Prediction Scripts)】
* Prediction.py           - 通用UNet與ResUNet模型預測
* Unetpp_Prediction.py    - UNet++ 模型專用預測
* unext_prediction.py     - UNeXt 模型專用預測
* DeeplabV3_prediction.py - DeepLabV3 模型專用預測
* MedT_prediction_logo.py - MedT LoGo 模型專用預測
* 功能說明：載入訓練好的權重 (.keras)，讀取測試影像目錄下的圖片，進行前向傳播後，輸出二值化分割結果（0 或 255）。

【模型評估 (Evaluation Scripts)】
* Evaluate.py             - 通用UNet與ResUNet分割模型評估
* Unetpp_Evaluate.py      - UNet++ 模型專用評估
* unext_evaluation.py     - UNeXt 模型專用評估
* DeeplabV3_evaluate.py   - DeepLabV3 模型專用評估
* MedT_evaluate_logo.py   - MedT LoGo 模型專用評估
* 功能說明：載入模型並讀取測試影像與 Ground Truth 標籤，計算 IOU、F1-score (Dice)、Precision、Recall 等分割指標，並自動輸出 TXT 報告、CSV 詳細數據及 JSON 總結。

【整合模型 (Ensemble Script)】
* Ensemble.py
  - 功能：將多個不同模型 (UNet, ResUNet, MedT, UNeXt, UNet++, DeepLabV3) 的預測結果進行集成融合。

------------------------------------------------------------------------
3. 使用與運行指南
------------------------------------------------------------------------



Step 1: 模型訓練
  開啟對應模型的訓練腳本 (例如 Unet_train.py)，確認路徑配置無誤後執行：
  > python Unet_train.py
  模型權重將會保存在對應實驗資料夾的 `best_model_weights.keras`。

Step 2: 模型預測
  確認 `test_data_path` 圖片路徑。例如：
  - 標準測試集：r"D:\Diabiet\test_set\images"
  執行預測：
  > python DeeplabV3_prediction.py

Step 3: 模型評估
  以 `DeeplabV3_evaluate.py` 為例，確認 EVAL_CONFIG 中的路徑：
  - 評估標準測試集時：
    'test_data_path': r"D:\Diabiet\test_set\images"
    'test_label_paths': {
        'wound_bed': r"D:\Diabiet\test_set\woundbed",
        'granulation': r"D:\Diabiet\test_set\granulation"
    }
  設定完成後執行：
  > python DeeplabV3_evaluate.py

------------------------------------------------------------------------

