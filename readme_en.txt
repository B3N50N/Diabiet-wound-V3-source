========================================================================

========================================================================
1. Folder Structure
2. Python Scripts
3. Usage Guide
------------------------------------------------------------------------
1. Folder Structure
------------------------------------------------------------------------
📁 training_set/                  # traning dataset (with each version data augmentation)
   └── [augmentation_type]/       # augmentation_type
       ├── images/                # original/augmentation image
       ├── woundbed/              # Wound label (Wound Bed GT)
       └── granulation/           # granulation label (Granulation GT)

📁 validation_set/                # valitation dataset (only include original image)
   └── original/
       ├── images/                # validation image
       ├── woundbed/              # Wound label
       └── granulation/           # granulation label

📁 test_set/                      # Test dataset (only include original image)
   ├── images/                    # Test image
   ├── woundbed/                  # Wound label
   └── granulation/               # granulation label

📁 smart_augmented_dataset_aiselect_woundbed/   # Wound data augmentation source
📁 smart_augmented_dataset_aiselect_granulation/ # granulation data augmentation source

Training dataset(training_set/): 
	Under this dir, there is different kind of augmentation type(include original, brightness, elastic, flip, histogram, mosaic, perspective, rotation, zoom)
	Each augmentation folder has 3 sub folder(each image have 2 kind of label):
		imgae/: input image
		woundbed/: wound label
		granulation/: granulation label
		
Validation dataset(validation_set/):
	same structure as training dataset, and only include original/:
		P.S. the reason why only original are used, is because we don't want ?????
		
Test dataset(test_set/):
	include only images/、woundbed/、granulation/
	
smart_augmented_dataset_aiselect_woundbed/ and smart_augmented_dataset_aiselect_granulation/ are source of traing dataset and validation dataset.





------------------------------------------------------------------------
2. Python Scripts
------------------------------------------------------------------------

【data process】
* organize_dataset_v4.py  -re-structure dir structure for traning(better dir strcture for data loading process)

【 Training Scripts】
* Unet_train.py           - UNet traning script
* ResUNet_train.py        - ResUNet traning script
* UnetPP_train.py         - UNet++  traning script (support Deep Supervision)
* unext_train.py          - UNeXt traning script
* DeeplabV3.py            - DeepLabV3 (Backbone: ResNet50) traning script
* MedT_teain_logo.py      - MedT (Medical Transformer / LoGo) traning script

【Inference Scripts】
* Prediction.py           - inference for UNet and ResUNet
* Unetpp_Prediction.py    - inference for UNet++
* unext_prediction.py     - inference for UNeXt
* DeeplabV3_prediction.py - inference for DeepLabV3
* MedT_prediction_logo.py - inference for MedT LoGo

【Evaluation Scripts】
* Evaluate.py             - evaluation for UNet and ResUNet
* Unetpp_Evaluate.py      - evaluation for UNet++
* unext_evaluation.py     - evaluation for UNeXt 
* DeeplabV3_evaluate.py   - evaluation for DeepLabV3
* MedT_evaluate_logo.py   - evaluation for MedT LoGo
* Describtion：Evaluate for IOU、F1-score (Dice)、Precision、Recall, and generate report for txt, csv and json format

【Ensemble Script】
* Ensemble.py             - merge evaluation resulte of each model(UNet, ResUNet, MedT, UNeXt, UNet++, DeepLabV3)

------------------------------------------------------------------------
3. Usage Guide
------------------------------------------------------------------------

step1. train model:
	execute the training script
	eg. > python Unet_train.py
	weight will be auto save to matching folder: XXXXX_weights.keras
	
step2. inference:
	confirm test dataset path:
	eg. "D:\Diabiet\test_set\images"
	exec: > python DeeplabV3_prediction.py
	
step3. evaluation:
	using DeeplabV3_evaluate.py as example:
	for evaluate test data set:
		'test_data_path': r"D:\Diabiet\test_set\images"
		'test_label_paths': {
			'wound_bed': r"D:\Diabiet\test_set\woundbed",
			'granulation': r"D:\Diabiet\test_set\granulation"
		}
	than exec: > python DeeplabV3_evaluate.py
	
------------------------------------------------------------------------
	
