# 🌿 Plant Disease Detection

Detects plant diseases from leaf photos using transfer learning, and checks how well a
model trained on **clean lab photos** works on **real field photos**.

## How it works

PlantVillage (lab) → audit and clean → train → test on PlantDoc (field) → study mistakes
with Grad-CAM → improve → compress with TensorFlow Lite → Streamlit web app

## Project files

| File | What it does |
|---|---|
| `src/config.py` | Settings and class-name mapping between the datasets |
| `src/prepare_data.py` | Finds bad and duplicate images, creates splits |
| `src/data.py` | Loads images for training |
| `src/model.py` | EfficientNetB0 / MobileNetV2 with a new classifier |
| `src/train.py` | Training, fine-tuning, MLflow tracking |
| `src/evaluate.py` | Precision, recall, F1, confusion matrix, mistake list |
| `src/gradcam.py` | Heatmaps for wrong predictions |
| `src/convert_tflite.py` | Smaller model, with size and F1 comparison |
| `app.py` | Web app |

## 1. Setup

Use Python 3.10 to 3.12. A GPU is strongly recommended (Google Colab: Runtime → Change
runtime type → T4 GPU).

    pip install -r requirements.txt


## 2. Download the datasets

    git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset data/PlantVillage-Dataset
    git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset data/PlantDoc-Dataset

PlantDoc has file names that Windows may reject. Use Colab or Linux if the clone fails.
Check each dataset's license before sharing data or models.

## 3. Prepare the data

    python src/prepare_data.py

## 4. Run the experiments

    python src/train.py --name mobilenet_frozen --backbone mobilenet
    python src/train.py --name effnet_frozen
    python src/train.py --name effnet_finetuned --finetune
    python src/train.py --name effnet_augmented --finetune --augment
    python src/train.py --name effnet_field --finetune --augment --field

Compare them:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

Choose the best model using `field_val_f1`.

## 5. Final evaluation

Run on the **baseline** and on your **best** model:

    python src/evaluate.py --name effnet_finetuned
    python src/evaluate.py --name effnet_field
    python src/gradcam.py --name effnet_finetuned

## 6. Compress and run the app

    python src/convert_tflite.py --name effnet_field
    streamlit run app.py

## 7. Deploy

Push to GitHub, including `models/model.tflite` and `models/classes.json`. On
[Streamlit Community Cloud](https://share.streamlit.io), create an app from the repository,
set the main file to `app.py` and select Python 3.12.

## Results

| Model | PlantVillage F1 | PlantDoc F1 |
|---|---|---|
| MobileNetV2 (frozen) | | |
| EfficientNetB0 (frozen) | | |
| EfficientNetB0 (fine-tuned) | | |
| + augmentation | | |
| + field photos | | |

TensorFlow Lite size: ___ MB → ___ MB

Run `evaluate.py` for each row to fill the table, but pick the model using validation scores.

## What I learned from the mistakes

_Add 3 or 4 Grad-CAM images and explain them: background, lighting, many leaves, similar diseases._

## Limitations

- Only the 38 PlantVillage classes; any other photo still gets one of these labels.
- PlantVillage has several photos of some leaves. Exact duplicates are removed, but similar
  shots can still appear in train and test, so the lab score may be optimistic.
- PlantDoc is small and some labels are noisy, so field scores vary.
