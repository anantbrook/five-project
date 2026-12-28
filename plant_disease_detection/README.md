# Plant Disease Detection

Portable TensorFlow notebook and Streamlit app for the plant disease classes available in the local PlantVillage subset. The notebook compares a compact CNN, MobileNetV2, and EfficientNetB0, then saves the selected model, metrics, plots, and class labels.

## Windows setup

1. Install Python 3.11 or 3.12.
2. Keep the dataset in a `PlantVillage` folder beside this project directory. Each class must be a folder containing images.
3. Open `notebooks/plant_disease_detection.ipynb` in Jupyter or Google Colab and run training. A GPU is recommended.
4. The notebook saves the model under `models/` and reports and graphs under `outputs/`.
5. Double-click `run_project.bat` to install dependencies, train all three models when no saved model exists, and start the app.

The first run takes longer because it installs dependencies and trains the models. Later runs start the app with the saved model. Run `run_project.bat --retrain` to retrain and replace the model and reports. Run `run_project.bat --smoke-test` to train on a small balanced sample, check the full notebook pipeline, and open the app with the smoke-test model.

Run `python -m unittest discover -s tests -v` from this folder for the lightweight app and notebook contract checks. They verify that the app renders its dataset explanation without a trained model and that the notebook parses and exports the class mapping required by the app. They do not train TensorFlow models.

## Google Colab

Upload the project or mount Google Drive, then set `DATA_DIR` in the notebook to the directory directly containing class folders. The notebook also supports uploading a dataset ZIP. Select a GPU runtime for faster training.

The brief describes about 54,000 images and 38 classes. The local tree has 15 classes and 20,638 supported images per copy, with an identically structured nested copy. One extensionless file is ignored. The notebook inspects the selected directory and uses its immediate class folders. The app and notebook include a labeled example leaf photo and a class distribution chart with an explanation of the imbalance.

The notebook saves each trained model, the selected model, class names, preprocessing metadata, and generated reports and charts in `models/` and `outputs/`. Predictions and confidence scores are experimental. Treatment recommendations require separate review by a local agriculture expert.

Open `site_preview.html` for a self-contained interactive design preview with a local photo preview, class search, crop filter, and dataset counts. It does not run inference; use the Streamlit app after the notebook has exported trained model weights.
