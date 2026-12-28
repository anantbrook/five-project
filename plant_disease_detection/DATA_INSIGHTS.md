# Dataset summary

The local `PlantVillage` directory has 15 class folders and 20,638 supported image files. It also contains one extensionless file, which the notebook ignores. The same 15 class folders appear inside a nested `PlantVillage/PlantVillage` directory with matching counts. Counts are uneven. `Potato___healthy` has 152 images, while `Tomato__Tomato_YellowLeaf__Curl_Virus` has 3,208 supported image files. Its folder contains one additional extensionless file.

The project brief describes about 54,000 images across 38 classes. This local dataset appears to be a smaller subset, so results describe only its available classes.

The project includes a labeled tomato leaf photo and a class distribution chart. The notebook generates class distribution, training curves for every model, a held-out test metric comparison, a confusion matrix, per-class reports, and Grad-CAM examples. It also writes a results summary after training. Accuracy should be read with macro F1 and per-class recall because the classes are imbalanced. PlantVillage results do not establish performance on field photos. Grad-CAM shows influential image regions and does not prove a prediction is correct.

No model performance is claimed before the notebook finishes training.
