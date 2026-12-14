"use client";

import { useState } from "react";

type Experiment = { id: number; name: string; language: string; code: string };

const experiments: Experiment[] = [
  { id: 1, name: "Collect, Clean, Integrate & Transform Healthcare Data", language: "Python · Jupyter Notebook", code: `# CELL 1 - Install and Import Libraries

!pip install -q kagglehub

import kagglehub
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# CELL 2 - Download Dataset

path = kagglehub.dataset_download("uciml/breast-cancer-wisconsin-data")

dataset = pd.read_csv(os.path.join(path, "data.csv"))


# CELL 3 - Explore Dataset

print(dataset.head())
print(dataset.shape)
print(dataset.info())
print(dataset.isnull().sum())


# CELL 4 - Data Cleaning

dataset = dataset.drop(columns=["id", "Unnamed: 32"], errors="ignore")
dataset = dataset.dropna()

dataset["diagnosis"] = dataset["diagnosis"].map({"B": 0, "M": 1})


# CELL 5 - Separate Features and Target

X = dataset.drop("diagnosis", axis=1)
y = dataset["diagnosis"]


# CELL 6 - Split Dataset

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)


# CELL 7 - Feature Scaling

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


# CELL 8 - Train Model

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(random_state=0)
model.fit(X_train, y_train)


# CELL 9 - Prediction

y_pred = model.predict(X_test)


# CELL 10 - Model Evaluation

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("Classification Report:\n",
      classification_report(y_test, y_pred))` },
  { id: 2, name: "Exploratory Data Analysis (EDA) of Healthcare Data", language: "Python · Jupyter Notebook", code: `# CELL 1 - Install Libraries

!pip install -q nibabel matplotlib seaborn ipywidgets


# CELL 2 - Import Libraries

import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import seaborn as sns

from ipywidgets import interact, IntSlider, ToggleButtons

%matplotlib inline
sns.set_style("darkgrid")


# CELL 3 - Load MRI Image

image_path = "BraTS-Data/imagesTr/BRATS_001.nii.gz"

if not os.path.exists(image_path):
    raise FileNotFoundError(f"MRI image not found: {image_path}")

image_obj = nib.load(image_path)
image_data = image_obj.get_fdata()

# Convert a 3D volume to 4D by adding a single channel.
if image_data.ndim == 3:
    image_data = image_data[..., np.newaxis]

if image_data.ndim != 4:
    raise ValueError(f"Expected a 3D/4D MRI volume, got shape {image_data.shape}")

print("Image Type:", type(image_obj))
print("Image Shape:", image_data.shape)


# CELL 4 - Display MRI Dimensions

height, width, depth, channels = image_data.shape

print("Height:", height)
print("Width:", width)
print("Depth:", depth)
print("Channels:", channels)


# CELL 5 - Visualize MRI Image

layer = np.random.randint(0, image_data.shape[2])
channel = 0

plt.imshow(image_data[:, :, layer, channel], cmap="gray")
plt.title("Brain MRI Image")
plt.axis("off")
plt.show()


# CELL 6 - Interactive MRI Visualization

def explore_3dimage(layer):
    plt.figure(figsize=(8, 5))
    plt.imshow(image_data[:, :, layer, 2], cmap="gray")
    plt.title("Explore Brain MRI Layers")
    plt.axis("off")
    plt.show()

interact(
    explore_3dimage,
    layer=IntSlider(
        min=0,
        max=image_data.shape[2]-1,
        step=1,
        value=50
    )
)


# CELL 7 - Load Segmentation Labels

label_path = "./BraTS-Data/labelsTr/BRATS_001.nii.gz"

if not os.path.exists(label_path):
    raise FileNotFoundError(f"MRI segmentation label not found: {label_path}")

label_obj = nib.load(label_path)
label_array = label_obj.get_fdata()

if label_array.shape[:3] != image_data.shape[:3]:
    raise ValueError(
        f"Image/label dimensions do not match: "
        f"{image_data.shape[:3]} vs {label_array.shape[:3]}"
    )

print("Label Shape:", label_array.shape)
print("Unique Labels:", np.unique(label_array))


# CELL 8 - Display Label Information

print("""
Label Categories:
0: Normal
1: Edema
2: Non-enhancing Tumor
3: Enhancing Tumor
""")


# CELL 9 - Visualize Different MRI Labels

classes_dict = {
    "Normal": 0,
    "Edema": 1,
    "Non-enhancing tumor": 2,
    "Enhancing tumor": 3
}

layer = min(55, label_array.shape[2] - 1)

fig, ax = plt.subplots(1, 4, figsize=(16, 5))

for i, (name, value) in enumerate(classes_dict.items()):
    mask = np.where(label_array[:, :, layer] == value, 255, 0)

    ax[i].imshow(mask, cmap="gray")
    ax[i].set_title(name)
    ax[i].axis("off")

plt.tight_layout()
plt.show()


# CELL 10 - Interactive Label Visualization

def plot_image(seg_class, layer):
    img_label = classes_dict[seg_class]

    mask = np.where(
        label_array[:, :, layer] == img_label,
        255, 0
    )

    plt.figure(figsize=(8, 5))
    plt.imshow(mask, cmap="gray")
    plt.title(seg_class)
    plt.axis("off")
    plt.show()

interact(
    plot_image,
    seg_class=ToggleButtons(
        options=list(classes_dict.keys())
    ),
    layer=IntSlider(
        min=0,
        max=label_array.shape[2]-1,
        value=55
    )
)` },
  { id: 3, name: "AI for Medical Diagnosis Using MRI / X-ray Data", language: "Python · Jupyter Notebook", code: `# CELL 1 - Install Libraries

!pip install -q nibabel matplotlib seaborn ipywidgets


# CELL 2 - Import Libraries

import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import seaborn as sns

from ipywidgets import interact, IntSlider, ToggleButtons

%matplotlib inline
sns.set_style("darkgrid")


# CELL 3 - Load MRI Image

image_path = "BraTS-Data/imagesTr/BRATS_001.nii.gz"

if not os.path.exists(image_path):
    raise FileNotFoundError(f"MRI image not found: {image_path}")

image_obj = nib.load(image_path)
image_data = image_obj.get_fdata()

# Convert a 3D volume to 4D by adding a single channel.
if image_data.ndim == 3:
    image_data = image_data[..., np.newaxis]

if image_data.ndim != 4:
    raise ValueError(f"Expected a 3D/4D MRI volume, got shape {image_data.shape}")

print("Image Type:", type(image_obj))
print("Image Shape:", image_data.shape)


# CELL 4 - Display MRI Dimensions

height, width, depth, channels = image_data.shape

print("Height:", height)
print("Width:", width)
print("Depth:", depth)
print("Channels:", channels)


# CELL 5 - Visualize MRI Image

layer = np.random.randint(0, image_data.shape[2])
channel = 0

plt.imshow(image_data[:, :, layer, channel], cmap="gray")
plt.title("Brain MRI Image")
plt.axis("off")
plt.show()


# CELL 6 - Interactive MRI Visualization

def explore_3dimage(layer):
    plt.figure(figsize=(8, 5))
    plt.imshow(image_data[:, :, layer, 2], cmap="gray")
    plt.title("Explore Brain MRI Layers")
    plt.axis("off")
    plt.show()

interact(
    explore_3dimage,
    layer=IntSlider(
        min=0,
        max=image_data.shape[2]-1,
        step=1,
        value=50
    )
)


# CELL 7 - Load Segmentation Labels

label_path = "./BraTS-Data/labelsTr/BRATS_001.nii.gz"

if not os.path.exists(label_path):
    raise FileNotFoundError(f"MRI segmentation label not found: {label_path}")

label_obj = nib.load(label_path)
label_array = label_obj.get_fdata()

if label_array.shape[:3] != image_data.shape[:3]:
    raise ValueError(
        f"Image/label dimensions do not match: "
        f"{image_data.shape[:3]} vs {label_array.shape[:3]}"
    )

print("Label Shape:", label_array.shape)
print("Unique Labels:", np.unique(label_array))


# CELL 8 - Display Label Information

print("""
Label Categories:
0: Normal
1: Edema
2: Non-enhancing Tumor
3: Enhancing Tumor
""")


# CELL 9 - Visualize Different MRI Labels

classes_dict = {
    "Normal": 0,
    "Edema": 1,
    "Non-enhancing tumor": 2,
    "Enhancing tumor": 3
}

layer = min(55, label_array.shape[2] - 1)

fig, ax = plt.subplots(1, 4, figsize=(16, 5))

for i, (name, value) in enumerate(classes_dict.items()):
    mask = np.where(label_array[:, :, layer] == value, 255, 0)

    ax[i].imshow(mask, cmap="gray")
    ax[i].set_title(name)
    ax[i].axis("off")

plt.tight_layout()
plt.show()


# CELL 10 - Interactive Label Visualization

def plot_image(seg_class, layer):
    img_label = classes_dict[seg_class]

    mask = np.where(
        label_array[:, :, layer] == img_label,
        255, 0
    )

    plt.figure(figsize=(8, 5))
    plt.imshow(mask, cmap="gray")
    plt.title(seg_class)
    plt.axis("off")
    plt.show()

interact(
    plot_image,
    seg_class=ToggleButtons(
        options=list(classes_dict.keys())
    ),
    layer=IntSlider(
        min=0,
        max=label_array.shape[2]-1,
        value=55
    )
)

# ============================================================
# X-RAY PNEUMONIA CLASSIFICATION (CNN)
# ============================================================

# CELL 1 - Install Libraries and Download Dataset

!pip install -q kaggle

from google.colab import files
files.upload()

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

!kaggle datasets download -d pcbreviglieri/pneumonia-xray-images


# CELL 2 - Extract Dataset

import zipfile
import os

zip_path = "/content/pneumonia-xray-images.zip"
target_dir = "/content/dataset/cnn/pneumonia_revamped"

with zipfile.ZipFile(zip_path, "r") as z:
    z.extractall(target_dir)

print(os.listdir(target_dir))


# CELL 3 - Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# CELL 4 - Define Dataset Paths

train_path = target_dir + "/train"
test_path = target_dir + "/test"
valid_path = target_dir + "/val"

batch_size = 16
img_height = 150
img_width = 150


# CELL 5 - Image Preprocessing and Augmentation

image_gen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    rotation_range=15
)

test_data_gen = ImageDataGenerator(rescale=1./255)

train = image_gen.flow_from_directory(
    train_path,
    target_size=(img_height, img_width),
    color_mode="grayscale",
    class_mode="binary",
    batch_size=batch_size
)

test = test_data_gen.flow_from_directory(
    test_path,
    target_size=(img_height, img_width),
    color_mode="grayscale",
    class_mode="binary",
    batch_size=batch_size,
    shuffle=False
)

valid = test_data_gen.flow_from_directory(
    valid_path,
    target_size=(img_height, img_width),
    color_mode="grayscale",
    class_mode="binary",
    batch_size=batch_size,
    shuffle=False
)

print(train.class_indices)


# CELL 6 - Display Sample X-ray Images

images, labels = next(train)

plt.figure(figsize=(12, 6))

for i in range(min(10, len(images))):
    plt.subplot(2, 5, i+1)
    plt.imshow(images[i].squeeze(), cmap="gray")
    plt.title("Pneumonia" if labels[i] == 1 else "Normal")
    plt.axis("off")

plt.tight_layout()
plt.show()


# CELL 7 - Build CNN Model

cnn = Sequential()

cnn.add(Conv2D(32, (3,3), activation="relu",
               input_shape=(img_height, img_width, 1)))
cnn.add(MaxPooling2D(pool_size=(2,2)))

cnn.add(Conv2D(32, (3,3), activation="relu"))
cnn.add(MaxPooling2D(pool_size=(2,2)))

cnn.add(Conv2D(64, (3,3), activation="relu"))
cnn.add(MaxPooling2D(pool_size=(2,2)))

cnn.add(Flatten())

cnn.add(Dense(128, activation="relu"))
cnn.add(Dense(64, activation="relu"))

cnn.add(Dense(1, activation="sigmoid"))

cnn.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

cnn.summary()


# CELL 8 - Define Callbacks

early = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

learning_rate_reduction = ReduceLROnPlateau(
    monitor="val_loss",
    patience=2,
    factor=0.3,
    min_lr=0.000001
)

callbacks_list = [early, learning_rate_reduction]


# CELL 9 - Train CNN Model

history = cnn.fit(
    train,
    epochs=10,
    validation_data=valid,
    callbacks=callbacks_list
)


# CELL 10 - Save Model

cnn.save("/content/cnn_pneu_vamp_model.h5")

print("Model saved successfully")


# CELL 11 - Evaluate Model

test_loss, test_accuracy = cnn.evaluate(test)

print("Testing Accuracy:", test_accuracy * 100, "%")


# CELL 12 - Confusion Matrix and Classification Report

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

test.reset()

preds = cnn.predict(test)

predictions = (preds >= 0.5).astype(int).ravel()

cm = confusion_matrix(test.classes, predictions)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

print(classification_report(
    test.classes,
    predictions,
    target_names=["NORMAL", "PNEUMONIA"]
))` },
  { id: 4, name: "Heart Disease Prediction Using Machine Learning", language: "Python · Jupyter Notebook", code: `# ==========================================
# EXPERIMENT 4: HEART DISEASE PREDICTION
# ==========================================


# CELL 1 - Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score


# CELL 2 - Load Dataset

df = pd.read_csv("heart.csv")

print(df.head())
print(df.info())
print(df.describe())


# CELL 3 - Data Cleaning

df = df.drop_duplicates()

# Identify target column
if "output" in df.columns:
    target_col = "output"
elif "target" in df.columns:
    target_col = "target"
elif "num" in df.columns:
    target_col = "num"
else:
    raise ValueError("Target column not found!")

# Remove unnecessary columns used in original notebook
df = df.drop(
    columns=["oldpeak", "slp", "thall"],
    errors="ignore"
)

# Convert columns to numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=[target_col])

print("Missing Values:")
print(df.isnull().sum())

print("Dataset Shape:", df.shape)


# CELL 4 - Exploratory Data Analysis

plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()


# CELL 5 - Boxplot

plt.figure(figsize=(15, 6))

sns.boxplot(data=df)

plt.xticks(rotation=90)
plt.title("Boxplot of Heart Disease Dataset")
plt.show()


# CELL 6 - Separate Features and Target

X = df.drop(target_col, axis=1)

y = (df[target_col] > 0).astype(int)

print("Features Shape:", X.shape)
print("Target Distribution:")
print(y.value_counts())


# CELL 7 - Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# CELL 8 - Define Machine Learning Models

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "SVM": SVC(),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    )
}


# CELL 9 - Train and Evaluate Models

results = []

for name, model in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    results.append([
        name,
        accuracy_score(y_test, y_pred) * 100,
        precision_score(y_test, y_pred, zero_division=0),
        recall_score(y_test, y_pred, zero_division=0),
        f1_score(y_test, y_pred, zero_division=0)
    ])


# CELL 10 - Display Results

result = pd.DataFrame(
    results,
    columns=[
        "Algorithm",
        "Accuracy (%)",
        "Precision",
        "Recall",
        "F1-Score"
    ]
)

print(result.round(2))


# CELL 11 - Accuracy Comparison Graph

plt.figure(figsize=(10, 5))

sns.barplot(
    data=result,
    x="Algorithm",
    y="Accuracy (%)"
)

plt.xticks(rotation=30)
plt.title("Comparison of ML Algorithms")
plt.ylabel("Accuracy (%)")
plt.show()


# CELL 12 - Best Performing Algorithm

best = result.loc[result["Accuracy (%)"].idxmax()]

print("Best Algorithm:", best["Algorithm"])
print("Accuracy:", round(best["Accuracy (%)"], 2), "%")` },
  { id: 5, name: "Extracting Medical Information from Clinical Text Using NLP", language: "Python · Jupyter Notebook", code: `# ==========================================
# EXPERIMENT 5: MEDICAL INFORMATION EXTRACTION
# USING NLP AND SCISPACY
# ==========================================


# CELL 1 - Install Required Libraries

%pip install -q scispacy==0.5.4 pandas

%pip install -q https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz

%pip install -q https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_md-0.5.4.tar.gz

%pip install -q https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz


# CELL 2 - Import Libraries

import pandas as pd
import spacy
import scispacy
import os

from spacy import displacy
from spacy.matcher import Matcher


# CELL 3 - Load Dataset

if os.path.exists("mtsample.csv"):
    df = pd.read_csv("mtsample.csv")

elif os.path.exists("mtsamples.csv"):
    df = pd.read_csv("mtsamples.csv")

elif os.path.exists("/content/mtsample.csv"):
    df = pd.read_csv("/content/mtsample.csv")

elif os.path.exists("/content/mtsamples.csv"):
    df = pd.read_csv("/content/mtsamples.csv")

else:
    raise FileNotFoundError("Please upload mtsample.csv or mtsamples.csv")

print(df.head())


# CELL 4 - Sample Clinical Text

text = """The patient is suffering from diabetes
and hypertension. The patient was prescribed
Aspirin 81 mg and Metformin 500 mg."""

print(text)


# CELL 5 - Load Small Model

nlp_sm = spacy.load("en_core_sci_sm")

doc = nlp_sm(text)

print("\nSmall Model:")

for ent in doc.ents:
    print(ent.text, ent.label_)


# CELL 6 - Load Medium Model

nlp_md = spacy.load("en_core_sci_md")

doc = nlp_md(text)

print("\nMedium Model:")

for ent in doc.ents:
    print(ent.text, ent.label_)


# CELL 7 - Disease and Chemical Recognition

nlp = spacy.load("en_ner_bc5cdr_md")

doc = nlp(text)

print("\nMedical Entities:")

for ent in doc.ents:
    print(ent.text, ent.label_)


# CELL 8 - Display Medical Entities

displacy.render(
    doc,
    style="ent",
    jupyter=True
)


# CELL 9 - Clean Dataset

df = df.dropna(subset=["transcription"])

sample = df.sample(
    n=min(10, len(df)),
    random_state=42
)

print(sample["transcription"].head())


# CELL 10 - Custom Drug Dosage Matcher

matcher = Matcher(nlp.vocab)

pattern = [
    {"ENT_TYPE": "CHEMICAL", "OP": "+"},
    {"LIKE_NUM": True},
    {"LOWER": {"IN": ["mg", "ml", "mcg", "g", "%"]}}
]

matcher.add("DRUG_DOSE", [pattern])


# CELL 11 - Extract Drug Dosages from Sample Text

print("\nDrug Dosages:")

doc = nlp(text)

for match_id, start, end in matcher(doc):
    print(
        doc[start:end].text,
        start,
        end,
        nlp.vocab.strings[match_id]
    )


# CELL 12 - Extract Drug Dosages from Dataset

print("\nDrug Dosages from Dataset:")

for clinical_text in sample["transcription"]:

    doc = nlp(str(clinical_text))

    for match_id, start, end in matcher(doc):

        print(
            doc[start:end].text,
            start,
            end,
            nlp.vocab.strings[match_id]
        )` },
  { id: 6, name: "Parkinson's Disease Risk Prediction from Patient Data", language: "Python · Jupyter Notebook", code: `# ==========================================
# EXPERIMENT 6: PARKINSON'S DISEASE PREDICTION
# USING MACHINE LEARNING
# ==========================================


# CELL 1 - Install Libraries

%pip install -q pandas numpy matplotlib seaborn scikit-learn


# CELL 2 - Import Libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    cohen_kappa_score,
    classification_report
)


# CELL 3 - Load Dataset

df = pd.read_csv("parkinsons.csv")

print(df.head())
print("Dataset Shape:", df.shape)

df.info()


# CELL 4 - Check Missing Values

print("Missing Values:")
print(df.isnull().sum())


# CELL 5 - Visualize Status Distribution

plt.figure(figsize=(10, 6))

df["status"].hist()

plt.xlabel("Status")
plt.ylabel("Frequency")
plt.title("Parkinson's Disease Distribution")

plt.show()


# CELL 6 - Data Visualization

for column in ["NHR", "HNR", "RPDE"]:

    plt.figure(figsize=(10, 6))

    sns.barplot(x="status", y=column, data=df)

    plt.title(column + " vs Parkinson's Status")
    plt.show()


# CELL 7 - Distribution Plots

features = df.select_dtypes(include=np.number).drop(
    columns=["status"],
    errors="ignore"
)

fig, ax = plt.subplots(3, 7, figsize=(16, 8))

for i, column in enumerate(features.columns):

    sns.histplot(
        features[column],
        kde=True,
        ax=ax.flat[i]
    )

for j in range(len(features.columns), 21):
    ax.flat[j].set_visible(False)

plt.tight_layout()
plt.show()


# CELL 8 - Separate Features and Target

X = df.drop(["name", "status"], axis=1)

Y = df["status"]

print("Features Shape:", X.shape)
print("Target Shape:", Y.shape)


# CELL 9 - Split Dataset

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=40,
    stratify=Y
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# CELL 10 - Define Classification Models

models = {

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=10000)
    ),

    "Random Forest": RandomForestClassifier(
        random_state=40
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=40
    ),

    "Naive Bayes": make_pipeline(
        StandardScaler(),
        GaussianNB()
    ),

    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier()
    ),

    "SVM": make_pipeline(
        StandardScaler(),
        SVC(kernel="linear")
    )
}


# CELL 11 - Train and Evaluate Models

for name, model in models.items():

    model.fit(X_train, Y_train)

    train_pred = model.predict(X_train)

    test_pred = model.predict(X_test)

    print("\n", name)

    print(
        "Training Accuracy:",
        accuracy_score(Y_train, train_pred)
    )

    print(
        "Testing Accuracy:",
        accuracy_score(Y_test, test_pred)
    )

    print(
        "Confusion Matrix:\n",
        confusion_matrix(Y_test, test_pred)
    )

    print(
        "Recall Score:",
        recall_score(Y_test, test_pred, zero_division=0)
    )

    print(
        "Kappa Score:",
        cohen_kappa_score(Y_test, test_pred)
    )

    print(
        "Wrong Predictions:",
        (Y_test != test_pred).sum()
    )

    print(
        "Classification Report:\n",
        classification_report(
            Y_test,
            test_pred,
            zero_division=0
        )
    )

    print("-" * 50)` },
  { id: 7, name: "Sentiment Analysis – Amazon Health & Personal Care Reviews", language: "Python · Jupyter Notebook", code: `# ==========================================
# EXPERIMENT 7: SENTIMENT ANALYSIS
# AMAZON HEALTH AND PERSONAL CARE REVIEWS
# ==========================================


# CELL 1 - Install Required Libraries

%pip install -q pandas numpy matplotlib seaborn nltk scikit-learn spacy


# CELL 2 - Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import string
import pickle

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# CELL 3 - Load Dataset

df = pd.read_json(
    "reviews_Health_and_Personal_Care_5.json",
    lines=True
)

print(df.head())
print(df.shape)


# CELL 4 - Binary Classification

df = df[df["overall"] != 3].copy()

df["overall"] = df["overall"].apply(
    lambda x: 1 if x >= 4 else 0
)

df = df[["reviewText", "overall"]].dropna()

df["reviewText"] = df["reviewText"].astype(str)

print(df.head())

print("Sentiment Distribution:")
print(df["overall"].value_counts())


# CELL 5 - Balance Dataset

positive = df[df["overall"] == 1]
negative = df[df["overall"] == 0]

if len(positive) > len(negative):

    positive = resample(
        positive,
        replace=False,
        n_samples=len(negative),
        random_state=42
    )

else:

    negative = resample(
        negative,
        replace=False,
        n_samples=len(positive),
        random_state=42
    )

df = pd.concat([positive, negative])

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Balanced Dataset:")
print(df["overall"].value_counts())


# CELL 6 - Data Visualization

df["word_count"] = df["reviewText"].apply(
    lambda x: len(x.split())
)

plt.figure(figsize=(10, 6))

plt.hist(
    df[df["overall"] == 1]["word_count"],
    bins=50,
    color="green",
    alpha=0.6,
    label="Positive"
)

plt.hist(
    df[df["overall"] == 0]["word_count"],
    bins=50,
    color="red",
    alpha=0.6,
    label="Negative"
)

plt.xlabel("Word Count")
plt.ylabel("Frequency")
plt.title("Review Word Count Distribution")
plt.legend()
plt.show()


# CELL 7 - Download NLTK Resources

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

stopword = set(stopwords.words("english")) - {
    "no", "not", "nor"
}

lemmatizer = WordNetLemmatizer()


# CELL 8 - Text Preprocessing

def process_reviews(review):

    review = str(review).lower()

    review = review.translate(
        str.maketrans("", "", string.punctuation)
    )

    words = review.split()

    words = [
        lemmatizer.lemmatize(w)
        for w in words
        if w not in stopword
    ]

    return " ".join(words)


df["processed_reviews"] = df["reviewText"].apply(
    process_reviews
)

print("Text Preprocessing Complete!")

print(df[["reviewText", "processed_reviews"]].head())


# CELL 9 - Split Dataset

X = df["processed_reviews"]
y = df["overall"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# CELL 10 - TF-IDF Vectorization

vectorizer = TfidfVectorizer(max_features=10000)

X_train = vectorizer.fit_transform(X_train)

X_test = vectorizer.transform(X_test)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# CELL 11 - Train Logistic Regression Model

model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train, y_train)

print("Model Training Complete!")


# CELL 12 - Model Evaluation

y_pred = model.predict(X_test)

print(
    "Training Accuracy:",
    model.score(X_train, y_train) * 100
)

print(
    "Testing Accuracy:",
    accuracy_score(y_test, y_pred) * 100
)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"]
    )
)


# CELL 13 - Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.title("Confusion Matrix")
plt.show()


# CELL 14 - Save Model and Vectorizer

with open("sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model and Vectorizer Saved Successfully!")


# CELL 15 - Load Saved Model

with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

print("Model Loaded Successfully!")


# CELL 16 - Predict New Reviews

reviews = [
    "Such an amazing trimmer. It is a must buy",
    "Absolute garbage. Do not buy this",
    "Excellent quality and worth buying"
]

vectors = vectorizer.transform(
    [process_reviews(r) for r in reviews]
)

predictions = model.predict(vectors)

for r, p in zip(reviews, predictions):

    print(
        r,
        ":",
        "Positive" if p == 1 else "Negative"
    )


# CELL 17 - Install spaCy Language Model

!python -m spacy download en_core_web_lg


# CELL 18 - Word Similarity

import spacy

nlp = spacy.load("en_core_web_lg")

doc = nlp("king man woman")

for token1 in doc:

    for token2 in doc:

        print(
            token1.text,
            token2.text,
            token1.similarity(token2)
        )` },
  { id: 8, name: "XAI in Healthcare – Model Interpretation", language: "Python · Jupyter Notebook", code: `# ==========================================
# EXPERIMENT 8: EXPLAINABLE AI IN HEALTHCARE
# DIABETES PREDICTION USING SHAP
# ==========================================


# CELL 1 - Install Libraries

%pip install -q pandas numpy matplotlib seaborn scikit-learn shap


# CELL 2 - Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics

import warnings
warnings.filterwarnings("ignore")


# CELL 3 - Load Dataset

import os

URL = "https://raw.githubusercontent.com/katyalrajat/UTS_ML2019_ID13132903/master/diabetes.csv"

if os.path.exists("diabetes.csv"):
    df = pd.read_csv("diabetes.csv")
else:
    df = pd.read_csv(URL)

print("Dataset Shape:", df.shape)
print(df.head())

print("\nOutcome Distribution:")
print(df["Outcome"].value_counts())


# CELL 4 - Check Dataset Information

print(df.info())
print(df.describe())


# CELL 5 - Identify Invalid Zero Values

zero_cols = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("Missing Zero Values:")
print((df[zero_cols] == 0).sum())


# CELL 6 - Visualize Class Distribution

sns.countplot(x="Outcome", data=df)

plt.title("Diabetes Class Distribution")
plt.xlabel("Outcome")
plt.ylabel("Count")

plt.show()


# CELL 7 - Data Preprocessing

data = df.copy()

data[zero_cols] = data[zero_cols].replace(0, np.nan)

X = data.drop(columns="Outcome")
y = data["Outcome"]


# CELL 8 - Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Median imputation

med = X_train.median()

X_train = X_train.fillna(med)
X_test = X_test.fillna(med)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Remaining Missing Values:")
print(X_train.isnull().sum().sum() + X_test.isnull().sum().sum())


# CELL 9 - Feature Distribution

X_clean = pd.concat([X_train, X_test])

X_clean.hist(
    figsize=(14, 9),
    bins=25
)

plt.suptitle("Feature Distributions After Imputation")
plt.tight_layout()
plt.show()


# CELL 10 - Correlation Heatmap

plt.figure(figsize=(9, 7))

sns.heatmap(
    pd.concat([X_clean, y], axis=1).corr(),
    annot=True,
    fmt=".2f",
    cmap="RdYlGn"
)

plt.title("Correlation Matrix")
plt.show()


# CELL 11 - Train Machine Learning Models

log_reg = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

log_reg.fit(X_train, y_train)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=3,
    random_state=42
)

rf.fit(X_train, y_train)

print("Models Trained Successfully!")


# CELL 12 - Model Evaluation

def evaluate(name, model):

    pred = model.predict(X_test)

    prob = model.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": metrics.accuracy_score(y_test, pred),
        "Precision": metrics.precision_score(y_test, pred),
        "Recall": metrics.recall_score(y_test, pred),
        "F1": metrics.f1_score(y_test, pred),
        "ROC-AUC": metrics.roc_auc_score(y_test, prob)
    }


results = pd.DataFrame([
    evaluate("Logistic Regression", log_reg),
    evaluate("Random Forest", rf)
])

print(results.round(3))


# CELL 13 - Confusion Matrix and ROC Curve

rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

print("Classification Report:")
print(
    metrics.classification_report(
        y_test,
        rf_pred,
        target_names=["Non-diabetic", "Diabetic"]
    )
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

metrics.ConfusionMatrixDisplay.from_predictions(
    y_test,
    rf_pred,
    display_labels=["Non-diabetic", "Diabetic"],
    cmap="Blues",
    ax=axes[0]
)

axes[0].set_title("Confusion Matrix")

for name, model in [
    ("Logistic Regression", log_reg),
    ("Random Forest", rf)
]:

    metrics.RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name=name,
        ax=axes[1]
    )

axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set_title("ROC Curve")

plt.tight_layout()
plt.show()


# CELL 14 - Generate SHAP Values

background = X_train.sample(
    n=min(100, len(X_train)),
    random_state=42
)

explainer = shap.TreeExplainer(
    rf,
    data=background,
    feature_perturbation="interventional",
    model_output="probability"
)

shap_exp = explainer(X_test)

# Select diabetic class if output is 3-dimensional

if shap_exp.values.ndim == 3:

    shap_exp = shap_exp[:, :, 1]

print("SHAP Values Shape:", shap_exp.shape)


# CELL 15 - SHAP Summary Plot

shap.summary_plot(
    shap_exp.values,
    X_test
)


# CELL 16 - Global Feature Importance

shap.summary_plot(
    shap_exp.values,
    X_test,
    plot_type="bar"
)

importance = pd.Series(
    np.abs(shap_exp.values).mean(axis=0),
    index=X_test.columns
).sort_values(ascending=False)

print("Feature Importance:")
print(importance)


# CELL 17 - Individual Patient Interpretation

hi = int(np.argmax(rf_prob))
lo = int(np.argmin(rf_prob))

print("High Risk Patient Probability:", rf_prob[hi])
print("Low Risk Patient Probability:", rf_prob[lo])

base = float(np.ravel(shap_exp.base_values)[0])

for idx, label in [
    (hi, "High Risk Patient"),
    (lo, "Low Risk Patient")
]:

    shap.force_plot(
        base,
        shap_exp.values[idx],
        X_test.iloc[idx].round(2),
        matplotlib=True,
        show=False
    )

    plt.title(label)
    plt.show()


# CELL 18 - SHAP Waterfall Plot

shap.plots.waterfall(
    shap_exp[hi],
    max_display=9
)


# CELL 19 - SHAP Dependence Plots

for feature in ["Glucose", "BMI", "Age"]:

    shap.dependence_plot(
        feature,
        shap_exp.values,
        X_test
    )


# CELL 20 - Model Improvement Using SHAP

ranked = list(importance.index)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for k in range(8, 3, -1):

    features = ranked[:k]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=3,
        random_state=42
    )

    auc = cross_val_score(
        model,
        X_train[features],
        y_train,
        cv=cv,
        scoring="roc_auc"
    )

    print(
        k,
        "Features - CV ROC-AUC:",
        round(auc.mean(), 3)
    )


# CELL 21 - Final Reduced Model

selected = ranked[:6]

print("Selected Features:", selected)

rf_small = RandomForestClassifier(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=3,
    random_state=42
)

rf_small.fit(
    X_train[selected],
    y_train
)

small_pred = rf_small.predict(X_test[selected])

small_prob = rf_small.predict_proba(
    X_test[selected]
)[:, 1]

final = pd.DataFrame({

    "All 8 Features": [
        metrics.accuracy_score(y_test, rf_pred),
        metrics.roc_auc_score(y_test, rf_prob),
        metrics.recall_score(y_test, rf_pred)
    ],

    "Top 6 SHAP Features": [
        metrics.accuracy_score(y_test, small_pred),
        metrics.roc_auc_score(y_test, small_prob),
        metrics.recall_score(y_test, small_pred)
    ]

}, index=["Accuracy", "ROC-AUC", "Recall"])

print("\nFinal Model Comparison:")
print(final.round(3))` }
];

const experimentDetails = {
  "1": {
    "courseOutcome": "HNAMCR1701.1",
    "aim": "Collect, clean, integrate and transform healthcare data for a specific disease, then build a binary classifier to predict disease presence or absence.",
    "theory": "Healthcare datasets contain clinical measurements and disease-related attributes. Before machine learning, raw data must be explored and prepared. Data preprocessing includes cleaning, handling missing values and outliers, removing irrelevant columns, encoding categorical values, addressing class imbalance and transforming features. The breast-cancer dataset used here contains measurements used to classify diagnosis as benign or malignant. Logistic Regression estimates the probability of a class and is suitable as a binary-classification baseline.",
    "equations": [
      "Logistic function:  p = 1 / (1 + e^(−z)), where z = β₀ + β₁x₁ + … + βₙxₙ.",
      "Prediction: ŷ = 1 if p ≥ 0.5, otherwise ŷ = 0.",
      "Accuracy = (TP + TN) / (TP + TN + FP + FN).",
      "Precision = TP / (TP + FP);  Recall = TP / (TP + FN);  F1 = 2 × Precision × Recall / (Precision + Recall).",
      "Standardization:  z = (x − μ) / σ."
    ],
    "algorithm": [
      "Collect the breast-cancer dataset from Kaggle or another approved repository.",
      "Load the dataset and inspect its dimensions, columns, data types and missing values.",
      "Clean the data by removing irrelevant columns and handling missing or invalid records.",
      "Encode the diagnosis target as binary values: benign = 0 and malignant = 1.",
      "Separate the input features (X) and target (y).",
      "Split the dataset into training and testing subsets using a stratified split.",
      "Fit a StandardScaler on the training features and transform both training and testing features.",
      "Train a Logistic Regression classifier on the prepared training data.",
      "Predict the test labels and evaluate using accuracy, confusion matrix and classification report."
    ],
    "implementation": [
      "The notebook downloads the Breast Cancer Wisconsin dataset with KaggleHub and reads data.csv using pandas.",
      "It removes id and Unnamed: 32, drops missing rows, and maps diagnosis B/M to 0/1.",
      "It uses an 80:20 stratified train-test split, StandardScaler and LogisticRegression.",
      "The final cells print predictions, accuracy, confusion matrix and classification report.",
      "Verification note: scaling is fitted only on training data and then applied to test data, avoiding test-set leakage. The current compact code drops missing rows; it does not implement every optional preprocessing item listed in the manual, such as outlier removal or resampling."
    ],
    "observations": [
      "Record the dataset shape, feature count and missing-value summary.",
      "Confirm that diagnosis contains two classes after encoding (0 = benign, 1 = malignant).",
      "Record the test accuracy and the four confusion-matrix values (TN, FP, FN, TP).",
      "Use recall and the classification report to assess how well malignant cases are detected; do not rely on accuracy alone."
    ],
    "conclusion": "Healthcare data was collected and prepared for binary breast-cancer classification. Logistic Regression was trained using scaled features and evaluated with accuracy, a confusion matrix and a classification report. The experiment demonstrates how a preprocessing pipeline and a machine-learning classifier can support disease prediction; its output is a decision-support result, not a standalone diagnosis."
  },
  "2": {
    "courseOutcome": "HNAMCR1701.2",
    "aim": "Perform Exploratory Data Analysis (EDA) of healthcare data, using 3D brain MRI scans and their segmentation labels.",
    "theory": "Exploratory Data Analysis is the initial examination of a dataset to understand its structure, quality, distributions, patterns and relationships before modelling. EDA includes data collection, variable understanding, cleaning, correlation analysis, choosing statistical methods and visualization. It can be univariate (one variable), bivariate (two variables) or multivariate (more than two variables). In this practical, EDA is applied to volumetric brain MRI data and segmentation masks to inspect slices and the spatial distribution of tissue/tumour labels.",
    "equations": [
      "Mean:  μ = (Σxᵢ) / n.",
      "Variance:  σ² = Σ(xᵢ − μ)² / n; standard deviation:  σ = √σ².",
      "Pearson correlation:  r = Σ[(xᵢ − x̄)(yᵢ − ȳ)] / √[Σ(xᵢ − x̄)² Σ(yᵢ − ȳ)²].",
      "A segmentation mask for class c can be represented as:  Mᶜ(i,j,k) = 1 when L(i,j,k) = c, otherwise 0."
    ],
    "algorithm": [
      "Obtain the 3D brain MRI scan and its corresponding segmentation-label volume.",
      "Install and import the required libraries, including nibabel, NumPy, Matplotlib and ipywidgets.",
      "Define the image path, verify that the file exists and load the MRI volume.",
      "Convert the image data to a NumPy array and inspect its dimensions and channels.",
      "Visualize a selected MRI slice and use an interactive slider to explore slices through the volume.",
      "Load the matching segmentation-label file and verify that its spatial dimensions match the MRI volume.",
      "Inspect the unique label values and identify the normal, edema, non-enhancing tumour and enhancing tumour classes.",
      "Create and visualize a binary mask for each label class.",
      "Use interactive controls to select a label class and browse its distribution across slices."
    ],
    "implementation": [
      "The notebook loads BRATS_001.nii.gz with nibabel and displays image dimensions and selected MRI channels.",
      "ipywidgets provides a slider for browsing slices and toggle buttons for choosing segmentation classes.",
      "NumPy creates masks for labels 0, 1, 2 and 3; Matplotlib displays them side by side.",
      "Verification corrections included robust 3D/4D volume handling, explicit file-existence checks and a check that MRI and label spatial dimensions agree."
    ],
    "observations": [
      "Record the MRI volume shape (height, width, depth and channel count) and the label-volume shape.",
      "Record the unique label values found in the segmentation file.",
      "Observe how the appearance of the brain changes across slices and channels.",
      "Compare the spatial locations of edema and tumour masks with the underlying MRI slice.",
      "The faculty manual describes this experiment as MRI EDA/visualization; it is not a tabular EDA exercise."
    ],
    "conclusion": "The 3D brain MRI and its segmentation labels were loaded, explored and visualized across slices. The four label classes helped illustrate the spatial distribution of normal tissue, edema, non-enhancing tumour and enhancing tumour. The experiment demonstrates how EDA and interactive visualization help understand complex medical-imaging data before further modelling."
  },
  "3": {
    "courseOutcome": "HNAMCR1701.3",
    "aim": "Apply AI to medical diagnosis using MRI/X-ray data, including visualization of MRI segmentation and CNN-based pneumonia classification from chest X-rays.",
    "theory": "Medical imaging modalities such as MRI, CT, ultrasound and X-rays provide information about internal body structures. MRI uses magnetic fields and radio-frequency signals to form detailed images and can be examined as a 3D volume. X-rays use high-energy electromagnetic radiation to create images of internal tissues. A Convolutional Neural Network (CNN) learns image features through convolution filters, reduces spatial dimensions through pooling, and uses dense layers for classification. Data augmentation increases training-image variation, while rescaling maps pixel values to a smaller numeric range.",
    "equations": [
      "2D convolution:  (I * K)(i,j) = ΣₘΣₙ I(i−m, j−n)K(m,n).",
      "Min-max pixel rescaling used here:  x' = x / 255, so x' ∈ [0,1].",
      "Sigmoid output:  p = 1 / (1 + e^(−z)).",
      "Binary cross-entropy:  L = −[y log(p) + (1−y) log(1−p)].",
      "Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2PR/(P+R)."
    ],
    "algorithm": [
      "Load and explore medical images. For MRI, inspect the 3D volume and corresponding segmentation labels.",
      "Obtain the chest X-ray dataset arranged into train, validation and test folders with Normal and Pneumonia classes.",
      "Install/import the image-processing and deep-learning libraries and extract the dataset.",
      "Resize images to a fixed size, convert them to grayscale and rescale pixel values to [0,1].",
      "Apply augmentation to training images only; rescale validation and test images without random augmentation.",
      "Create image generators that read images and labels from the directory structure.",
      "Build a CNN using convolution, max-pooling, flattening and dense layers; use a sigmoid output for two classes.",
      "Compile the model with the Adam optimizer, binary cross-entropy loss and accuracy metric.",
      "Train with validation data and callbacks such as EarlyStopping and ReduceLROnPlateau.",
      "Evaluate the model on the held-out test set using a confusion matrix, precision, recall and F1-score.",
      "Apply the same preprocessing to a new X-ray before obtaining a prediction."
    ],
    "implementation": [
      "The MRI section uses nibabel and interactive widgets to view 3D scans and segmentation masks.",
      "The X-ray section downloads the pneumonia dataset, creates grayscale 150×150 image generators and applies augmentation to training data.",
      "The CNN contains Conv2D/MaxPooling2D blocks followed by Flatten and Dense layers, ending with one sigmoid unit.",
      "The model uses Adam, binary_crossentropy, EarlyStopping with best-weight restoration and ReduceLROnPlateau.",
      "Verification corrections include checking MRI paths and label alignment, handling 3D/4D MRI shapes, flattening binary predictions before metric calculation, using the test generator without shuffling, and restoring the best validation-loss weights."
    ],
    "observations": [
      "The faculty dataset description reports 5,856 X-ray images: 4,192 training, 1,040 validation and 624 testing images. Your downloaded dataset version may differ, so record the counts printed by the generators.",
      "Record training and validation loss/accuracy across epochs.",
      "Record test loss and test accuracy after evaluation.",
      "Record the confusion matrix and the Normal/Pneumonia precision, recall and F1-scores.",
      "Inspect sample MRI slices and the four segmentation-label masks separately from the X-ray classifier results."
    ],
    "conclusion": "MRI volumes and their segmentation masks were explored visually, and a CNN was developed to classify chest X-rays as Normal or Pneumonia. Image rescaling and augmentation prepared the data, while Adam, binary cross-entropy and training callbacks supported model learning. Test metrics and the confusion matrix are used to evaluate performance. The model can assist image review but should not replace clinical judgement."
  },
  "4": {
    "courseOutcome": "HNAMCR1701.1",
    "aim": "Predict the presence or absence of heart disease using patient attributes and compare multiple machine-learning algorithms.",
    "theory": "Cardiovascular diseases affect the heart and blood vessels. Clinical attributes such as age, blood pressure, cholesterol, chest-pain type, fasting blood sugar, resting ECG, maximum heart rate and exercise-induced angina can be used to estimate heart-disease risk. Machine learning learns patterns between these patient attributes and the target label. The faculty manual describes data analysis, implementation of five classifiers and selection of a well-performing model.",
    "equations": [
      "Logistic Regression:  p(y=1|x) = 1 / (1 + e^(−(β₀ + βᵀx))).",
      "KNN prediction:  ŷ = majority class among the k nearest training samples.",
      "Accuracy = (TP+TN)/(TP+TN+FP+FN).",
      "Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2 × Precision × Recall/(Precision+Recall).",
      "Standard scaling:  z = (x−μ)/σ."
    ],
    "algorithm": [
      "Acquire the heart.csv dataset from the UCI heart-disease repository.",
      "Inspect the data, variable descriptions, data types and summary statistics.",
      "Preprocess the data by removing duplicate records, handling missing values and checking outliers with boxplots.",
      "Perform EDA using correlation analysis, heatmaps and boxplots to study relationships between attributes.",
      "Separate input attributes from the heart-disease target variable.",
      "Split the dataset into training and testing sets.",
      "Train five classifiers: Logistic Regression, K-Nearest Neighbors, Support Vector Machine, Random Forest and Decision Tree.",
      "Evaluate each model using accuracy and other classification metrics.",
      "Compare model performance and select the best-performing model for prediction."
    ],
    "implementation": [
      "The notebook reads heart.csv, detects the target column name (output, target or num), removes duplicates and converts fields to numeric values.",
      "It generates a correlation heatmap and boxplot, then uses imputation/scaling pipelines where required.",
      "It trains Logistic Regression, KNN, SVM, Random Forest and Decision Tree models and compares accuracy, precision, recall and F1-score.",
      "Implementation note: the supplied notebook drops oldpeak, slp and thall as specified in its code. The faculty manual describes these as dataset attributes, so this is a code-specific feature-removal choice rather than a general rule."
    ],
    "observations": [
      "Record dataset dimensions, target distribution and missing-value counts after cleaning.",
      "Use the heatmap to identify strongly correlated attributes and the boxplot to inspect possible outliers.",
      "Prepare a comparison table of accuracy, precision, recall and F1-score for all five classifiers.",
      "Identify the best model from the actual test results; do not assume a particular algorithm will always win."
    ],
    "conclusion": "The heart.csv dataset was cleaned and explored using statistical summaries, boxplots and a correlation heatmap. Five machine-learning classifiers were trained and compared using classification metrics. The best-performing model can then be used to estimate heart-disease status from patient attributes. Such predictions are decision-support information and require clinical assessment."
  },
  "5": {
    "courseOutcome": "HNAMCR1701.3",
    "aim": "Develop a medical-information extraction pipeline for unstructured clinical text using NLP and SciSpaCy.",
    "theory": "Natural Language Processing (NLP) is a branch of AI that enables computers to analyze, understand and process human language. Clinical notes contain unstructured text, medical terminology, abbreviations, diagnoses, symptoms, medicines and treatment details. General-purpose NLP may not recognize this domain vocabulary accurately, so biomedical language models such as SciSpaCy are used. Named Entity Recognition (NER) identifies spans of text and assigns labels such as disease or chemical. Rule-based matching can then identify structured patterns such as medicine dosages.",
    "equations": [
      "NER output:  clinical text → {(entity span, entity label)}.",
      "A dosage pattern in this practical is a sequence matching: CHEMICAL token(s) + numeric value + unit (mg, ml, mcg, g or %).",
      "Precision = correct extracted entities / all extracted entities; Recall = correct extracted entities / all reference entities. These are evaluation definitions; the supplied notebook prints extracted matches rather than calculating a gold-standard score."
    ],
    "algorithm": [
      "Install spaCy, SciSpaCy, biomedical language models and supporting packages.",
      "Import pandas, spaCy, SciSpaCy, displaCy and Matcher.",
      "Load the clinical transcription dataset and inspect sample records.",
      "Prepare a sample clinical note containing diseases and prescribed medicines.",
      "Load en_core_sci_sm and process the sample text; display detected entities.",
      "Repeat using en_core_sci_md and compare the extracted entities.",
      "Load en_ner_bc5cdr_md to recognize disease and chemical entities.",
      "Visualize recognized entities using displaCy.",
      "Remove records with missing transcription text and select a reproducible sample.",
      "Create a rule-based Matcher pattern for a chemical followed by a number and dosage unit.",
      "Run the matcher on the sample note and on selected clinical transcriptions; display the matched dosage spans."
    ],
    "implementation": [
      "The notebook supports mtsample.csv and mtsamples.csv file-name variants and reads the transcription column with pandas.",
      "It compares two SciSpaCy scientific models and the BC5CDR biomedical NER model.",
      "displaCy renders recognized entities in the clinical note.",
      "spaCy Matcher uses the CHEMICAL entity type, a numeric token and a dosage unit to locate dosage expressions."
    ],
    "observations": [
      "Record entities and labels produced by each of the three models for the same sample sentence.",
      "Observe that the specialized BC5CDR model labels disease and chemical entities.",
      "Capture the displaCy visualization of the identified entities.",
      "Record dosage spans found in the sample note and the selected clinical transcriptions.",
      "The matcher only finds patterns matching its defined token sequence; it is not a complete medication-safety or prescription-understanding system."
    ],
    "conclusion": "An NLP pipeline using spaCy and SciSpaCy was developed to extract medical entities from unstructured clinical text. Pre-trained biomedical NER models identified disease and chemical entities, while displaCy visualized the results. A rule-based Matcher was also used to identify drug-dosage expressions. The experiment demonstrates how NLP can organize clinical information and support healthcare data analysis."
  },
  "6": {
    "courseOutcome": "HNAMCR1701.3",
    "aim": "Predict disease risk from patient voice-measurement data for Parkinson’s disease using machine-learning classification.",
    "theory": "Parkinson’s disease is a progressive neurological disorder associated with loss of dopaminergic neurons and symptoms such as tremor, bradykinesia, rigidity and postural instability. Voice measurements can contain patterns associated with the disease. The Oxford Parkinson’s Disease Detection Dataset contains 195 voice recordings from 31 people (23 with Parkinson’s disease); status is 1 for Parkinson’s disease and 0 for healthy. Attributes include fundamental-frequency variation, jitter, shimmer, noise-to-harmonics measures (NHR/HNR) and nonlinear measures such as RPDE and DFA.",
    "equations": [
      "Accuracy = (TP+TN)/(TP+TN+FP+FN).",
      "Recall = TP/(TP+FN); Precision = TP/(TP+FP); F1 = 2PR/(P+R).",
      "Cohen’s Kappa:  κ = (pₒ − pₑ)/(1 − pₑ), where pₒ is observed agreement and pₑ is expected agreement by chance.",
      "Standardization used for scale-sensitive models:  z = (x−μ)/σ."
    ],
    "algorithm": [
      "Load the Parkinson’s voice dataset from a CSV file.",
      "Inspect the dataset shape, data types and missing values.",
      "Visualize the status distribution and compare selected voice attributes such as NHR, HNR and RPDE by status.",
      "Plot numeric feature distributions to inspect spread, skewness and possible outliers.",
      "Separate the patient voice features from the status target; remove the subject-name identifier.",
      "Split the dataset into training and testing subsets.",
      "Define classification models including Logistic Regression, Naive Bayes, Decision Tree, Random Forest, KNN and SVM.",
      "Train each model and predict on training and testing data.",
      "Evaluate accuracy, confusion matrix, recall, classification report, wrong predictions and Cohen’s Kappa.",
      "Compare results and identify a suitable model."
    ],
    "implementation": [
      "The supplied notebook loads parkinsons.csv, plots status and the NHR/HNR/RPDE features, and displays numeric distributions.",
      "It uses a stratified 80:20 split and removes name and status from the input feature matrix.",
      "It trains six models using pipelines with StandardScaler for Logistic Regression, Naive Bayes, KNN and SVM.",
      "It reports training/test accuracy, confusion matrices, recall, Cohen’s Kappa, wrong predictions and classification reports.",
      "The dataset contains multiple recordings from some participants; a random row split can place recordings from the same person in both train and test sets. Treat the result as a lab exercise rather than independent patient-level validation."
    ],
    "observations": [
      "Record the dataset dimensions, class counts and missing-value summary.",
      "Compare the distributions of NHR, HNR and RPDE for status 0 and status 1.",
      "Record train and test accuracy for every classifier.",
      "Record confusion matrix, recall and Cohen’s Kappa for each model; compare false negatives as well as overall accuracy.",
      "Use the actual outputs from your run rather than copying assumed accuracy values."
    ],
    "conclusion": "The Oxford Parkinson’s voice dataset was explored and visualized, and multiple machine-learning classifiers were trained to distinguish healthy and Parkinson’s voice recordings. Models were compared using accuracy, recall, confusion matrix, classification report and Cohen’s Kappa. The experiment demonstrates the potential of voice features and ML for supporting early risk assessment, while clinical diagnosis remains the responsibility of healthcare professionals."
  },
  "7": {
    "courseOutcome": "HNAMCR1701.3",
    "aim": "Classify Amazon Health and Personal Care product reviews into positive and negative sentiment categories using NLP.",
    "theory": "Natural Language Processing enables computers to process and analyze human language. Sentiment analysis, also called opinion mining, identifies the emotional polarity expressed in text, such as a product review. A supervised pipeline uses labelled reviews, text preprocessing, feature extraction and a classifier. TF-IDF represents words numerically while reducing the influence of terms that occur in many documents. Logistic Regression learns a decision boundary from these numerical text features.",
    "equations": [
      "TF(t,d) = count of term t in document d / total terms in d.",
      "IDF(t) = log(N / df(t)), where N is the number of documents and df(t) is the number of documents containing t.",
      "TF-IDF(t,d) = TF(t,d) × IDF(t).",
      "Cosine similarity:  cos(u,v) = (u·v)/(‖u‖‖v‖).",
      "Logistic probability:  p = 1/(1+e^(−z)); binary prediction uses a decision threshold.",
      "Accuracy = (TP+TN)/(TP+TN+FP+FN); F1 = 2PR/(P+R)."
    ],
    "algorithm": [
      "Install and import the required NLP, visualization and machine-learning libraries.",
      "Read the Amazon Health and Personal Care review dataset.",
      "Remove neutral reviews (rating 3) and convert ratings into binary labels: 4–5 positive, 1–2 negative.",
      "Balance the positive and negative classes by downsampling the majority class.",
      "Visualize review word-count distributions for both sentiment classes.",
      "Download English stopwords and initialize a lemmatizer.",
      "Preprocess each review by lowercasing, removing punctuation, removing stopwords and lemmatizing tokens.",
      "Split the processed text and sentiment labels into stratified training and testing subsets.",
      "Fit a TF-IDF vectorizer on training text and transform both subsets.",
      "Train a Logistic Regression classifier on the training vectors.",
      "Evaluate using accuracy, classification report and confusion matrix.",
      "Save and reload the trained model and vectorizer, then predict sentiment for new reviews.",
      "Load the spaCy large English model and compare token-vector similarity using cosine similarity."
    ],
    "implementation": [
      "The notebook reads the JSON Lines file reviews_Health_and_Personal_Care_5.json and uses reviewText and overall.",
      "It removes 3-star reviews, maps 4–5 stars to positive and 1–2 stars to negative, then balances the classes.",
      "NLTK stopwords and WordNetLemmatizer are used in process_reviews; TF-IDF is limited to 10,000 features.",
      "LogisticRegression is trained and evaluated; pickle saves sentiment_model.pkl and vectorizer.pkl.",
      "The final spaCy section loads en_core_web_lg and computes pairwise token similarity for “king man woman”."
    ],
    "observations": [
      "Record the positive/negative counts before and after balancing.",
      "Observe the word-count distribution for positive and negative reviews.",
      "Record TF-IDF training/testing matrix shapes and model training/testing accuracy.",
      "Record precision, recall, F1-score and confusion matrix for both classes.",
      "Check predictions for the three sample reviews and record the spaCy token-similarity values.",
      "The dataset is product-review data from the Health and Personal Care category; sentiment labels represent review ratings, not clinical outcomes."
    ],
    "conclusion": "Amazon Health and Personal Care reviews were cleaned and converted into binary sentiment labels. Text preprocessing and TF-IDF vectorization prepared the reviews for Logistic Regression classification. The model was evaluated using accuracy, a classification report and a confusion matrix, then saved for reuse. The experiment demonstrates how NLP can summarize customer opinion from large collections of product reviews."
  },
  "8": {
    "courseOutcome": "HNAMCR1701.4",
    "aim": "Develop an explainable machine-learning model for diabetes prediction and identify the patient features that influence its predictions using SHAP.",
    "theory": "Explainable AI (XAI) makes model behaviour understandable to people. In healthcare, transparency is important because clinicians need to understand why a model assigns a risk score or suggests a diagnosis. SHAP (SHapley Additive exPlanations) uses Shapley values from cooperative game theory to assign each feature a contribution to a prediction. Global explanations summarize feature influence across a dataset; local explanations show how features contribute to one patient’s prediction. The practical trains Logistic Regression and Random Forest models on the Pima Indians Diabetes dataset and interprets the Random Forest with SHAP.",
    "equations": [
      "SHAP additive explanation:  f(x) = φ₀ + Σᵢ φᵢ, where φ₀ is the baseline output and φᵢ is feature i’s contribution.",
      "Mean absolute SHAP importance for feature i:  Importance(i) = (1/n) Σⱼ |φᵢⱼ|.",
      "Logistic probability:  p = 1/(1+e^(−z)).",
      "ROC-AUC measures ranking ability across classification thresholds; Accuracy = (TP+TN)/(TP+TN+FP+FN)."
    ],
    "algorithm": [
      "Load the Pima Indians Diabetes dataset and inspect its dimensions and outcome distribution.",
      "Identify physiologically invalid zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI.",
      "Replace those zeros with missing values and separate features from the Outcome target.",
      "Create a stratified 75:25 training/testing split and impute missing values using medians calculated from training data only.",
      "Train a scaled Logistic Regression baseline and a Random Forest classifier.",
      "Evaluate both models using accuracy, precision, recall, F1-score and ROC-AUC.",
      "Generate a confusion matrix, classification report and ROC curve.",
      "Create a SHAP TreeExplainer for the Random Forest and calculate SHAP values for test patients.",
      "Use summary and bar plots for global feature importance; use force and waterfall plots for individual predictions.",
      "Use dependence plots to inspect the effects of Glucose, BMI and Age.",
      "Rank features by mean absolute SHAP value and compare reduced-feature Random Forest models using stratified 5-fold cross-validation.",
      "Train a final reduced-feature model and compare its test metrics with the full-feature model."
    ],
    "implementation": [
      "The notebook loads diabetes.csv when available or uses the dataset URL, replaces selected zero values with NaN and imputes using training medians.",
      "It trains Logistic Regression and RandomForestClassifier, then evaluates accuracy, precision, recall, F1 and ROC-AUC.",
      "TreeExplainer generates SHAP values for the Random Forest; summary, bar, force, waterfall and dependence plots provide global and local explanations.",
      "Features are ranked by mean absolute SHAP value; top-feature subsets are compared using 5-fold ROC-AUC before fitting a reduced model.",
      "Faculty-manual sample observations: Random Forest test accuracy 0.740 and ROC-AUC 0.813; the top-6 model sample accuracy 0.760 and ROC-AUC 0.818. These are reference outputs from the manual, not guaranteed results on every run."
    ],
    "observations": [
      "Record dataset shape, outcome counts, zero counts in the five selected columns, and remaining missing values after imputation.",
      "Compare Logistic Regression and Random Forest test metrics.",
      "The faculty manual reports global SHAP importance led by Glucose (0.116), BMI (0.065), Age (0.044) and Insulin (0.030).",
      "Inspect the summary plot to see both feature importance and the direction of feature effects.",
      "Use force/waterfall plots to explain high- and low-risk patient predictions, and dependence plots for Glucose, BMI and Age.",
      "Compare the full-feature and top-6-feature model results; use the values generated by your own run in the final record."
    ],
    "conclusion": "An explainable machine-learning model was developed to predict diabetes from patient health parameters. Logistic Regression and Random Forest were evaluated, and SHAP was used to explain global feature importance and individual patient predictions. Glucose, BMI and Age were among the most influential features in the faculty-manual results. SHAP-based feature selection also demonstrated how a smaller model can retain or improve performance. XAI improves transparency, but explanations must be validated and used with clinical oversight."
  }
} as const;

export default function Home() {
  const [selected, setSelected] = useState(1);
  const [copied, setCopied] = useState(false);
  const activeExperiment = experiments.find((experiment) => experiment.id === selected)!;
  const hasCode = activeExperiment.code.trim().length > 0;
  const details = experimentDetails[
  String(activeExperiment.id) as keyof typeof experimentDetails
];

  async function copyCode() {
    if (!hasCode) return;
    try {
      await navigator.clipboard.writeText(activeExperiment.code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
      alert("Copy failed. Please select and copy the code manually.");
    }
  }

  return (
    <main className="page">
      <div className="container">
        <header className="topbar">
          <a className="brand" href="#" aria-label="CodeShelf home"><span className="brand-mark">&lt;/&gt;</span><span>CodeShelf</span></a>
          <span className="top-label">HEALTHCARE AI · EXPERIMENT LIBRARY</span>
        </header>
        <section className="intro">
          <p className="eyebrow">YOUR PRACTICAL WORKSPACE</p>
          <h1>Healthcare AI <span>Code Library</span></h1>
          <p className="subtitle">Eight healthcare AI experiments with theory, equations, algorithms, implementation notes, observations, conclusions and code.</p>
          <div className="intro-meta"><span className="meta-dot" /><span>8 experiments</span><span className="meta-divider">·</span><span>8 code sections with lab notes</span></div>
        </section>
        <section className="workspace">
          <aside className="experiment-list">
            <div className="list-heading"><div><h2>Experiments</h2><p>Select an experiment to view its notes and code</p></div><span className="count">08</span></div>
            <div className="rows">
              {experiments.map((experiment) => (
                <button className={`experiment-row ${selected === experiment.id ? "active" : ""}`} key={experiment.id} onClick={() => { setSelected(experiment.id); setCopied(false); }} type="button" aria-current={selected === experiment.id ? "true" : undefined}>
                  <span className="row-number">{String(experiment.id).padStart(2, "0")}</span>
                  <span className="row-copy"><span className="row-name">{experiment.name}</span><span className="row-status">{experiment.code ? "Theory + code added" : "Awaiting code"}</span></span>
                  <span className="row-arrow">›</span>
                </button>
              ))}
            </div>
          </aside>
          <section className="code-panel">
            <div className="code-heading"><div className="selected-title"><p className="eyebrow">SELECTED EXPERIMENT · {String(activeExperiment.id).padStart(2, "0")}</p><h2>{activeExperiment.name}</h2><span className={`language ${hasCode ? "language-ready" : ""}`}>{activeExperiment.language}</span></div>
              <button className={`copy-button ${copied ? "copied" : ""}`} onClick={copyCode} type="button" disabled={!hasCode}><span aria-hidden="true">{copied ? "✓" : "▢"}</span>{copied ? "Copied!" : "Copy Code"}</button>
            </div>
            <div className={`code-window ${!hasCode ? "empty-code-window" : ""}`}>
              <div className="window-bar"><div className="window-dots"><i /><i /><i /></div><span>experiment-{activeExperiment.id}.{hasCode ? "py" : "txt"}</span><span className="window-spacer" /><span className="window-label">{hasCode ? "SOURCE CODE" : "NO CODE YET"}</span></div>
              {hasCode ? <pre><code>{activeExperiment.code}</code></pre> : <div className="empty-state"><div className="empty-icon">&lt;/&gt;</div><h3>Code will appear here</h3><p>Send the code for this experiment in your next message. I’ll add it to this section.</p></div>}
            </div>
            <p className="helper-text">{hasCode ? <>Click <strong>Copy Code</strong> to copy the complete experiment code.</> : <>This experiment is set up and <strong>waiting for its code.</strong></>}</p>

            <section className="notes-section">
              <div className="notes-heading">
                <p className="eyebrow">FACULTY-MANUAL BASED LAB NOTES · {details.courseOutcome}</p>
                <h3>Experiment record</h3>
                <p>Short, practical notes aligned with the supplied lab manual and the code in this section.</p>
              </div>
              <div className="notes-grid">
                <article className="note-card note-wide"><h4>1. Aim</h4><p>{details.aim}</p></article>
                <article className="note-card note-wide"><h4>2. Theory</h4><p>{details.theory}</p></article>
                <article className="note-card"><h4>3. Important equations</h4><ul>{details.equations.map((item, index) => <li key={index}><code>{item}</code></li>)}</ul></article>
                <article className="note-card"><h4>4. Algorithm</h4><ol>{details.algorithm.map((item, index) => <li key={index}>{item}</li>)}</ol></article>
                <article className="note-card note-wide"><h4>5. Implementation</h4><ul>{details.implementation.map((item, index) => <li key={index}>{item}</li>)}</ul></article>
                <article className="note-card"><h4>6. Observations</h4><ul>{details.observations.map((item, index) => <li key={index}>{item}</li>)}</ul></article>
                <article className="note-card note-wide"><h4>7. Conclusion</h4><p>{details.conclusion}</p></article>
              </div>
            </section>

          </section>
        </section>
        <footer>Healthcare AI &amp; Machine Learning · Practical Experiment Code Library</footer>
      </div>
    </main>
  );
}
