import os
import matplotlib.pyplot as plt
import pandas as pd
import xgboost as xgb
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# basically loading the datasets
trainMain = pd.read_parquet("adsc_C_probability_train.parquet")
trainSweep = pd.read_parquet("adsc_A_sweep.parquet")
trainData = pd.concat([trainMain, trainSweep], ignore_index=True)

testData = pd.read_parquet("adsc_D_probability_test.parquet")
noiseB1 = pd.read_parquet("adsc_B1_tlis_mission_noise.parquet")
noiseB2 = pd.read_parquet("adsc_B2_low_flyby_noise.parquet")

# keeping only the starting conditions and burn errors so the model doesnt cheat (excluding the last one so the model can predict it)
featureCols = [
    "parking_altitude_km", "num_intermediate_burns", "intermediate_dv_kms",
    "tli_dv_kms", "theta0_deg", "total_dv_kms", "coast_days",
    "sigma_dv_ms", "sigma_pointing_deg", "sigma_timing_s",
    "jacobi_tli_plan", "tli_dv_err_ms", "tli_point_err_deg", "tli_time_err_s",
    "int_dv_err_ms", "int_point_err_deg", "int_time_err_s",
    "t_tli_days", "jacobi_parking", "jacobi_tli", "energy_regime_id",
    "tli_x", "tli_y", "tli_z", "tli_vx", "tli_vy", "tli_vz"
]

# js cleaning the data by dropping rows with missing outcomes and converting the feature columns to numeric values
def cleanData(dataFrame):
    dataFrame = dataFrame.dropna(subset=["outcome"]).copy()
    for colName in featureCols:
        dataFrame[colName] = pd.to_numeric(dataFrame[colName], errors="coerce")
    return dataFrame

trainData = cleanData(trainData)
testData = cleanData(testData)
noiseB1 = cleanData(noiseB1)
noiseB2 = cleanData(noiseB2)

# changing the row texts into numbers, since it can't understand words?
encoder = LabelEncoder()
yTrain = encoder.fit_transform(trainData["outcome"])
yTest = encoder.transform(testData["outcome"])

# give extra weight to rare outcomes like moon impact so the model doesnt ignore them
sampleWeights = compute_sample_weight(class_weight="balanced", y=yTrain)

print("Training XGBoost:")
model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=10,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
model.fit(trainData[featureCols], yTrain, sample_weight=sampleWeights)

# test the model on the 10k unseen missions and print the scores
testPreds = model.predict(testData[featureCols])
testAcc = accuracy_score(yTest, testPreds)
print(f"\n Main Test Set Accuracy: {testAcc * 100:.2f}%")
print(classification_report(yTest, testPreds, target_names=encoder.classes_, zero_division=0))

# first confusion matrix for the main test set
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(
    yTest, testPreds, display_labels=encoder.classes_,
    cmap="Blues", xticks_rotation=25, colorbar=False, ax=ax
)
plt.title(f"Main Test Set Confusion Matrix ({testAcc * 100:.2f}% Accuracy)")
plt.tight_layout()
plt.savefig("cm_main_test.png", dpi=300)
plt.close()

# side by side confusion matrices for B1 and B2
plt.figure(figsize=(13, 5.5))

plt.subplot(1, 2, 1)
yTrueB1 = encoder.transform(noiseB1["outcome"])
yPredB1 = model.predict(noiseB1[featureCols])
accB1 = accuracy_score(yTrueB1, yPredB1)
print(f"B1 Accuracy: {accB1 * 100:.2f}%")
ConfusionMatrixDisplay.from_predictions(yTrueB1, yPredB1, display_labels=encoder.classes_, labels=[0, 1, 2, 3, 4], cmap="Blues", xticks_rotation=25, colorbar=False, ax=plt.gca())
plt.title(f"B1 Burn Error Noise ({accB1 * 100:.2f}% Accuracy)")

plt.subplot(1, 2, 2)
yTrueB2 = encoder.transform(noiseB2["outcome"])
yPredB2 = model.predict(noiseB2[featureCols])
accB2 = accuracy_score(yTrueB2, yPredB2)
print(f"B2 Accuracy: {accB2 * 100:.2f}%")
ConfusionMatrixDisplay.from_predictions(yTrueB2, yPredB2, display_labels=encoder.classes_, labels=[0, 1, 2, 3, 4], cmap="Blues", xticks_rotation=25, colorbar=False, ax=plt.gca())
plt.title(f"B2 Burn Error Noise ({accB2 * 100:.2f}% Accuracy)")

plt.tight_layout()
plt.savefig("cm_noise_files.png", dpi=300)
plt.close()

# importance plot 
fig, ax = plt.subplots(figsize=(8, 5))
xgb.plot_importance(model, max_num_features=10, importance_type="gain", ax=ax, show_values=False)
plt.title("Top 10 Most Important Features (XGBoost Gain)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.close()
