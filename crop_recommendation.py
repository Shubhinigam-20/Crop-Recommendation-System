import pandas as pd
import matplotlib.pyplot as plt
data=pd.read_csv("Crop_prediction_model/Crop_recommendation.csv")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import joblib
#EDA
print(data.head())
print(data.shape)
print(data.columns)
print(data.isnull().sum())
print(data.duplicated().sum())
print(data["label"].value_counts())
print(data.describe())
plt.figure(figsize=(12,6))
data["label"].value_counts().plot(kind="bar")
plt.xlabel("Crop")
plt.ylabel("Number of Samples")
plt.title("Crop Distribution")
plt.xticks(rotation=45)
plt.show()
plt.hist(data["N"],bins=20)
plt.xlabel("Nitrogen")
plt.ylabel("Number of Samples")
plt.title("Nitrogen Distribution")
plt.show()
plt.hist(data["P"],bins=20)
plt.xlabel("Phosphorus")
plt.ylabel("Number of Samples")
plt.title("Phosphorus Distribution")
plt.show()

plt.hist(data["K"],bins=20)
plt.xlabel("Potassium")
plt.ylabel("Number of Samples")
plt.title("Potassium Distribution")

plt.show()
plt.hist(data["temperature"],bins=20)
plt.xlabel("Temperature")
plt.ylabel("Number of Samples")
plt.title("Temperature Distribution")

plt.show()
plt.hist(data["humidity"],bins=20)
plt.xlabel("Humidity")
plt.ylabel("Number of Samples")
plt.title("Humidity Distribution")

plt.show()
plt.hist(data["ph"],bins=20)
plt.xlabel("ph")
plt.ylabel("Number of Samples")
plt.title("ph Distribution")

plt.show()
plt.hist(data["rainfall"],bins=20)
plt.xlabel("rainfall")
plt.ylabel("Number of Samples")
plt.title("Rainfall Distribution")

plt.show()

# EDA complete
# Separate features and target
x=data.drop("label",axis=1)
y=data["label"]
print(x.head())
print(y.head())

# Split the data into training and testing sets
x_train,x_test,y_train,y_test=train_test_split(
    x,y,test_size=0.2,random_state=42
)

# Create the model
model=RandomForestClassifier(random_state=42)
model.fit(x_train,y_train)

joblib.dump(model,"crop_model.pkl")
print("Model saved successfully")

# Make predictions
y_pred=model.predict(x_test)
print(y_pred[:10])

accuracy=accuracy_score(y_test,y_pred)
print("Accuracy: ",accuracy)

print(classification_report(y_test,y_pred))

# Confusion matrix
cm=confusion_matrix(y_test,y_pred)
plt.imshow(cm)
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j,i,cm[i,j],ha="center",va="center")
plt.show()

# predict crop for new input

N=float(input("Enter Nitrogen (N): "))
P=float(input("Enter Phosphorus (P): "))
K=float(input("Enter Potassium (K): "))
temperature=float(input("Enter temperature: "))
humidity=float(input("Enter Humidity: "))
ph=float(input("Enter pH: "))
rainfall=float(input("Enter rainfall: "))

new_data=pd.DataFrame([{
    "N":N,
    "P":P,
    "K":K,
    "temperature":temperature,
    "humidity":humidity,
    "ph":ph,
    "rainfall":rainfall
}])

prediction=model.predict(new_data)
print("Recommended Crop: ",prediction[0])