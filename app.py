import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle
df = pd.read_csv("C:\\Users\\Ashokmep\\Desktop\\diabetis_data.csv")
X=df[["Glucose","BloodPressure"]]
y=df["Diabetis"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(X_train,y_train)
pickle.dump(model,open("model.pkl","wb"))
predictions=model.predict([[80,60]])
print(predictions)
print("Diabetis prediction model completed")

