import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

data_set = pd.read_csv("diabetes.csv")
areye_not_ziro =["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for i in areye_not_ziro:
    data_set[i] = data_set[i].replace(0,np.nan)
    mean = int(data_set[i].mean(skipna=True))
    data_set[i] = data_set[i].replace(np.nan, mean)

rows , cols = data_set.shape
data = data_set.iloc[:,:8]
label = data_set.iloc[:,8]
x_train,x_test,y_train,y_test = train_test_split(data, label, test_size=0.2 , random_state=42)
for k in range (1,51):
    KN = KNeighborsClassifier(k)
    KN.fit(x_train,y_train)
    y_pred=KN.predict(x_test)


acc = accuracy_score(y_test,y_pred)
print("accuracy: {:.2f}".format(acc*100))

list_inf_user = []
print("etelaat khod ra vared konid: ")
information=["Pregnancies" , "Glucose" , "BloodPressure" , "SkinThickness" , "Insulin" , "BMI" , "DiabetesPedigreeFunction" , "Age"]

for inf in information:
    inf_user=float(input("{}: ".format(inf)))
    list_inf_user.append(inf_user)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

hads = KN.predict(x_train)
ehtemal=KN.predict_proba(x_train)

if hads[0]==1:
    print("diabet dari")
else:
    print("diabet nadari")
