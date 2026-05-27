import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

data=pd.read_csv("dataset.csv",index_col=0)
print(data.head())
print(data.info())
print(data.isnull().sum())
print(data.describe())

sns.scatterplot(x=data['TV'], y=data['Sales'])
plt.title("TV Advertising vs Sales")
plt.xlabel("TV Advertising Budget")
plt.ylabel("Sales")
plt.show()

sns.heatmap(data.corr(),annot=True)
plt.show()

X = data[['TV']]
y = data['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(predictions)

error = mean_absolute_error(y_test, predictions)
print("Mean Absolute Error:", error)

plt.scatter(y_test, predictions)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()