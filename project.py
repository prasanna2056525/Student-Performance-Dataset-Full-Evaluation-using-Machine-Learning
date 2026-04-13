import pandas as pd 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np 

#load dataset

data = pd.read_csv("Student_Performance.csv")

#input and output data

X = data[['study_hours']]
y = data['overall_score']

# train model

model = LinearRegression()
model.fit(X,y)
predicted_scores = model.predict(X)

# valid regression metrics

mae=mean_absolute_error(y,predicted_scores)
mse = mean_squared_error(y,predicted_scores)
rmse = np.sqrt(mse)
r2= r2_score(y,predicted_scores)

#show results

print('Mean Absolute Error:',mae)
print('Mean Squared Error:',mse)
print('Root Mean Squared Error:',rmse)

print ("R2 Score:",r2)

plt.figure(figsize=(10,6))
plt.hist(data['overall_score'],bins=30,color='skyblue',edgecolor='black')
plt.title('Distribution of overall exam score')
plt.xlabel('Overal Scores')
plt.ylabel('No of Students')
plt.grid(True)
plt.show() 

#Scatter and Regression Line
plt.figure(figsize=(10,6))
plt.scatter(X,y,color='blue',label="Actual Scores")
plt.plot(X,predicted_scores,color='red',label = 'Predicted Scores(RegressionLines)')

plt.title('Model Predection vs Actual Scores')
plt.xlabel('Study Hours')
plt.ylabel('Final Output')
plt.grid(True)
plt.show() 






