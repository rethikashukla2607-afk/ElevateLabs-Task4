import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load your dataset
df = pd.read_csv('Housing.csv') # Ensure your file name matches

# 2. Preprocess: Convert categorical text to numbers
# Replace binary columns
df = df.replace({'yes': 1, 'no': 0})

# Convert 'furnishingstatus' into numerical columns (One-Hot Encoding)
df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)

# 3. Define X and y
# Using 'area' as requested, plus other numeric features for better accuracy
X = df[['area', 'bedrooms', 'bathrooms', 'stories', 'parking', 'mainroad', 'airconditioning']]
y = df['price']

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Fit Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Evaluate
y_pred = model.predict(X_test)
print(f"MAE: {mean_absolute_error(y_test, y_pred)}")
print(f"MSE: {mean_squared_error(y_test, y_pred)}")
print(f"R^2 Score: {r2_score(y_test, y_pred)}")

# 1. Visualize the regression line
# Since you used multiple features, we plot 'area' vs 'price' for the visualization
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.scatter(X_test['area'], y_test, color='gray', label='Actual Prices')
# To plot the line, we use the model's prediction
plt.scatter(X_test['area'], y_pred, color='red', label='Predicted Prices', alpha=0.5)
plt.xlabel('Area')
plt.ylabel('Price')
plt.title('House Price: Actual vs Predicted')
plt.legend()
plt.show()

# 2. Interpret Coefficients
# This shows how much each feature affects the price
coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("\n--- Model Interpretation ---")
print(coefficients)
print(f"\nIntercept: {model.intercept_}")