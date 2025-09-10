import pandas as pd
from sklearn.tree import export_text, plot_tree
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

# --- Data Preparation ---
# Create a simple dataset with house features and their prices
data = {
        'House_Number': [405, 407, 450],
        'Build_Year': [2010, 1998, 2020],
        'Price': [200000, 300000, 400000]
}

# Convert the data dictionary into a pandas DataFrame for easy manipulation
df = pd.DataFrame(data)

# Define the target variable (what we want to predict)
y = df['Price']

# Select the features used for prediction (do NOT include the target itself)
featurenames = ['House_Number', 'Build_Year']
X = df[featurenames]

# --- Model Training ---
# Initialize the DecisionTreeRegressor (a regression model that learns decision rules)
DoxxModel = DecisionTreeRegressor(random_state=1)

# Train the model on the data (fit the tree to the features and target)
DoxxModel.fit(X, y)

# --- Making Predictions ---
# Use the trained model to predict prices for the same input data
predictions = DoxxModel.predict(X)
print(predictions)  # Output the predicted prices for each house

# --- Model Interpretation ---
# Print a text-based summary of the decision rules learned by the tree
tree_rules = export_text(DoxxModel, feature_names=featurenames)
print(tree_rules)

# Visualize the decision tree structure as a diagram
plt.figure(figsize=(10, 6))
plot_tree(DoxxModel, feature_names=featurenames, filled=True)
plt.show()
