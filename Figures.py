import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from Train import X_train, y_train, X_test, y_test
#AI Note - Drafted with AI assistance
# Fit the tree and grab test predictions
tree = DecisionTreeRegressor(max_depth=6, random_state=42)
tree.fit(X_train, y_train)
tree_preds = tree.predict(X_test)

# 1. Predicted vs. Actual plot
plt.figure(figsize=(7, 5))
plt.scatter(y_test, tree_preds, alpha=0.15, s=8)
min_val = min(y_test.min(), tree_preds.min())
max_val = max(y_test.max(), tree_preds.max())
plt.plot([min_val, max_val], [min_val, max_val], linestyle='--')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Predicted vs. Actual Price (Decision Tree)")
plt.tight_layout()
plt.savefig("pred_vs_actual.png", dpi=150)
plt.close()

# 2. Feature importance plot
importances = pd.Series(tree.feature_importances_, index=X_train.columns).sort_values()
plt.figure(figsize=(6, 4))
importances.plot(kind='barh')
plt.xlabel("Feature Importance")
plt.title("Feature Importances (Decision Tree)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
