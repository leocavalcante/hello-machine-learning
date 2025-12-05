"""
🌳 Visualize the Decision Tree 🌳

This script shows you HOW the model makes decisions!
A Decision Tree works by asking yes/no questions about the features.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Load and train (same as before)
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(random_state=42, max_depth=3)  # Limit depth for cleaner visualization
model.fit(X_train, y_train)

# Create the visualization
print("🌳 Generating Decision Tree visualization...")
print("\nThis shows the ACTUAL RULES the model learned!\n")

plt.figure(figsize=(20, 10))
plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,           # Color nodes by class
    rounded=True,          # Rounded box corners
    fontsize=10,
    proportion=True        # Show proportions instead of counts
)

plt.title("🌳 How the Decision Tree Classifies Flowers\n(Read from top to bottom)", fontsize=16)
plt.tight_layout()

# Save to file
output_file = "decision_tree.png"
plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
print(f"✅ Tree saved to: {output_file}")

# Also show in terminal what the rules are:
print("\n" + "=" * 60)
print("📖 HOW TO READ THE TREE:")
print("=" * 60)
print("""
Each box shows:
• The QUESTION being asked (e.g., "petal width <= 0.8")
• If TRUE → go LEFT, if FALSE → go RIGHT
• The predicted CLASS at that node
• The distribution of samples

The colors represent:
🟠 Orange = setosa
🟢 Green = versicolor  
🟣 Purple = virginica

Starting from the TOP:
1. First question: Is petal width <= 0.8 cm?
   - If YES → It's definitely setosa! (100% accurate)
   - If NO → Ask more questions...

This is exactly how humans might classify flowers too!
""")

print(f"\n🖼️  Open '{output_file}' to see the full tree visualization!")
