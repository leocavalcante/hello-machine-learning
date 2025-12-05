"""
🌸 My First Machine Learning Model 🌸

This script teaches you the fundamentals of supervised learning
by building a classifier that predicts flower species.

WHAT IS SUPERVISED LEARNING?
- You give the model examples WITH correct answers (labels)
- The model learns patterns from these examples
- Then it can predict answers for NEW, unseen data

Think of it like studying flashcards before an exam!
"""

# ============================================================
# STEP 1: Import the tools we need
# ============================================================
from sklearn.datasets import load_iris          # A famous dataset for learning
from sklearn.model_selection import train_test_split  # To split our data
from sklearn.tree import DecisionTreeClassifier      # Our ML algorithm
from sklearn.metrics import accuracy_score           # To measure how well we did

print("=" * 60)
print("🌸 Welcome to Your First ML Model!")
print("=" * 60)

# ============================================================
# STEP 2: Load the dataset
# ============================================================
# The Iris dataset contains measurements of 150 iris flowers
# Each flower has 4 measurements and belongs to 1 of 3 species

print("\n📊 STEP 1: Loading the Iris dataset...")

iris = load_iris()

# Let's understand what we have:
X = iris.data      # The FEATURES (input) - flower measurements
y = iris.target    # The LABELS (output) - which species (0, 1, or 2)

print(f"   • Total samples: {len(X)}")
print(f"   • Features per sample: {X.shape[1]}")
print(f"   • Feature names: {iris.feature_names}")
print(f"   • Species to predict: {list(iris.target_names)}")

# Let's look at ONE example:
print(f"\n   📝 Example of ONE flower:")
print(f"      Measurements: {X[0]}")
print(f"      Species (label): {iris.target_names[y[0]]}")

# ============================================================
# STEP 3: Split data into TRAINING and TESTING sets
# ============================================================
# WHY? We need to test our model on data it has NEVER seen
# Otherwise, it's like giving students the exact exam questions to study!

print("\n✂️  STEP 2: Splitting data into training and testing sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # Use 20% for testing, 80% for training
    random_state=42     # Makes results reproducible
)

print(f"   • Training samples: {len(X_train)} (the model learns from these)")
print(f"   • Testing samples: {len(X_test)} (we'll test the model on these)")

# ============================================================
# STEP 4: Create and train the model
# ============================================================
# A Decision Tree is like playing "20 questions"
# It asks yes/no questions about features to classify things

print("\n🌳 STEP 3: Creating a Decision Tree classifier...")

model = DecisionTreeClassifier(random_state=42)

print("   • Model created! Now let's train it...")

# THIS IS WHERE THE MAGIC HAPPENS ✨
# The model looks at all training examples and learns the patterns
model.fit(X_train, y_train)

print("   • ✅ Training complete! The model has learned from the data.")

# ============================================================
# STEP 5: Make predictions on test data
# ============================================================
print("\n🔮 STEP 4: Making predictions on test data...")

predictions = model.predict(X_test)

# Let's see a few predictions vs actual values:
print("\n   First 5 predictions vs actual:")
print("   " + "-" * 40)
for i in range(5):
    predicted_species = iris.target_names[predictions[i]]
    actual_species = iris.target_names[y_test[i]]
    match = "✅" if predictions[i] == y_test[i] else "❌"
    print(f"   {match} Predicted: {predicted_species:12} | Actual: {actual_species}")

# ============================================================
# STEP 6: Evaluate the model
# ============================================================
print("\n📈 STEP 5: Evaluating the model...")

accuracy = accuracy_score(y_test, predictions)
print(f"   • Accuracy: {accuracy * 100:.1f}%")
print(f"   • Correct predictions: {int(accuracy * len(y_test))}/{len(y_test)}")

# ============================================================
# STEP 7: Try it yourself! Make a prediction
# ============================================================
print("\n" + "=" * 60)
print("🎯 Let's make a prediction with NEW data!")
print("=" * 60)

# Let's invent a flower measurement and see what species it might be:
new_flower = [[5.0, 3.5, 1.5, 0.2]]  # [sepal_length, sepal_width, petal_length, petal_width]

print(f"\n   New flower measurements:")
print(f"   • Sepal length: {new_flower[0][0]} cm")
print(f"   • Sepal width:  {new_flower[0][1]} cm")
print(f"   • Petal length: {new_flower[0][2]} cm")
print(f"   • Petal width:  {new_flower[0][3]} cm")

prediction = model.predict(new_flower)
predicted_species = iris.target_names[prediction[0]]

print(f"\n   🌸 Prediction: This flower is likely a '{predicted_species}'!")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("🎓 WHAT YOU JUST LEARNED:")
print("=" * 60)
print("""
1. LOAD DATA      → Got features (X) and labels (y)
2. SPLIT DATA     → Training set to learn, test set to evaluate
3. CREATE MODEL   → Chose Decision Tree algorithm
4. TRAIN (fit)    → Model learned patterns from training data
5. PREDICT        → Model guessed labels for new data
6. EVALUATE       → Measured accuracy on test set

This is the core workflow for ALL supervised learning! 🚀
""")
