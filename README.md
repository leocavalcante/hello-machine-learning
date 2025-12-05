# My First ML Model 🌸

The "Hello, World!" of Machine Learning — a simple flower classifier built with Python and scikit-learn.

## What is this?

This project demonstrates the fundamentals of **supervised learning** by building a Decision Tree classifier that predicts Iris flower species based on petal and sepal measurements.

Perfect for beginners who want to understand:
- How machine learning works at a basic level
- The standard ML workflow (load → split → train → predict → evaluate)
- How Decision Trees make decisions (with visualization!)

## Quick Start

### Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/hello-machine-learning.git
cd hello-machine-learning

# Install dependencies with uv
uv sync
```

### Run the Model

```bash
# Train and evaluate the classifier
uv run my_first_model.py

# Visualize the decision tree
uv run visualize_tree.py
```

## What You'll Learn

### The ML Workflow

```
1. LOAD DATA      → Get features (X) and labels (y)
2. SPLIT DATA     → Training set to learn, test set to evaluate
3. CREATE MODEL   → Choose an algorithm (Decision Tree)
4. TRAIN (fit)    → Model learns patterns from training data
5. PREDICT        → Model guesses labels for new data
6. EVALUATE       → Measure accuracy on test set
```

### The Iris Dataset

- **150 samples** of iris flowers
- **4 features**: sepal length, sepal width, petal length, petal width
- **3 classes**: setosa, versicolor, virginica

### Decision Tree Visualization

Run `visualize_tree.py` to generate a visual representation of how the model makes decisions:

![Decision Tree](decision_tree.png)

The tree shows the actual rules the model learned — like "if petal width ≤ 0.8cm, it's a setosa flower."

## Project Structure

```
hello-machine-learning/
├── my_first_model.py    # Main script with detailed explanations
├── visualize_tree.py    # Generate decision tree visualization
├── decision_tree.png    # Output visualization
├── pyproject.toml       # Project dependencies
└── README.md
```

## Dependencies

- [scikit-learn](https://scikit-learn.org/) — Machine learning library
- [matplotlib](https://matplotlib.org/) — Visualization

## Next Steps

Once you understand this example, try:

- 🔄 Different algorithms (KNN, Random Forest, Logistic Regression)
- 📊 Different datasets (digits, wine, breast cancer — all built into scikit-learn!)
- 🎛️ Hyperparameter tuning
- 🧠 Understanding overfitting vs underfitting

## License

[MIT](LICENSE)
