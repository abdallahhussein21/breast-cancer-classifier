from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

def get_models(random_state=42):
    return {
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state, max_depth=5),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(50,), max_iter=1000, random_state=random_state),
    }
