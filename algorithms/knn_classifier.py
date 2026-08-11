from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def run():
    print("\n--- KNN CLASSIFIER ---")
    iris = datasets.load_iris()
    X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)
    knn = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train)
    print(classification_report(y_test, knn.predict(X_test)))
