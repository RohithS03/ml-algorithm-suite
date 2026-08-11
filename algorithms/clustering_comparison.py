from sklearn import datasets
from sklearn.metrics import accuracy_score
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

def run():
    print("\n--- K-MEANS vs EM CLUSTERING ---")
    iris = datasets.load_iris()
    X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.3, random_state=42)
    km = KMeans(n_clusters=3, random_state=42).fit(X_train)
    gmm = GaussianMixture(n_components=3, random_state=42).fit(X_train)
    print(f"K-Means Accuracy: {accuracy_score(y_test, km.predict(X_test))*100:.2f}%")
    print(f"EM (GMM) Accuracy: {accuracy_score(y_test, gmm.predict(X_test))*100:.2f}%")
