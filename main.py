import sys
from algorithms import find_s, id3_decision_tree, backpropagation, clustering_comparison, knn_classifier, lwr_regression

def print_menu():
    print("""
===================================================
    🤖 MACHINE LEARNING ALGORITHM SUITE
===================================================
1. Find-S Concept Learning
2. ID3 Decision Tree
3. Backpropagation Neural Network
4. K-Means vs EM Clustering
5. K-Nearest Neighbours (KNN)
6. Locally Weighted Regression
0. Exit
===================================================
""")

def main():
    while True:
        print_menu()
        c = input("Select [0-6]: ").strip()
        if c == '1': find_s.run()
        elif c == '2': id3_decision_tree.run()
        elif c == '3': backpropagation.run()
        elif c == '4': clustering_comparison.run()
        elif c == '5': knn_classifier.run()
        elif c == '6': lwr_regression.run()
        elif c == '0': break

if __name__ == "__main__":
    main()
