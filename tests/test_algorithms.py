import pytest
from algorithms.knn_classifier import run

def test_knn_run(capsys):
    run()
    captured = capsys.readouterr()
    assert "--- KNN CLASSIFIER ---" in captured.out
    assert "accuracy" in captured.out
