import numpy as np
import string
from pathlib import Path


# Constants
ALPHABET = string.ascii_uppercase
ALPHABET_IDX = {ch: i for i, ch in enumerate(ALPHABET)}
INPUT_DIM = len(ALPHABET)
LEARNING_RATE = 0.1
MAX_EPOCHS = 100

def clean_text(text):
    return ''.join(ch for ch in text.upper() if ch in ALPHABET)

def compute_letter_frequencies(text):
    text = clean_text(text)
    total = len(text)
    freqs = np.zeros(INPUT_DIM)
    if total == 0:
        return freqs
    for ch in text:
        freqs[ALPHABET_IDX[ch]] += 1
    return freqs / total

def load_dataset(base_path):
    X, y, class_labels = [], [], []
    for lang_folder in sorted(base_path.iterdir()):
        if lang_folder.is_dir():
            label = lang_folder.name
            if label not in class_labels:
                class_labels.append(label)
            label_index = class_labels.index(label)
            for file_path in lang_folder.glob("*.txt"):
                text = file_path.read_text(encoding="utf-8")
                vec = compute_letter_frequencies(text)
                X.append(vec)
                y.append(label_index)
    return np.array(X), np.array(y), class_labels

def train_perceptrons(X_train, y_train, num_classes):
    weights = np.random.randn(num_classes, INPUT_DIM)
    bias = np.random.randn(num_classes)

    for epoch in range(MAX_EPOCHS):
        error_count = 0
        for i in range(len(X_train)):
            xi = X_train[i]
            target_class = y_train[i]
            for class_idx in range(num_classes):
                net = np.dot(weights[class_idx], xi) + bias[class_idx]
                output = 1 if net > 0 else 0
                desired = 1 if class_idx == target_class else 0
                if output != desired:
                    error = desired - output
                    weights[class_idx] += LEARNING_RATE * error * xi
                    bias[class_idx] += LEARNING_RATE * error
                    error_count += 1
        if error_count == 0:
            break
    return weights, bias

def predict_language(text, weights, bias, class_labels):
    vec = compute_letter_frequencies(text)
    outputs = []
    for i in range(len(weights)):
        if np.dot(weights[i], vec) + bias[i] > 0:
            outputs.append(1)
        else:
            outputs.append(0)
    if any(outputs):
        return class_labels[outputs.index(1)]
    else:
        scores = []
        for i in range(len(weights)):
            scores.append(np.dot(weights[i], vec) + bias[i])
        return class_labels[int(np.argmax(scores))]


def evaluate_model(test_path, weights, bias, class_labels):
    X_test, y_test, _ = load_dataset(test_path)
    y_pred = []

    for vec in X_test:
        outputs = [1 if np.dot(weights[i], vec) + bias[i] > 0 else 0 for i in range(len(weights))]
        if any(outputs):
            pred_class = outputs.index(1)
        else:
            scores = [np.dot(weights[i], vec) + bias[i] for i in range(len(weights))]
            pred_class = int(np.argmax(scores))
        y_pred.append(pred_class)

    def calculate_metrics(y_true, y_pred, class_labels):
        metrics = {label: {"TP": 0, "FP": 0, "FN": 0, "support": 0} for label in class_labels}

        for true_idx, pred_idx in zip(y_true, y_pred):
            true = class_labels[true_idx]
            pred = class_labels[pred_idx]

            if true == pred:
                metrics[true]["TP"] += 1
            else:
                metrics[pred]["FP"] += 1
                metrics[true]["FN"] += 1
            metrics[true]["support"] += 1

        for label in class_labels:
            TP = metrics[label]["TP"]
            FP = metrics[label]["FP"]
            FN = metrics[label]["FN"]
            support = metrics[label]["support"]

            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            metrics[label]["precision"] = precision
            metrics[label]["recall"] = recall
            metrics[label]["f1_score"] = f1_score

        return metrics

    def calculate_accuracy(y_true, y_pred):
        correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
        return correct / len(y_true)

    accuracy = calculate_accuracy(y_test, y_pred)
    print(f"Accuracy: {accuracy:.2f}")

    metrics = calculate_metrics(y_test, y_pred, class_labels)

    print("Classification Report:")
    print(f"{'Class':<12}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}")
    for label in class_labels:
        precision = metrics[label]["precision"]
        recall = metrics[label]["recall"]
        f1_score = metrics[label]["f1_score"]
        support = metrics[label]["support"]
        print(f"{label:<12}{precision:<12.2f}{recall:<12.2f}{f1_score:<12.2f}")


def classify_custom_text(weights, bias, class_labels):
    print("\nProvide any text ")
    user_input = input("Enter text:\n")
    predicted_lang = predict_language(user_input, weights, bias, class_labels)
    print(f"\n Predicted Language: **{predicted_lang}**")

def verify_dataset_structure(base_path):
    languages = [f for f in base_path.iterdir() if f.is_dir()]
    if len(languages) < 3:
        raise ValueError("Dataset must contain at least 3 language folders.")

    for lang_dir in languages:
        txt_files = list(lang_dir.glob("*.txt"))
        if len(txt_files) < 10:
            raise ValueError(f"Language '{lang_dir.name}' must contain at least 10 text files.")
        for file_path in txt_files:
            text = file_path.read_text(encoding="utf-8")
            paragraphs = [p for p in text.strip().split("\n") if p.strip()]
            if len(paragraphs) < 2:
                raise ValueError(f" File '{file_path.name}' in '{lang_dir.name}' must contain at least two paragraphs.")

    #print(" Dataset structure verified: 3+ languages, 10+ files each, 2+ paragraphs per file.")


if __name__ == "__main__":
    train_path = Path("/Users/maxxxxx/PycharmProjects/nai_mpp3/training data")
    test_path = Path("/Users/maxxxxx/PycharmProjects/nai_mpp3/tests")

    verify_dataset_structure(train_path)
    verify_dataset_structure(test_path)

    X_train, y_train, class_labels = load_dataset(train_path)

    weights, bias = train_perceptrons(X_train, y_train, num_classes=len(class_labels))

    evaluate_model(test_path, weights, bias, class_labels)

    classify_custom_text(weights, bias, class_labels)

