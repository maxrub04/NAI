import csv
import random


def read_data_from_file(filename):

    def clean_row(row):
        return [float(value) if i < len(row) - 1 else value
                for i, value in enumerate([col.strip().replace(',', '.') for col in row if col.strip()])]

    processed_data = []
    with open(filename, 'r') as file:
        reader = csv.reader(file, delimiter='\t')
        for row in reader:
            cleaned_row = clean_row(row)
            if cleaned_row:
                processed_data.append(cleaned_row)
    return processed_data


def load_data(file_path):
    data = read_data_from_file(file_path)

    X = [row[:-1] for row in data]
    y = [1 if row[-1] == 'Iris-setosa' else 0 for row in data]

    combined = [(X[i], y[i]) for i in range(len(X))]

    random.shuffle(combined)

    X_shuffled = [item[0] for item in combined]
    y_shuffled = [item[1] for item in combined]

    return X_shuffled, y_shuffled


def scalar_product(vector1, vector2):
    result = 0
    for i in range(len(vector1)):
        result += vector1[i] * vector2[i]
    return result


def train_perceptron(X, y, learning_rate=0.1, epochs=50):
    num_samples = len(X)
    num_features = len(X[0])
    weights = [random.uniform(-1, 1) for _ in range(num_features)]
    bias = 0.0

    epoch = 0
    while epoch < epochs:
        for i in range(num_samples):
            y_pred = scalar_product(X[i], weights) + bias
            y_pred = 1 if y_pred >= 0 else 0
            error = y[i] - y_pred
            if error != 0:
                for j in range(num_features):
                    weights[j] += learning_rate * error * X[i][j]
                bias += learning_rate * error
            epoch += 1

    return weights, bias



def predict(X, weights, bias):
    predictions = []
    for x in X:
        y_pred = scalar_product(x, weights) + bias
        predictions.append(1 if y_pred >= 0 else 0)
    return predictions


def evaluate(X, y, weights, bias):
    y_pred = predict(X, weights, bias)
    correct = sum(1 for i in range(len(y_pred)) if y_pred[i] == y[i])
    accuracy = (correct / len(y)) * 100
    print(f"Correctly classified: {correct}/{len(y)}")
    print(f"Accuracy: {accuracy:.2f}%")


def user_input_predict(weights, bias):
    print("Enter feature values separated by spaces, or type 'stop' to stop:")
    while True:
        user_input = input("Sample: ")
        if user_input.lower() == 'stop':
            break
        try:
            sample = [float(x) for x in user_input.split()]
            y_pred = scalar_product(sample, weights) + bias
            result = 1 if y_pred >= 0 else 0
            print("Predicted Class:", "Iris-setosa - 1" if result == 1 else "Other - 0")
        except ValueError:
            print("Invalid input. Please enter numeric values.")


X_train, y_train = load_data("/Users/maxxxxx/PycharmProjects/nai_mpp2/iris_training.txt")
X_test, y_test = load_data("/Users/maxxxxx/PycharmProjects/nai_mpp2/iris_test.txt")

weights, bias = train_perceptron(X_train, y_train)

evaluate(X_test, y_test, weights, bias)

user_input_predict(weights, bias)
