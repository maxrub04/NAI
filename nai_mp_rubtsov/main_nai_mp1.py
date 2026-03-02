import math
import csv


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


def euclidean_distance(a, b):
    distance_squared = sum((a[i] - b[i]) ** 2 for i in range(len(a)))
    return math.sqrt(distance_squared)


def find_nearest_neighbors(training_data, test_sample, k):
    distances = [
        (train, euclidean_distance(test_sample[:-1], train[:-1]))
        for train in training_data
    ]
    sorted_distances = sorted(distances, key=lambda x: x[1])
    return [neighbor[0] for neighbor in sorted_distances[:k]]


def predict_class(neighbors):
    class_counts = {}
    for neighbor in neighbors:
        label = neighbor[-1]
        class_counts[label] = class_counts.get(label, 0) + 1
    return max(class_counts, key=class_counts.get)



def calculate_accuracy(training_data, test_data, k):
    def get_nearest_labels(distances, k):
        nearest_neighbors = sorted(distances)[:k]
        labels = []
        for neighbor in nearest_neighbors:
            labels.append(neighbor[1])
        return labels

    def most_common(labels):
        return max(set(labels), key=labels.count)

    correct_predictions = 0

    for test in test_data:
        distances = [(euclidean_distance(test[:-1], train[:-1]), train[-1]) for train in training_data]

        nearest_labels = get_nearest_labels(distances, k)
        predicted_label = most_common(nearest_labels)

        if predicted_label == test[-1]:
            correct_predictions += 1

    accuracy = (correct_predictions / len(test_data)) * 100
    return correct_predictions, accuracy


def classify_new_samples(training_data, k):
    while True:
        user_input = input("Enter attributes separated by spaces (or type 'stop' to stop): ")
        if user_input.lower() == 'stop':
            break
        try:
            new_sample = [float(x.replace(',', '.')) for x in user_input.split()]
            if len(new_sample) != len(training_data[0]) - 1:
                print("Error: Please enter the correct number of attributes.")
                continue
            neighbors = find_nearest_neighbors(training_data, new_sample + [None], k)
            print(f"Predicted class: {predict_class(neighbors)}")
        except ValueError:
            print("Invalid input. Please enter numeric values only.")


if __name__ == "__main__":
    training_data = read_data_from_file("/Users/maxxxxx/PycharmProjects/nai_mp_rubtsov/iris_training.txt")
    test_data = read_data_from_file("/Users/maxxxxx/PycharmProjects/nai_mp_rubtsov/iris_test.txt")

    while True:
        user_input = input("Enter the value of k (or type 'stop' to exit): ")
        if user_input.lower() == 'stop':
            break
        try:
            k = int(user_input)
            correct, accuracy = calculate_accuracy(training_data, test_data, k)
            print(f"Correctly classified samples: {correct}")
            print(f"Classification accuracy: {accuracy:.2f}%")
            classify_new_samples(training_data, k)
        except ValueError:
            print("Invalid input. Please enter an integer for k.")