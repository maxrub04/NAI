import numpy as np

# Константы
INPUT_DIM = 2  # Размерность входных данных (например, x1, x2)
LEARNING_RATE = 0.1  # Скорость обучения
MAX_EPOCHS = 100  # Максимальное количество эпох

# Искусственные данные для обучения (X_train: координаты, y_train: метки классов)
X_train = np.array([
    [2, 1], [1, -1], [-2, -1], [-1, 2], [1.5, 1.5], [-1.5, -1.5]
])

y_train = np.array([0, 1, 2, 0, 0, 2])  # Метки классов для каждого набора координат

num_classes = 3  # Количество классов (0, 1, 2)


# Функция обучения (используется из вашего вопроса)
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


# Обучение модели
weights, bias = train_perceptrons(X_train, y_train, num_classes)

# Печать результатов
print("Обученные веса:")
print(weights)
print("\nОбученные смещения:")
print(bias)


# Проверка (предсказание классов для новых данных)
def predict(X, weights, bias):
    predictions = []
    for xi in X:
        scores = [np.dot(weights[class_idx], xi) + bias[class_idx] for class_idx in range(len(weights))]
        predictions.append(np.argmax(scores))  # Класс с максимальным выходом
    return predictions


# Тестовые данные
X_test = np.array([
    [2, 2],  # Должно быть близко к классу 0
    [-2, -2],  # Должно быть близко к классу 2
    [0.5, -0.5]  # Должно быть близко к классу 1
])

# Предсказания
predictions = predict(X_test, weights, bias)
print("\nТестовые данные:")
print(X_test)
print("\nПредсказанные классы:")
print(predictions)
