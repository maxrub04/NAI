import random
import math
import copy
from collections import Counter

def load_data():
    with open("/Users/maxxxxx/PycharmProjects/nai_mpp2/iris_training.txt", "r") as f:
        data = []
        labels = []
        for line in f:
            if line.strip():
                values = [x.strip() for x in line.split('\t') if x.strip()]
                samples = [float(x.replace(',', '.')) for x in values[:4]]
                data.append(samples)
                labels.append(values[4])
    return data, labels


def euclidean(point1, point2):
    squared_sum = 0
    for i in range(len(point1)):
        squared_sum += (point1[i] - point2[i]) ** 2
    return math.sqrt(squared_sum)

def assign_clusters(data, centroids):
    clusters = [[] for i in range(len(centroids))]
    for idx, point in enumerate(data):
        distances = [euclidean(point, centroid) for centroid in centroids]
        cluster_index = distances.index(min(distances))
        clusters[cluster_index].append(idx)
    return clusters

def update_centroids(data, clusters):
    updated_centroids = []
    dimension = len(data[0])
    for cluster in clusters:
        if cluster:
            mean = []
            for j in range(dimension):
                coordinate_sum = 0
                for i in cluster:
                    coordinate_sum += data[i][j]
                mean.append(coordinate_sum / len(cluster))
        else:
            mean = [random.random() for i in range(dimension)]
        updated_centroids.append(mean)
    return updated_centroids

def calculate_ssd(data, clusters, centroids):
    ssd = 0.0
    for i, cluster in enumerate(clusters):
        for idx in cluster:
            ssd += euclidean(data[idx], centroids[i]) ** 2
    return ssd

def  calculate_entropy(cluster_labels):
    total = len(cluster_labels)
    if total == 0:
        return 0.0
    label_counts = Counter(cluster_labels)
    entropy = 0.0
    for count in label_counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy

def main():
    data, labels = load_data()
    n = len(data)

    while True:
        try:
            k = int(input("number of clusters NOT LESS THEN 3: "))
            if k >= 3:
                break
            else:
                print("k must be at least 3.")
        except ValueError:
            print("Invalid input. Please enter an integer.")

    indices = random.sample(range(n), k)
    centroids = [copy.deepcopy(data[i]) for i in indices]

    prev_clusters = None
    iteration = 0
    while True:
        iteration += 1
        clusters = assign_clusters(data, centroids)
        ssd = calculate_ssd(data, clusters, centroids)
        print(f"Iteration # {iteration}: Sum of Squared Distances = {ssd:.4f}")

        if clusters == prev_clusters:
            break
        prev_clusters = clusters
        centroids = update_centroids(data, clusters)

    for i, cluster in enumerate(clusters):
        cluster_labels = [labels[idx] for idx in cluster]
        entropy = calculate_entropy(cluster_labels)
        print(f"\nCluster {i+1} (size={len(cluster)}): Entropy = {entropy:.4f}")
        for idx in cluster:
            print(f"  Data: {data[idx]} Class4: {labels[idx]}")

main()