import sys
import math
import numpy as np
import symnmfmodule
from sklearn.metrics import silhouette_score


def init_H(W, k):
    """Initializes the H matrix uniformly based on the W matrix's mean."""
    m = np.mean(W)
    np.random.seed(1234)
    return np.random.uniform(0, 2 * np.sqrt(m / k), (len(W), k))


def Symnmf(data, k):
    """Executes SymNMF clustering and returns the cluster assignments."""
    try:
        W = symnmfmodule.norm(data)
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1) 

    W = np.array(W)
    H_init = init_H(W, k)

    try:
        result = symnmfmodule.symnmf(H_init.tolist(), W.tolist())
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)

    return np.argmax(np.array(result), axis=1)



def get_dist_sq(p1, p2):
    """Calculates squared Euclidean distance between two points."""
    return sum((p1[j] - p2[j]) ** 2 for j in range(len(p1)))


# The following Kmeans function is identical to the K-means algorithm
# implemented in assignment 1 (kmeans.py).
def Kmeans(data, K):
    """Runs the K-means algorithm and returns the final centroids."""
    dim = len(data[0])
    centroids = [p[:] for p in data[:K]]
    epsilon = 0.0001
    max_iter = 300

    for iteration in range(max_iter):
        # Create K empty clusters
        clusters = [[] for _ in range(K)]

        # Assign each point to the closest centroid
        for p in data:
            min_dist = float('inf')
            closest_index = -1

            for i in range(K):
                # Calculate Euclidean distance squared
                dist_sq = sum((p[j] - centroids[i][j]) ** 2 for j in range(dim))

                if dist_sq < min_dist:
                    min_dist = dist_sq
                    closest_index = i

            clusters[closest_index].append(p)

        # Update centroids
        new_centroids = []
        max_shift = 0.0

        for i in range(K):
            cluster_points = clusters[i]
            if not cluster_points:
                # Edge case: Empty cluster. Keep old centroid.
                new_centroids.append(centroids[i])
                continue

            # Calculate mean
            new_c = []
            for d in range(dim):
                sum_coord = sum(pt[d] for pt in cluster_points)
                new_c.append(sum_coord / len(cluster_points))

            new_centroids.append(new_c)

            # Check shift (Euclidean distance)
            shift = math.sqrt(sum((new_c[d] - centroids[i][d]) ** 2 for d in range(dim)))
            if shift > max_shift:
                max_shift = shift

        # Check convergence
        centroids_converged = True
        for i in range(K):
            shift = math.sqrt(sum((new_centroids[i][d] - centroids[i][d]) ** 2 for d in range(dim)))
            if shift >= epsilon:
                centroids_converged = False
                break

        centroids = new_centroids

        if centroids_converged:
            break

    return centroids


def assign_labels(data, centroids):
    """Assigns each point to a cluster given the final K-means centroids."""
    K = len(centroids)
    labels = [0] * len(data)

    for idx, p in enumerate(data):
        min_dist = float('inf')
        closest_index = -1
        for i in range(K):
            dist_sq = get_dist_sq(p, centroids[i])
            if dist_sq < min_dist:
                min_dist = dist_sq
                closest_index = i
        labels[idx] = closest_index

    return labels


def parse_args():
    """Parses and validates command line arguments."""
    if len(sys.argv) != 3:
        print("An Error Has Occurred")
        sys.exit(1)
        
    k_str, file_name = sys.argv[1:]
    try:
        k = int(k_str)
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)
    return k, file_name


def read_data(file_name):
    """Reads the data points from the specified file."""
    data = []
    try:
        with open(file_name, 'r') as f:
            for line in f:
                if not line.strip():
                    continue
                point = [float(x) for x in line.strip().split(',')]
                data.append(point)
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)
        
    if not data:
        print("An Error Has Occurred")
        sys.exit(1)
    return data


def main():
    """Main execution flow for comparing SymNMF and K-means."""
    k, file_name = parse_args()
    data = read_data(file_name)
    
    labels_symnmf = Symnmf(data, k)
    centroids = Kmeans(data, k)
    labels_kmeans = assign_labels(data, centroids)
    
    data_np = np.array(data)
    score_symnmf = silhouette_score(data_np, labels_symnmf)
    score_kmeans = silhouette_score(data_np, labels_kmeans)

    print(f"nmf: {score_symnmf:.4f}")
    print(f"kmeans: {score_kmeans:.4f}")


if __name__ == "__main__":
    main()