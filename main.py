


import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.neighbors import KNeighborsClassifier
from skimage.transform import resize
import time
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

k=2
size = 28
TRAIN_SIZE = 60000
TEST_SIZE = 200


def show_test_results(X_test, Y_test, model_predict):

    correct_images = []
    wrong_images = []

    for i in range(len(X_test)):

        image = X_test[i]
        prediction = model_predict(image, X_train, Y_train, k)
        expected = Y_test[i]

        if prediction == expected:
            if len(correct_images) < 17:
                correct_images.append((image, prediction, expected))

        else:
            if len(wrong_images) < 3:
                wrong_images.append((image, prediction, expected))

        if len(correct_images) == 17 and len(wrong_images) == 3:
            break

    results = correct_images + wrong_images

    cols = 5
    rows = 4

    plt.figure(figsize=(12, 8))

    for i, (image, prediction, expected) in enumerate(results):

        plt.subplot(rows, cols, i + 1)

        plt.imshow(image.reshape(size, size), cmap="gray")

        color = "green" if prediction == expected else "red"

        plt.title(
            f"Pred: {prediction} | Praw: {expected}",
            color=color
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Poprawne:", len(correct_images))
    print("Błędne:", len(wrong_images))

def resize_images(images_flat, target_size):
    images_2d = images_flat.reshape(-1, 28, 28)
    resized = np.empty((len(images_2d), target_size, target_size), dtype=np.float32)

    for i, img in enumerate(images_2d):
        resized[i] = resize(img,(target_size, target_size),anti_aliasing=True, preserve_range=True,)

    return resized.reshape(len(resized), -1).astype(np.float32)


def plot(X_data, y_data, title_size=14):

    reducer = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto")
    X_2d = reducer.fit_transform(X_data)

    plt.figure(figsize=(9, 7))
    scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1],c=y_data,cmap="Set1", s=150,alpha=0.8,    )


    handles, labels = scatter.legend_elements()
    plt.legend(handles, [str(i) for i in range(3)], title="Cyfra")

    plt.xlabel("Wymiar 1")
    plt.ylabel("Wymiar 2")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()




mnist = fetch_openml("mnist_784", version=1, as_frame=False,parser="liac-arff")

X = mnist.data
Y = mnist.target.astype(np.uint8)






X_train = X[:TRAIN_SIZE]
Y_train = Y[:TRAIN_SIZE]

X_test = X[TRAIN_SIZE:TRAIN_SIZE + TEST_SIZE]
Y_test = Y[TRAIN_SIZE:TRAIN_SIZE + TEST_SIZE]


X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0


X_train = resize_images(X_train, size)
X_test = resize_images(X_test, size)

def nearest_neighbour(new_image, training_images, training_labels,k):

    differences = training_images - new_image

    squared_differences = differences ** 2
    distances = np.sum(squared_differences, axis=1) ** 0.5

    nearest_indices = np.argsort(distances)[:k]
    nearest_labels = training_labels[nearest_indices]
    prediction = np.argmax(np.bincount(nearest_labels))



    return prediction


model = None
current_k = None


def nearest_neighbour_sklearn(new_image, training_images, training_labels,k):
    global model, current_k
    if model is None or current_k != k:
        model = KNeighborsClassifier(
            n_neighbors=k,
            metric='euclidean'
        )

        model.fit(training_images, training_labels)

        current_k = k
    prediction = model.predict(new_image.reshape(1, -1))

    return prediction[0]
if __name__ == "__main__":
    correct = 0

    start = time.perf_counter()
    for i in range(TEST_SIZE):
    #    if   round(i/TEST_SIZE*100) % 10== 0:
    #       print(i/TEST_SIZE)


        image = X_test[i]

        prediction = nearest_neighbour(image,X_train,Y_train,k)

        if prediction == Y_test[i]:
            correct += 1
    end = time.perf_counter()
    WrittenAlgTime = end - start

    correct_sklearn = 0
    start = time.perf_counter()
    for i in range(TEST_SIZE):
      #  if round(i / TEST_SIZE * 100) % 10 == 0:
     #       print(i / TEST_SIZE)

        image = X_test[i]

        prediction = nearest_neighbour_sklearn(image, X_train, Y_train, k)

        if prediction == Y_test[i]:
            correct_sklearn += 1
    end = time.perf_counter()
    SklearnAlgTime = end - start



    accuracy = (correct / TEST_SIZE) * 100
    accuracy_sklearn = (correct_sklearn / TEST_SIZE) * 100

    print("Dokładność:", round(accuracy, 2), " Dokładność sklearn:", round(accuracy_sklearn, 2), " czas:", WrittenAlgTime, "s czas sklearn :", SklearnAlgTime, "s" )


    #plot(X_train, Y_train, title_size=size)

    #show_test_results(X_test, Y_test,nearest_neighbour)