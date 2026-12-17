import unittest
import numpy as np
from main import nearest_neighbour


class TestNearestNeighbour(unittest.TestCase):

    def test1(self):

        training_images = np.array([
            [0.0, 0.0],
            [1.0, 1.0],
            [0.5, 0.5]
        ])

        training_labels = np.array([3, 2, 9])

        new_image = np.array([0.9, 0.9])

        result = nearest_neighbour(new_image, training_images, training_labels,1        )

        self.assertEqual(result, 2)


    def test2(self):

        training_images = np.array([
            [0.0, 0.0],
        ])

        training_labels = np.array([3])

        new_image = np.array([1, 1])

        result = nearest_neighbour(new_image,training_images,training_labels,1        )

        self.assertEqual(result, 3)


if __name__ == '__main__':
    unittest.main()
