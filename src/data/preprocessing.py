import numpy as np


def preprocess_mnist(images: np.ndarray) -> np.ndarray:
    raise NotImplementedError("Chức năng tiền xử lý MNIST chưa được cài đặt.")


def preprocess_external_image(
    image: np.ndarray, return_steps: bool = False
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    raise NotImplementedError("Chức năng xử lý ảnh ngoài chưa được cài đặt.")
