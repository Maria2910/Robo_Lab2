import cv2
import numpy as np

# Загружаем изображение
image = cv2.imread('face.jpg')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# Функция для тонкой настройки параметров Канни
def apply_canny_drawing(img, low_threshold=50, high_threshold=150, blur_kernel=5):
    # Легкое размытие для уменьшения шума
    blurred = cv2.GaussianBlur(img, (blur_kernel, blur_kernel), 0)

    # Применяем фильтр Канни
    edges = cv2.Canny(blurred, low_threshold, high_threshold)

    # Создаем эффект рисунка
    drawing = np.ones_like(img) * 255  # Белый фон
    drawing[edges > 0] = 0  # Черные линии

    return drawing


# Пробуем разные настройки для лучшего результата
drawing1 = apply_canny_drawing(gray, 30, 100, 3)  # Много деталей
drawing2 = apply_canny_drawing(gray, 50, 150, 5)  # Сбалансированный
drawing3 = apply_canny_drawing(gray, 80, 200, 7)  # Минимум деталей

# Отображаем сравнение
cv2.imshow('Original', image)
cv2.imshow('High detalization', drawing1)
cv2.imshow('Normal detalization', drawing2)
cv2.imshow('Low detalization', drawing3)

cv2.waitKey(0)
cv2.destroyAllWindows()
