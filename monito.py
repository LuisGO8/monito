import cv2
import mediapipe as mp

#https://mediapipe.readthedocs.io/en/latest/solutions/hands.html

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1);

img_monito = cv2.imread("monito.jpeg");
img_monito = cv2.resize(img_monito, (200, 200));

camara = cv2.VideoCapture(0)

while camara.isOpened():
    ret, imagen = camara.read();
    if not ret:
        break

    rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB);
    results = hands.process(rgb);

    if(results.multi_hand_landmarks):
        hand_landmarks = results.multi_hand_landmarks[0];
        lm = hand_landmarks.landmark;

        mp_drawing.draw_landmarks(imagen, hand_landmarks, mp_hands.HAND_CONNECTIONS);

        indiceArriba = lm[8].y < lm[6].y;
        dedosAbajo = lm[12].y > lm[10].y and lm[16].y > lm[14].y and lm[20].y > lm[18].y;

        if(indiceArriba and dedosAbajo):
            imagen[10:210, 10:210] = img_monito;
            
    cv2.imshow('Monito', imagen);
    if(cv2.waitKey(1) & 0xFF == 27): 
        break

camara.release();
cv2.destroyAllWindows();