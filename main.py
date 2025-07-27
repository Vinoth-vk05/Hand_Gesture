import mediapipe as mp
import cv2 
import numpy as np
import os

#use right hand 
def landmark_list(img):
    lmlist = []
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hand.process(img_rgb)        

    if result.multi_hand_landmarks:
        myhand = result.multi_hand_landmarks[0]
        for id, lm in enumerate(myhand.landmark):
            h, w, c = img.shape
            cx, cy = int(lm.x * w), int(lm.y *h)

            lmlist.append([id, cx, cy])
    
    return lmlist

#initializing camera
cap = cv2.VideoCapture(0)

#initializing hand class
mphands = mp.solutions.hands
hand = mphands.Hands()
mpdraw = mp.solutions.drawing_utils

#loading dataset
dirlis = os.listdir(r'hand_image')
finger_num = {}

for i in range(6):
    finger_num[str(i)] = cv2.imread(f"hand_image/{dirlis[i]}")

#read Image
while True:
    success, image = cap.read()
    
    if success:
        #preprocess for drawing landmarks
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = hand.process(img_rgb)
        
        #drawing landmarks
        if result.multi_hand_landmarks:
            for lms in result.multi_hand_landmarks:
                mpdraw.draw_landmarks(image, lms, mphands.HAND_CONNECTIONS)
        
        #Finding gesture
        lmlist = landmark_list(image)
        tip_idx = [4, 8, 12, 16, 20]

        finger = [0,0,0,0,0] #thumb, fore, mid, ring, small
        if len(lmlist) != 0:
            
            if lmlist[4][1] < lmlist[4-2][1]:
                finger[0] = 1
            else:
                finger[0] = 0

            for idx,i in zip(tip_idx[1:], range(1,5)):
                if lmlist[idx][2] < lmlist[idx-2][2]:
                    finger[i] = 1
                else:
                    finger[i] = 0                

        #display
        rep = finger_num['0']

        num = str(finger.count(1))
        rep = finger_num[num]

        w, h, c = rep.shape
        image[0:w, 0:h] = rep
        cv2.imshow("Hand Gesture", image)

        #exit        
        if cv2.waitKey(33) == ord('q'):
            break
    
    else:
        print("Problem in reading video")



