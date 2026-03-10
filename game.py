import cv2
import mediapipe as mp
import numpy as np
import random
import cvzone 

food_images = [
    cv2.imread("apple.png", cv2.IMREAD_UNCHANGED),
    cv2.imread("burger.png", cv2.IMREAD_UNCHANGED),
    cv2.imread("coffee.png", cv2.IMREAD_UNCHANGED),
    cv2.imread("donut.png", cv2.IMREAD_UNCHANGED)
]
bomb_image = cv2.imread("bomb.png", cv2.IMREAD_UNCHANGED)

# mediapipe mesh setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,        
    refine_landmarks=True,      
    static_image_mode=False,    
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Upper and lower lip landmarks
UPPER_LIP_IDX = 13
LOWER_LIP_IDX = 14

# widnow/frame setup
WIDTH = 1280
HEIGHT = 720
FONT = cv2.FONT_HERSHEY_SIMPLEX

score = 0
food_y = 0      #position of the falling item
food_speed = 8
game_over = False

def random_item():                  # randomly choose between food or bomb
    if random.random() < 0.3:
        return bomb_image, True     # if a bomb is chosen
    return random.choice(food_images), False    #70% chance of food

food_type, is_bomb = random_item()      # first call 
item_h, item_w = food_type.shape[:2]    # extract h and w of items
food_x = random.randint(100, WIDTH - 100 - item_w)  # random start position

# setup webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

while cap.isOpened():
    ret, frame = cap.read()     # read frame
    if not ret:
        print("Failed to read frame.")
        break

    frame = cv2.flip(frame, 1)              # horizontal flip
    h, w, _ = frame.shape

    # Process face mesh
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)    # default BGR to RGB 
    results = face_mesh.process(rgb)        # call the mediapip facemesh

    mouth_center = None

    if results.multi_face_landmarks:        # if face is detected
        lm = results.multi_face_landmarks[0].landmark       # landmark list of the first detected face
        upper = lm[UPPER_LIP_IDX]   # coordinate data 
        lower = lm[LOWER_LIP_IDX]

        # compute pixel positions
        upper_x, upper_y = int(upper.x * w), int(upper.y * h)
        lower_x, lower_y = int(lower.x * w), int(lower.y * h)

        # Midpoint between upper and lower lip
        mouth_center = (
            int((upper_x + lower_x) / 2),
            int((upper_y + lower_y) / 2)
        )

        # Draw circle at mouth center (green)
        cv2.circle(frame, mouth_center, 6, (0, 255, 0), -1)

    # Falling item
    food_y += food_speed

    # cvzone overlay at current position
    frame = cvzone.overlayPNG(frame, food_type, [food_x, food_y])

    # Respawn when item reaches bottom
    if food_y > HEIGHT:
        food_type, is_bomb = random_item()
        item_h, item_w = food_type.shape[:2]
        food_x = random.randint(100, WIDTH - 100 - item_w)
        food_y = -item_h

    # collision detection (mouth catches the item)
    if mouth_center is not None:    # if face/mouth detected
        mx, my = mouth_center       # mouth coordinates
        item_cx = food_x + item_w // 2  # item center coordinates 
        item_cy = food_y + item_h // 2
        dist = np.sqrt((mx - item_cx) ** 2 + (my - item_cy) ** 2)  # distance formula 

        # If distance small enough (collision threshold)
        if dist < max(item_w, item_h) // 2: # if less than half, catch
            if is_bomb:
                game_over = True
            else:
                score += 1

            # Respawn new item
            food_type, is_bomb = random_item()
            item_h, item_w = food_type.shape[:2]
            food_x = random.randint(100, WIDTH - 100 - item_w)
            food_y = -item_h

    cv2.putText(frame, f"Score: {score}", (50, 100), FONT, 2, (0, 255, 255), 4)

    if game_over:
        cv2.putText(frame, "GAME OVER!", (WIDTH // 3, HEIGHT // 2), FONT, 3, (0, 0, 255), 6)
        cv2.imshow("Catch It with Your Mouth!", frame)
        cv2.waitKey(1000)
        break

    cv2.imshow("Catch It with Your Mouth!", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Final Score: {score}")
