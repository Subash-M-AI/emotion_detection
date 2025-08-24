import cv2
from deepface import DeepFace


emotion_emojis = {
    'angry': '😠',
    'disgust': '🤢',
    'fear': '😨',
    'happy': '😄',
    'sad': '😢',
    'surprise': '😲',
    'neutral': '😐'
}


cap = cv2.VideoCapture(0)

print("Detecting emotions... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        emotion = result[0]['dominant_emotion']
        emoji = emotion_emojis.get(emotion, '')

        
        display_text = f'{emotion.capitalize()} {emoji}'
        cv2.putText(frame,
                    display_text,
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA)

    except Exception as e:
        print("Error:", e)

    
    cv2.imshow('Emotion Detection with Emoji', frame)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
