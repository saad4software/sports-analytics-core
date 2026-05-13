import cv2
import numpy as np

def identify_team(player_crop):
    # Convert to HSV for better color segmentation
    hsv = cv2.cvtColor(player_crop, cv2.COLOR_BGR2HSV)
    
    # Define color ranges (Simplified)
    # Note: These may need tuning based on your specific video lighting
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    
    # Yellow (Usually 20-30, narrow it to avoid light reds/orange)
    lower_yellow = np.array([22, 150, 150]) 
    upper_yellow = np.array([32, 255, 255])
    
    # White (Low saturation, high value)
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 40, 255])

    # Black
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 60])

    # Calculate masks
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    mask_black = cv2.inRange(hsv, lower_black, upper_black)

    counts = {
        "red": np.sum(mask_red > 0),
        "yellow": np.sum(mask_yellow > 0),
        "white": np.sum(mask_white > 0),
        "background": np.sum(mask_black > 0)
    }
    
    # Determine the winner by highest pixel count
    best_match = max(counts, key=counts.get)
    
    # Threshold check: if color density is too low, it's likely "background/black"
    if counts[best_match] < 100: 
        return "background"
        
    return best_match