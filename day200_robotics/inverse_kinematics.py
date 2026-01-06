import numpy as np
import math

def inverse_kinematics_2d(target_x, target_y, L1, L2):
    """
    Calculate angles (theta1, theta2) for a 2-link robotic arm
    to reach (target_x, target_y).
    L1: Length of first arm segment
    L2: Length of second arm segment
    """
    
    # Distance to target
    D = math.sqrt(target_x**2 + target_y**2)
    
    if D > L1 + L2:
        return "Target out of reach!"
    
    # Using Law of Cosines to find angle of second joint (elbow)
    # c2 is cosine of theta2
    c2 = (target_x**2 + target_y**2 - L1**2 - L2**2) / (2 * L1 * L2)
    theta2 = math.acos(c2)
    
    # Find angle of first joint (shoulder)
    # Formulas derived from geometry
    theta1 = math.atan2(target_y, target_x) - math.atan2(L2 * math.sin(theta2), L1 + L2 * math.cos(theta2))
    
    # Convert to degrees for readability
    t1_deg = math.degrees(theta1)
    t2_deg = math.degrees(theta2)
    
    return t1_deg, t2_deg

# Test
# Move arm to x=2, y=2 with arm lengths 1.5 and 1.5
result = inverse_kinematics_2d(target_x=2, target_y=2, L1=1.5, L2=1.5)
print(f"To reach (2,2), set joints to:")
print(f"Shoulder: {result[0]:.2f}°")
print(f"Elbow: {result[1]:.2f}°")