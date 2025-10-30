# Install required packages (run in terminal):
# pip install mediapipe opencv-python matplotlib numpy

import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import time

# Initialize MediaPipe Hand
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

class RoboticArm:
    def __init__(self):
        # Arm segment lengths
        self.l1 = 1.0  # Base to shoulder
        self.l2 = 1.0  # Shoulder to elbow
        self.l3 = 0.8  # Elbow to wrist
        self.l4 = 0.5  # Wrist to end effector
        
        # Joint angles (in radians)
        self.theta1 = 0  # Base rotation
        self.theta2 = np.pi/4  # Shoulder
        self.theta3 = np.pi/4  # Elbow
        self.theta4 = 0  # Wrist
        self.gripper_open = 0.5  # Gripper state (0-1)
        
    def forward_kinematics(self):
        """Calculate joint positions based on angles"""
        # Base
        base = np.array([0, 0, 0])
        
        # Shoulder joint
        shoulder = np.array([
            self.l1 * np.cos(self.theta1),
            self.l1 * np.sin(self.theta1),
            0
        ])
        
        # Elbow joint
        elbow = shoulder + np.array([
            self.l2 * np.cos(self.theta1) * np.cos(self.theta2),
            self.l2 * np.sin(self.theta1) * np.cos(self.theta2),
            self.l2 * np.sin(self.theta2)
        ])
        
        # Wrist joint
        wrist = elbow + np.array([
            self.l3 * np.cos(self.theta1) * np.cos(self.theta2 + self.theta3),
            self.l3 * np.sin(self.theta1) * np.cos(self.theta2 + self.theta3),
            self.l3 * np.sin(self.theta2 + self.theta3)
        ])
        
        # End effector
        end = wrist + np.array([
            self.l4 * np.cos(self.theta1) * np.cos(self.theta2 + self.theta3 + self.theta4),
            self.l4 * np.sin(self.theta1) * np.cos(self.theta2 + self.theta3 + self.theta4),
            self.l4 * np.sin(self.theta2 + self.theta3 + self.theta4)
        ])
        
        return [base, shoulder, elbow, wrist, end]
    
    def update_from_hand(self, hand_landmarks):
        """Update arm angles based on hand position"""
        # Get key landmarks
        wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
        middle_finger_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
        index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
        
        # Map hand position to arm angles
        # Base rotation from x position
        self.theta1 = (wrist.x - 0.5) * np.pi
        
        # Shoulder angle from y position
        self.theta2 = (0.5 - wrist.y) * np.pi/2 + np.pi/6
        
        # Elbow angle from hand orientation
        dx = middle_finger_mcp.x - wrist.x
        dy = middle_finger_mcp.y - wrist.y
        self.theta3 = np.arctan2(dy, dx) * 0.5
        
        # Wrist angle from finger extension
        finger_dist = np.sqrt((index_finger_tip.x - wrist.x)**2 + 
                            (index_finger_tip.y - wrist.y)**2)
        self.theta4 = finger_dist * np.pi
        
        # Gripper control from thumb-index distance
        gripper_dist = np.sqrt((index_finger_tip.x - thumb_tip.x)**2 + 
                              (index_finger_tip.y - thumb_tip.y)**2)
        self.gripper_open = np.clip(gripper_dist * 3, 0, 1)

def create_cylinder(p1, p2, radius, num_sides=12):
    """Create a cylinder between two points"""
    # Direction vector
    v = p2 - p1
    length = np.linalg.norm(v)
    v = v / length
    
    # Find perpendicular vectors
    not_v = np.array([1, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1, 0])
    n1 = np.cross(v, not_v)
    n1 = n1 / np.linalg.norm(n1)
    n2 = np.cross(v, n1)
    
    # Create circle points
    t = np.linspace(0, 2*np.pi, num_sides)
    circle = radius * (np.outer(np.cos(t), n1) + np.outer(np.sin(t), n2))
    
    # Create cylinder vertices
    vertices_bottom = p1 + circle
    vertices_top = p2 + circle
    
    return vertices_bottom, vertices_top

def create_sphere(center, radius, num_points=10):
    """Create a sphere at given center"""
    u = np.linspace(0, 2 * np.pi, num_points)
    v = np.linspace(0, np.pi, num_points)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))
    return x, y, z

def draw_base(ax, position, radius=0.4, height=0.3):
    """Draw the base platform"""
    # Create base cylinder
    top = position + np.array([0, 0, height])
    verts_bottom, verts_top = create_cylinder(position, top, radius, 20)
    
    # Draw cylinder sides
    for i in range(len(verts_bottom)):
        next_i = (i + 1) % len(verts_bottom)
        verts = [verts_bottom[i], verts_bottom[next_i], 
                verts_top[next_i], verts_top[i]]
        poly = Poly3DCollection([verts], alpha=0.7, facecolor='darkgray', edgecolor='black')
        ax.add_collection3d(poly)
    
    # Draw top and bottom caps
    poly_bottom = Poly3DCollection([verts_bottom], alpha=0.9, facecolor='gray', edgecolor='black')
    poly_top = Poly3DCollection([verts_top], alpha=0.9, facecolor='gray', edgecolor='black')
    ax.add_collection3d(poly_bottom)
    ax.add_collection3d(poly_top)

def draw_segment(ax, p1, p2, radius=0.08, color='steelblue'):
    """Draw a cylindrical arm segment"""
    verts_bottom, verts_top = create_cylinder(p1, p2, radius)
    
    # Draw cylinder sides
    for i in range(len(verts_bottom)):
        next_i = (i + 1) % len(verts_bottom)
        verts = [verts_bottom[i], verts_bottom[next_i], 
                verts_top[next_i], verts_top[i]]
        poly = Poly3DCollection([verts], alpha=0.8, facecolor=color, edgecolor='darkblue', linewidth=0.5)
        ax.add_collection3d(poly)

def draw_joint(ax, position, radius=0.12, color='orange'):
    """Draw a spherical joint"""
    x, y, z = create_sphere(position, radius)
    ax.plot_surface(x, y, z, color=color, alpha=0.9, edgecolor='darkorange', linewidth=0.3)

def draw_gripper(ax, position, direction, gripper_open=0.5):
    """Draw a gripper end effector"""
    # Gripper parameters
    finger_length = 0.25
    finger_width = 0.04
    max_opening = 0.15
    
    # Calculate gripper orientation
    dir_norm = direction / np.linalg.norm(direction)
    
    # Find perpendicular vector for gripper opening
    not_dir = np.array([1, 0, 0]) if abs(dir_norm[0]) < 0.9 else np.array([0, 1, 0])
    perp = np.cross(dir_norm, not_dir)
    perp = perp / np.linalg.norm(perp)
    
    # Gripper fingers
    opening = gripper_open * max_opening
    
    # Left finger
    finger1_start = position + perp * opening
    finger1_end = finger1_start + dir_norm * finger_length
    verts_bottom1, verts_top1 = create_cylinder(finger1_start, finger1_end, finger_width)
    
    # Right finger
    finger2_start = position - perp * opening
    finger2_end = finger2_start + dir_norm * finger_length
    verts_bottom2, verts_top2 = create_cylinder(finger2_start, finger2_end, finger_width)
    
    # Draw both fingers
    for verts_bottom, verts_top in [(verts_bottom1, verts_top1), (verts_bottom2, verts_top2)]:
        for i in range(len(verts_bottom)):
            next_i = (i + 1) % len(verts_bottom)
            verts = [verts_bottom[i], verts_bottom[next_i], 
                    verts_top[next_i], verts_top[i]]
            poly = Poly3DCollection([verts], alpha=0.9, facecolor='red', edgecolor='darkred', linewidth=0.5)
            ax.add_collection3d(poly)
    
    # Draw gripper base
    draw_joint(ax, position, 0.08, 'darkred')

def visualize_arm(ax, arm):
    """Draw the robotic arm with 3D structure"""
    ax.clear()
    joints = arm.forward_kinematics()
    
    # Draw base platform
    draw_base(ax, joints[0])
    
    # Draw arm segments with different colors
    colors = ['steelblue', 'royalblue', 'cornflowerblue', 'lightsteelblue']
    radii = [0.1, 0.09, 0.07, 0.06]
    
    for i in range(len(joints)-1):
        draw_segment(ax, joints[i], joints[i+1], radii[i], colors[i])
    
    # Draw joints
    for i, joint in enumerate(joints[:-1]):
        if i == 0:
            draw_joint(ax, joint, 0.15, 'darkorange')
        else:
            draw_joint(ax, joint, 0.12, 'orange')
    
    # Draw gripper at end
    if len(joints) >= 2:
        gripper_dir = joints[-1] - joints[-2]
        draw_gripper(ax, joints[-1], gripper_dir, arm.gripper_open)
    
    # Set labels and limits
    ax.set_xlabel('X', fontsize=10)
    ax.set_ylabel('Y', fontsize=10)
    ax.set_zlabel('Z', fontsize=10)
    ax.set_xlim([-3, 3])
    ax.set_ylim([-3, 3])
    ax.set_zlim([0, 4])
    ax.set_title('3D Robotic Arm Manipulator', fontsize=14, fontweight='bold')
    ax.view_init(elev=20, azim=45)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f0f0f0')

def main():
    """Main function to run hand tracking and arm control"""
    print("=" * 60)
    print("Hand-Controlled 3D Robotic Arm - Visual Studio Edition")
    print("=" * 60)
    print("\nStarting webcam... Press 'q' to quit")
    print("\nControls:")
    print("  - Move hand left/right: Rotate base")
    print("  - Move hand up/down: Control shoulder/elbow")
    print("  - Pinch thumb & index finger: Close gripper")
    print("  - Spread fingers: Open gripper")
    print("=" * 60)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    arm = RoboticArm()
    
    # Create matplotlib figure with dark background
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(16, 8))
    fig.patch.set_facecolor('#2b2b2b')
    
    ax_arm = fig.add_subplot(121, projection='3d')
    ax_cam = fig.add_subplot(122)
    
    plt.ion()  # Interactive mode
    plt.show()
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Flip frame horizontally for mirror view
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = hands.process(rgb_frame)
            
            # Draw hand landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2))
                    
                    # Update robotic arm
                    arm.update_from_hand(hand_landmarks)
                    
                    # Display gripper status
                    status = "OPEN" if arm.gripper_open > 0.5 else "CLOSED"
                    cv2.putText(frame, f"Gripper: {status}", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            else:
                cv2.putText(frame, "No hand detected", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Visualize robotic arm
            visualize_arm(ax_arm, arm)
            
            # Show camera feed
            ax_cam.clear()
            ax_cam.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ax_cam.axis('off')
            ax_cam.set_title('Hand Tracking Feed', fontsize=14, fontweight='bold', color='white')
            
            plt.tight_layout()
            plt.draw()
            plt.pause(0.001)
            
            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nQuitting...")
                break
                
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        plt.close()
        print("Cleanup complete")

def process_image(image_path):
    """Process a single image"""
    print(f"Processing image: {image_path}")
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    results = hands.process(rgb_image)
    arm = RoboticArm()
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            arm.update_from_hand(hand_landmarks)
    else:
        print("No hand detected in image")
    
    # Create visualization
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(16, 8))
    
    ax_arm = fig.add_subplot(121, projection='3d')
    visualize_arm(ax_arm, arm)
    
    ax_img = fig.add_subplot(122)
    ax_img.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax_img.axis('off')
    ax_img.set_title('Detected Hand', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Run webcam mode
    main()
    
    # Or process a static image:
    # process_image('hand_image.jpg')