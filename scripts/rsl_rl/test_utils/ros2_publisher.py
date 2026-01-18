"""ROS2 Publisher Module for Angular Response Testing.

This module provides ROS2 publishing functionality for drone angular velocity
response testing, including command rates, actual rates, errors, and other control signals.
"""

import threading
import time

# ROS2 imports
try:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from std_msgs.msg import Float64MultiArray
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    print("[WARNING] ROS2 not available. Install rclpy to enable ROS2 publishing.")


class AngularResponsePublisher(Node):
    """ROS2 node to publish angular velocity data."""
    
    def __init__(self):
        super().__init__('angular_response_publisher')
        
        # Publishers with QoS settings
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        self.cmd_pub = self.create_publisher(Float64MultiArray, '/drone/body_rate_cmd', qos_profile)
        self.actual_pub = self.create_publisher(Float64MultiArray, '/drone/body_rate_actual', qos_profile)
        self.error_pub = self.create_publisher(Float64MultiArray, '/drone/body_rate_error', qos_profile)
        
        # Action publishers: raw (from network) and clamped
        self.action_raw_pub = self.create_publisher(Float64MultiArray, '/drone/action_raw', qos_profile)
        self.action_clamped_pub = self.create_publisher(Float64MultiArray, '/drone/action_clamped', qos_profile)
        
        # Throttle publisher (scaled with min/max)
        self.throttle_pub = self.create_publisher(Float64MultiArray, '/drone/throttle', qos_profile)
        
        # Wrench and motor speed comparison publishers
        self.wrench_cmd_pub = self.create_publisher(Float64MultiArray, '/drone/wrench_cmd', qos_profile)
        self.wrench_applied_pub = self.create_publisher(Float64MultiArray, '/drone/wrench_applied', qos_profile)
        self.motor_omega_ref_pub = self.create_publisher(Float64MultiArray, '/drone/motor_omega_ref', qos_profile)
        self.motor_omega_real_pub = self.create_publisher(Float64MultiArray, '/drone/motor_omega_real', qos_profile)
        
        # Observation vector publishers (分组)
        self.obs_lin_vel_pub = self.create_publisher(Float64MultiArray, '/drone/obs/lin_vel', qos_profile)
        self.obs_projected_gravity_pub = self.create_publisher(Float64MultiArray, '/drone/obs/projected_gravity', qos_profile)
        self.obs_ang_vel_pub = self.create_publisher(Float64MultiArray, '/drone/obs/ang_vel', qos_profile)
        self.obs_current_yaw_pub = self.create_publisher(Float64MultiArray, '/drone/obs/current_yaw_direction', qos_profile)
        self.obs_target_pos_pub = self.create_publisher(Float64MultiArray, '/drone/obs/target_pos_b', qos_profile)
        self.obs_target_yaw_pub = self.create_publisher(Float64MultiArray, '/drone/obs/target_yaw_direction', qos_profile)
        self.obs_last_action_pub = self.create_publisher(Float64MultiArray, '/drone/obs/last_action', qos_profile)
        
        self.publish_count = 0
        self.get_logger().info('Angular response publisher initialized')
        self.get_logger().info(f'Publishing to topics (format: [timestamp, data...]):')
        self.get_logger().info(f'  /drone/body_rate_cmd - [time, roll_cmd, pitch_cmd, yaw_cmd]')
        self.get_logger().info(f'  /drone/body_rate_actual - [time, roll, pitch, yaw]')
        self.get_logger().info(f'  /drone/body_rate_error - [time, roll_err, pitch_err, yaw_err]')
        self.get_logger().info(f'  /drone/action_raw - [time, throttle, roll, pitch, yaw] (network output)')
        self.get_logger().info(f'  /drone/action_clamped - [time, throttle, roll, pitch, yaw] (clamped to [-1, 1])')
        self.get_logger().info(f'  /drone/throttle - [time, throttle_frac] (scaled with min/max)')
        self.get_logger().info(f'  /drone/wrench_cmd - [time, thrust, Tx, Ty, Tz] (N, N·m, before motor model)')
        self.get_logger().info(f'  /drone/wrench_applied - [time, thrust, Tx, Ty, Tz] (N, N·m, after motor model)')
        self.get_logger().info(f'  /drone/motor_omega_ref - [time, m1, m2, m3, m4] (rad/s, expected before motor model)')
        self.get_logger().info(f'  /drone/motor_omega_real - [time, m1, m2, m3, m4] (rad/s, actual after motor model)')
        self.get_logger().info(f'Observation topics:')
        self.get_logger().info(f'  /drone/obs/lin_vel - [time, vx, vy, vz] (body frame, m/s)')
        self.get_logger().info(f'  /drone/obs/projected_gravity - [time, gx, gy, gz] (body frame)')
        self.get_logger().info(f'  /drone/obs/ang_vel - [time, wx, wy, wz] (body frame, rad/s)')
        self.get_logger().info(f'  /drone/obs/current_yaw_direction - [time, cos, sin] (world frame)')
        self.get_logger().info(f'  /drone/obs/target_pos_b - [time, x, y, z] (body frame, m)')
        self.get_logger().info(f'  /drone/obs/target_yaw_direction - [time, cos, sin] (world frame)')
        self.get_logger().info(f'  /drone/obs/last_action - [time, throttle, roll, pitch, yaw]')
        self.get_logger().info(f'Note: Use data[0] as X-axis (time) in PlotJuggler for XY plots')
    
    def publish_data(self, commanded_rate, actual_rate, rate_error, action_raw, action_clamped, throttle_frac,
                     wrench_cmd, wrench_applied, motor_omega_ref, motor_omega_real, timestamp):
        """Publish angular velocity, action, and wrench data with timestamp.
        
        Args:
            commanded_rate: Commanded body rates [roll, pitch, yaw] in rad/s
            actual_rate: Actual body rates [roll, pitch, yaw] in rad/s
            rate_error: Body rate error [roll, pitch, yaw] in rad/s (current - desired)
            action_raw: Raw action from network [throttle, roll, pitch, yaw]
            action_clamped: Clamped action [throttle, roll, pitch, yaw] (after clamping to [-1, 1])
            throttle_frac: Scaled throttle fraction (0 to 1, with min/max applied)
            wrench_cmd: Commanded wrench before motor model [thrust, Tx, Ty, Tz]
            wrench_applied: Applied wrench after motor model [thrust, Tx, Ty, Tz]
            motor_omega_ref: Expected motor speeds before motor model [m1, m2, m3, m4] in rad/s
            motor_omega_real: Actual motor speeds after motor model [m1, m2, m3, m4] in rad/s
            timestamp: Current simulation time in seconds
        
        Note:
            All messages include timestamp as the first element for PlotJuggler XY plotting.
            Message format: [timestamp, data...]
        """
        
        # Commanded rate: [time, roll_cmd, pitch_cmd, yaw_cmd]
        cmd_msg = Float64MultiArray()
        cmd_msg.data = [timestamp] + commanded_rate.tolist()
        self.cmd_pub.publish(cmd_msg)
        
        # Actual rate: [time, roll_actual, pitch_actual, yaw_actual]
        actual_msg = Float64MultiArray()
        actual_msg.data = [timestamp] + actual_rate.tolist()
        self.actual_pub.publish(actual_msg)
        
        # Error from controller: [time, roll_error, pitch_error, yaw_error]
        error_msg = Float64MultiArray()
        error_msg.data = [timestamp] + rate_error.tolist()
        self.error_pub.publish(error_msg)
        
        # Raw action from network: [time, throttle, roll, pitch, yaw]
        action_raw_msg = Float64MultiArray()
        action_raw_msg.data = [timestamp] + action_raw.tolist()
        self.action_raw_pub.publish(action_raw_msg)
        
        # Clamped action: [time, throttle, roll, pitch, yaw]
        action_clamped_msg = Float64MultiArray()
        action_clamped_msg.data = [timestamp] + action_clamped.tolist()
        self.action_clamped_pub.publish(action_clamped_msg)
        
        # Throttle (scaled with min/max): [time, throttle_frac]
        throttle_msg = Float64MultiArray()
        throttle_msg.data = [timestamp, throttle_frac]
        self.throttle_pub.publish(throttle_msg)
        
        # Wrench command (before motor model): [time, thrust, Tx, Ty, Tz]
        wrench_cmd_msg = Float64MultiArray()
        wrench_cmd_msg.data = [timestamp] + wrench_cmd.tolist()
        self.wrench_cmd_pub.publish(wrench_cmd_msg)
        
        # Applied wrench (after motor model): [time, thrust, Tx, Ty, Tz]
        wrench_applied_msg = Float64MultiArray()
        wrench_applied_msg.data = [timestamp] + wrench_applied.tolist()
        self.wrench_applied_pub.publish(wrench_applied_msg)
        
        # Expected motor speeds (before motor model): [time, m1, m2, m3, m4]
        motor_omega_ref_msg = Float64MultiArray()
        motor_omega_ref_msg.data = [timestamp] + motor_omega_ref.tolist()
        self.motor_omega_ref_pub.publish(motor_omega_ref_msg)
        
        # Actual motor speeds (after motor model): [time, m1, m2, m3, m4]
        motor_omega_real_msg = Float64MultiArray()
        motor_omega_real_msg.data = [timestamp] + motor_omega_real.tolist()
        self.motor_omega_real_pub.publish(motor_omega_real_msg)
        
        self.publish_count += 1
    
    def publish_observation(self, obs_dict, timestamp):
        """Publish observation vector components.
        
        Args:
            obs_dict: Dictionary containing observation components:
                - 'lin_vel': Linear velocity in body frame [vx, vy, vz] (3D)
                - 'projected_gravity': Projected gravity in body frame [gx, gy, gz] (3D)
                - 'ang_vel': Angular velocity in body frame [wx, wy, wz] (3D)
                - 'current_yaw_direction': Current yaw as unit vector [cos, sin] (2D)
                - 'target_pos_b': Target position in body frame [x, y, z] (3D)
                - 'target_yaw_direction': Target yaw as unit vector [cos, sin] (2D)
                - 'last_action': Last action [throttle, roll, pitch, yaw] (4D)
            timestamp: Current simulation time in seconds
        """
        # Linear velocity: [time, vx, vy, vz]
        if 'lin_vel' in obs_dict:
            msg = Float64MultiArray()
            msg.data = [timestamp] + obs_dict['lin_vel'].tolist()
            self.obs_lin_vel_pub.publish(msg)
        
        # Projected gravity: [time, gx, gy, gz]
        if 'projected_gravity' in obs_dict:
            msg = Float64MultiArray()
            msg.data = [timestamp] + obs_dict['projected_gravity'].tolist()
            self.obs_projected_gravity_pub.publish(msg)
        
        # Angular velocity: [time, wx, wy, wz]
        if 'ang_vel' in obs_dict:
            msg = Float64MultiArray()
            msg.data = [timestamp] + obs_dict['ang_vel'].tolist()
            self.obs_ang_vel_pub.publish(msg)
        
        # Current yaw direction: [time, cos, sin]
        if 'current_yaw_direction' in obs_dict:
            msg = Float64MultiArray()
            msg.data = [timestamp] + obs_dict['current_yaw_direction'].tolist()
            self.obs_current_yaw_pub.publish(msg)
        
        # Target position (body frame): [time, x, y, z]
        if 'target_pos_b' in obs_dict:
            msg = Float64MultiArray()
            msg.data = [timestamp] + obs_dict['target_pos_b'].tolist()
            self.obs_target_pos_pub.publish(msg)
        
        # Target yaw direction: [time, cos, sin]
        if 'target_yaw_direction' in obs_dict:
            msg = Float64MultiArray()
            msg.data = [timestamp] + obs_dict['target_yaw_direction'].tolist()
            self.obs_target_yaw_pub.publish(msg)
        
        # Last action: [time, throttle, roll, pitch, yaw]
        if 'last_action' in obs_dict:
            msg = Float64MultiArray()
            msg.data = [timestamp] + obs_dict['last_action'].tolist()
            self.obs_last_action_pub.publish(msg)


class ROS2Manager:
    """Manager class for ROS2 node lifecycle and threading."""
    
    def __init__(self):
        """Initialize ROS2 manager."""
        self.available = ROS2_AVAILABLE
        self.node = None
        self.executor = None
        self.thread = None
        self.initialized = False
        
    def initialize(self):
        """Initialize ROS2 node and start background thread.
        
        Returns:
            bool: True if initialization successful, False otherwise
        """
        if not self.available:
            print("[INFO] ROS2 not available, skipping initialization")
            return False
            
        try:
            # Check ROS_DOMAIN_ID
            import os
            domain_id = os.environ.get('ROS_DOMAIN_ID', 'not set')
            print(f"[INFO] ROS_DOMAIN_ID: {domain_id}")
            
            # Initialize rclpy
            rclpy.init()
            
            # Create node
            self.node = AngularResponsePublisher()
            
            # Create executor and spin in a separate thread
            self.executor = MultiThreadedExecutor()
            self.executor.add_node(self.node)
            
            # Start spinning in background thread
            self.thread = threading.Thread(target=self.executor.spin, daemon=True)
            self.thread.start()
            
            print("[INFO] ROS2 node initialized and spinning in background thread")
            print("[INFO] Waiting 2 seconds for ROS2 to stabilize...")
            time.sleep(2)
            
            print("\n" + "="*80)
            print("  ROS2 Topics Information")
            print("="*80)
            print("[INFO] You can check topics with: ros2 topic list")
            print("[INFO] Monitor data with: ros2 topic echo /drone/body_rate_cmd")
            print("\n[INFO] For PlotJuggler XY plots:")
            print("  1. Subscribe to topics in PlotJuggler")
            print("  2. Use 'data[0]' (timestamp) as X-axis")
            print("  3. Use 'data[1]', 'data[2]', 'data[3]' as Y-axis for roll/pitch/yaw")
            print("  Example: X=/drone/body_rate_cmd/data[0], Y=/drone/body_rate_cmd/data[1] (roll)")
            print("  Note: /drone/action_clamped contains clamped actions ([-1, 1] range)")
            print("="*80 + "\n")
            
            self.initialized = True
            return True
            
        except Exception as e:
            print(f"[WARNING] Failed to initialize ROS2: {e}")
            import traceback
            traceback.print_exc()
            self.initialized = False
            return False
    
    def publish(self, commanded_rate, actual_rate, rate_error, action_raw, action_clamped, throttle_frac,
                wrench_cmd, wrench_applied, motor_omega_ref, motor_omega_real, timestamp):
        """Publish data to ROS2 topics.
        
        Args:
            commanded_rate: Commanded body rates [roll, pitch, yaw] in rad/s
            actual_rate: Actual body rates [roll, pitch, yaw] in rad/s
            rate_error: Body rate error [roll, pitch, yaw] in rad/s
            action_raw: Raw action from network [throttle, roll, pitch, yaw]
            action_clamped: Clamped action [throttle, roll, pitch, yaw]
            throttle_frac: Scaled throttle fraction (0 to 1)
            wrench_cmd: Commanded wrench before motor model [thrust, Tx, Ty, Tz]
            wrench_applied: Applied wrench after motor model [thrust, Tx, Ty, Tz]
            motor_omega_ref: Expected motor speeds before motor model [m1, m2, m3, m4] in rad/s
            motor_omega_real: Actual motor speeds after motor model [m1, m2, m3, m4] in rad/s
            timestamp: Current simulation time in seconds
        """
        if self.initialized and self.node is not None:
            try:
                self.node.publish_data(
                    commanded_rate, actual_rate, rate_error, 
                    action_raw, action_clamped, throttle_frac,
                    wrench_cmd, wrench_applied, motor_omega_ref, motor_omega_real, timestamp
                )
            except Exception as e:
                print(f"[WARNING] ROS2 publish error: {e}")
    
    def publish_observation(self, obs_dict, timestamp):
        """Publish observation vector components to ROS2 topics.
        
        Args:
            obs_dict: Dictionary containing observation components
            timestamp: Current simulation time in seconds
        """
        if self.initialized and self.node is not None:
            try:
                self.node.publish_observation(obs_dict, timestamp)
            except Exception as e:
                print(f"[WARNING] ROS2 observation publish error: {e}")
    
    def shutdown(self):
        """Shutdown ROS2 node and cleanup."""
        if self.initialized:
            try:
                print("\n[INFO] Shutting down ROS2...")
                
                if self.executor is not None:
                    self.executor.shutdown()
                
                if self.node is not None:
                    self.node.destroy_node()
                
                rclpy.shutdown()
                
                if self.thread is not None and self.thread.is_alive():
                    self.thread.join(timeout=2.0)
                
                print("[INFO] ROS2 shutdown complete")
            except Exception as e:
                print(f"[WARNING] Error during ROS2 shutdown: {e}")
    
    def __enter__(self):
        """Context manager entry."""
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.shutdown()
        return False
