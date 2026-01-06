"""Data logger for angular response testing."""

import numpy as np


class DataLogger:
    """Logger for angular velocity data."""
    
    def __init__(self):
        """Initialize data storage arrays."""
        self.time = []
        self.commanded_rate = []
        self.actual_rate = []
        self.actions = []
        self.positions = []
        
    def log(self, t, cmd_rate, actual_rate, action, position):
        """Log a data point.
        
        Args:
            t: Timestamp in seconds
            cmd_rate: Commanded angular rates [roll, pitch, yaw] in rad/s
            actual_rate: Actual angular rates [roll, pitch, yaw] in rad/s
            action: Control action [throttle, roll, pitch, yaw]
            position: Position [x, y, z] in meters
        """
        self.time.append(t)
        self.commanded_rate.append(cmd_rate.copy())
        self.actual_rate.append(actual_rate.copy())
        self.actions.append(action.copy())
        self.positions.append(position.copy())
    
    def save(self, filepath):
        """Save logged data to file.
        
        Args:
            filepath: Path to save the data (will add .npz extension if not present)
        """
        data = {
            'time': np.array(self.time),
            'commanded_rate': np.array(self.commanded_rate),
            'actual_rate': np.array(self.actual_rate),
            'actions': np.array(self.actions),
            'positions': np.array(self.positions),
        }
        np.savez(filepath, **data)
    
    def get_stats(self):
        """Get statistics about logged data.
        
        Returns:
            dict: Statistics including duration, data points, and rates
        """
        if not self.time:
            return {
                'duration': 0.0,
                'data_points': 0,
                'sample_rate': 0.0
            }
        
        return {
            'duration': self.time[-1] - self.time[0],
            'data_points': len(self.time),
            'sample_rate': len(self.time) / (self.time[-1] - self.time[0]) if len(self.time) > 1 else 0.0
        }
    
    def clear(self):
        """Clear all logged data."""
        self.time.clear()
        self.commanded_rate.clear()
        self.actual_rate.clear()
        self.actions.clear()
        self.positions.clear()
