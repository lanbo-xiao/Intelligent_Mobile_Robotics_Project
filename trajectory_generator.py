"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that 
passes through all the previously computed path points. A positional deviation 
up to 0.1 m from each path point is allowed.

You should output the generated trajectory and visualize it. The figure must
contain three subplots showing x, y, and z, respectively, with time t (in seconds)
as the horizontal axis. Additionally, you must plot the original discrete path 
points on the same figure for comparison.

You are expected to write the implementation yourself. Do NOT copy or reuse any 
existing trajectory generation code from others. Avoid using external packages 
beyond general scientific libraries such as numpy, math, or scipy. If you decide 
to use additional packages, you must clearly explain the reason in your report.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

class TrajectoryGenerator:
    def __init__(self):
        self.trajectory_func = None
        self.time_points = None
        self.total_time = 0
        self.cs = None

    def generate_trajectory(self, path, avg_speed=5.0):
        """
        Generate a smooth trajectory from discrete path points using Cubic Spline.
        
        :param path: List of tuples/lists [(x,y,z), ...]
        :param avg_speed: Average speed to calculate time steps (m/s)
        :return: A tuple of arrays (time_array, x_array, y_array, z_array)
        """
        points = np.asarray(path, dtype=float)

        tol = 1e-6
        if len(points) > 1:
            deltas = np.linalg.norm(np.diff(points, axis=0), axis=1)
            valid_mask = np.ones(len(points), dtype=bool)
            valid_mask[1:] = deltas > tol
            points = points[valid_mask]

        diffs = np.diff(points, axis=0)
        dists = np.sqrt((diffs ** 2).sum(axis=1))
        
        time_segments = dists / avg_speed
        self.time_points = np.hstack(([0], np.cumsum(time_segments)))
        self.total_time = self.time_points[-1]
        
        self.cs = CubicSpline(self.time_points, points, axis=0, bc_type='clamped')
        
        return self.get_trajectory_points()

    def get_trajectory_points(self, num_samples=None):
        """
        Sample the generated spline at high resolution.
        """
        if self.time_points is None:
            return None
            
        if num_samples is None:
            num_samples = int(self.total_time * 10) + 10 
            
        t_eval = np.linspace(0, self.total_time, num_samples)
        trajectory = self.cs(t_eval)
        
        return t_eval, trajectory[:, 0], trajectory[:, 1], trajectory[:, 2]

    def visualize(self, path, t, x, y, z):
        """
        Visualize the trajectory components (x, y, z) vs time.
        Also compares against the original waypoints.
        """
        path_arr = np.array(path)
        
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        
        ax1.plot(t, x, label='Trajectory X', color='blue', linewidth=2)
        ax1.plot(self.time_points, path_arr[:, 0], 'ro', label='Waypoints X')
        ax1.set_ylabel('X Position (m)')
        ax1.set_title('Trajectory Generation (X, Y, Z vs Time)')
        ax1.grid(True)
        ax1.legend()

        ax2.plot(t, y, label='Trajectory Y', color='green', linewidth=2)
        ax2.plot(self.time_points, path_arr[:, 1], 'ro', label='Waypoints Y')
        ax2.set_ylabel('Y Position (m)')
        ax2.grid(True)
        ax2.legend()

        ax3.plot(t, z, label='Trajectory Z', color='orange', linewidth=2)
        ax3.plot(self.time_points, path_arr[:, 2], 'ro', label='Waypoints Z')
        ax3.set_ylabel('Z Position (m)')
        ax3.set_xlabel('Time (s)')
        ax3.grid(True)
        ax3.legend()

        plt.tight_layout()
        plt.savefig('xyz_plot.png')
        plt.show()