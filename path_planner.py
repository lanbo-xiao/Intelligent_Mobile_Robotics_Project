"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""
            
import heapq
import numpy as np
import math

class A_star_planner:
    def __init__(self, env, resolution=0.5):
        self.env = env
        self.resolution = resolution

        # assume 26-connected grid neighbors
        self.motions = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    self.motions.append((dx, dy, dz))

    def heuristic(self, node, goal):
        return abs(node[0] - goal[0]) + abs(node[1] - goal[1]) + abs(node[2] - goal[2])

    def get_neighbors(self, node):
        """
        Generate valid neighbors for a given node.
        """
        neighbors = []
        x, y, z = node
        
        for dx, dy, dz in self.motions:
            
            # neighbor node
            nx = x + dx * self.resolution
            ny = y + dy * self.resolution
            nz = z + dz * self.resolution
            
            neighbor = (nx, ny, nz)
            if not self.env.is_outside(neighbor) and not self.env.is_collide(neighbor):
                neighbors.append(neighbor)

        return neighbors

    def get_distance(self, node1, node2):
        return math.sqrt((node1[0]-node2[0])**2 + (node1[1]-node2[1])**2 + (node1[2]-node2[2])**2)

    def plan(self, start, goal):
       
        start_node = start
        goal_node = goal
       
        # priority queue: (score, node)
        open_list = []
        heapq.heappush(open_list, (0 + self.heuristic(start_node, goal_node), start_node))
        
        came_from = {}
        
        # dictionary to track cost so far for each node
        cost_so_far = {}
        cost_so_far[start_node] = 0
        
        path_found = False

        while open_list:
            _, current = heapq.heappop(open_list)
            
            dist_to_goal = self.get_distance(current, goal_node)
            if dist_to_goal <= self.resolution:
                came_from[goal_node] = current
                path_found = True
                break
            
            for next_node in self.get_neighbors(current):
                new_cost = cost_so_far[current] + self.get_distance(current, next_node)
                
                # core code for A* search
                if next_node not in cost_so_far or new_cost < cost_so_far[next_node]:
                    cost_so_far[next_node] = new_cost
                    priority = new_cost + self.heuristic(next_node, goal_node)
                    heapq.heappush(open_list, (priority, next_node))
                    came_from[next_node] = current

        if not path_found:
            print("No path found!")
            return []

        # reconstruct path according to came_from
        path = []
        curr = goal_node
        while curr != start_node:
            path.append(curr)
            curr = came_from[curr]
        path.reverse()
        path.append(start_node)

        return path










