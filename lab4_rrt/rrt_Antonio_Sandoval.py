import numpy as np
import math
from matplotlib import pyplot as plt
from PIL import Image
import sys


class Point:
    """Minimal 2D point (x, y) with the operations needed by RRT."""

    def __init__(self, x=0, y=0):
        self.x = x
        self.y = y

    def dist(self, p):
        return math.sqrt((self.x - p.x) ** 2 + (self.y - p.y) ** 2)

    def __str__(self):
        return "({}, {})".format(np.round(self.x, 2), np.round(self.y, 2))

    def __add__(self, p):
        return Point(self.x + p.x, self.y + p.y)

    def __sub__(self, p):
        return Point(self.x - p.x, self.y - p.y)

    def __truediv__(self, s):
        return Point(self.x / s, self.y / s)

    def __mul__(self, s):
        return Point(self.x * s, self.y * s)

    def __rmul__(self, s):
        return self.__mul__(s)


class RRT:
    """
        Class for the RRT algorithm
    """

    def __init__(self, grid_map: np.ndarray, q_start: Point, q_goal: Point, K: int, delta_q: float, p: float):
        self.grid_map = grid_map
        self.q_start = q_start
        self.q_goal = q_goal
        self.K = K
        self.delta_q = delta_q
        self.p = p

        self.states = [q_start]
        self.edges = []

        self.goal_reached = False
        self.path = []
        self.smooth_path = []


    def plot(self, path):
        """
            Method to plot a given map
        """

        plt.figure(figsize=(10, 10))
        plt.matshow(self.grid_map, fignum=0)
        for i,v in enumerate(self.states):
            plt.plot(v.y, v.x, "+w")
            plt.text(v.y, v.x, i, fontsize=14, color="w")

        for e in self.edges:
            plt.plot(
                [self.states[e[0]].y, self.states[e[1]].y],
                [self.states[e[0]].x, self.states[e[1]].x],
                "--g",
            )

        for i in range(1, len(path)):
            plt.plot(
                [self.states[path[i - 1]].y, self.states[path[i]].y],
                [self.states[path[i - 1]].x, self.states[path[i]].x],
                "r",
            )
        # Start
        plt.plot(self.states[0].y, self.states[0].x, "r*")
        # Goal
        plt.plot(self.states[-1].y, self.states[-1].x, "g*")   


    def fill_path(self):

        self.edges.reverse()
        path = [self.edges[0][1]]
        next_v = self.edges[0][0]
        i = 1

        while next_v != 0:
            while self.edges[i][1] != next_v:
                i += 1
            path.append(self.edges[i][1])
            next_v = self.edges[i][0]

        path.append(0)
        self.edges.reverse()
        path.reverse()

        return path


    def RAND_CONF(self):
        """
            Method to generate a random configuration q_rand with prob (1 - p) or with prob p generate q_rand = qgoal
        """
        rows, columns = self.grid_map.shape
    
        # Create a random number between 0-1 to estimate the probability https://numpy.org/doc/2.1/reference/random/generated/numpy.random.rand.html
        random_number = np.random.rand()
    
        # Prob p
        if random_number < self.p:
            q_rand = self.q_goal
        # Prob 1 - p
        else:
            # https://stackoverflow.com/questions/22071987/generate-random-array-of-floats-between-a-range
            q_rand = Point(np.random.uniform(0, rows), np.random.uniform(0, columns))
    
        return q_rand
    

    def NEAREST_VERTEX(self, q_rand):
        """
            Method to calculate distance between q_rand and the list of vertices (states). Returns the index of the nearest vertex
        """
        d_min = float('inf')
        i_min = 0
    
        # Calculate the vertix with the lowest distance (nearest)
        for i, v in enumerate(self.states):
            d = v.dist(q_rand)
    
            if d < d_min:
                d_min = d
                i_min = i
    
        return i_min
    

    def NEW_CONF(self, q_near, q_rand):
        """
            Method to select a new config by moving delta_q from q_near in the direction of q_rand without overshooting q_rand. It outputs q_new
        """

        # Vector from q_near to q_rand
        vector = q_rand - q_near

        # Length of the vector
        vector_length = q_near.dist(q_rand)

        # Preventing overshooting
        if vector_length < self.delta_q:
            return q_rand

        # Direction of the vector (normalizing)
        vector_direction = vector / vector_length

        # Step of the movement
        movement_step = vector_direction * self.delta_q

        q_new = q_near + movement_step

        return q_new
    

    def IS_SEGMENT_FREE(self, q_near, q_new):
        """
            Method to check if the segment defined by the vertices q_near and q_new crosses in c_free
        """

        # https://www.geeksforgeeks.org/python/how-to-convert-float-to-int-in-python/
        # To use ceil we need a number, not to Points
        rounded_distance = math.ceil(q_near.dist(q_new))

        for i in range(rounded_distance + 1):
            # Calculate the segments
            incremental_space = i / rounded_distance
            # Calculate the points with the segment
            incremental_config = q_near + incremental_space * (q_new - q_near)

            # The points as integrers are needed since they need to be looked up in the map
            x = int(incremental_config.x)
            y = int(incremental_config.y)

            # Checking borders and if the config hits an obstacle
            if not (0 <= x < self.grid_map.shape[0] and 0 <= y < self.grid_map.shape[1]) or self.grid_map[x, y] == 1:
                return False

        return True
    

    def ADD_VERTEX_EDGE(self, q_new, i_near):
        """
            Method to add a vertex and an edge         
        """

        self.states.append(q_new)
                    
        # Retrieveing q_new index to append it in edges
        q_new_index = len(self.states) - 1
        self.edges.append((i_near, q_new_index))

        return q_new_index

    def SMOOTH_PATH(self, path):
        """
            Method to calculate the smooth path out of a path using a greedy approach
        """
        # Read path
        self.smooth_path = [path[0]]

        # First current will be the initial position
        current = 0

        # We keep iterating until we reach the end of the path
        while current < len(path) - 1:

            # https://stackoverflow.com/questions/3476732/how-to-loop-backwards-in-python
            # We need to iterate backwards
            for j in range(len(path) - 1, current, -1):
                # Find if there is a segment free between current and j
                if self.IS_SEGMENT_FREE(self.states[path[current]], self.states[path[j]]):
                    self.smooth_path.append(path[j])
                    # The new current is j, it would be the longest jump
                    current = j

                    break

        return self.smooth_path


    def length_path(self, path):
        """
            Method to compute the distance length of any given path
        """

        distance = 0

        # We use this iteration over the position since we need two consecutives vertices. It makes computation easier
        for i in range(1, len(path)):
            distance += self.states[path[i - 1]].dist(self.states[path[i]])

        return distance


    def run(self):
        """
            Method to run the RRT algorithnm
        """

        for _ in range(self.K):
            q_rand = self.RAND_CONF()

            # NEAREST_VERTEX returns the index, we need the point out of this index
            i_near = self.NEAREST_VERTEX(q_rand)
            q_near = self.states[i_near]

            q_new = self.NEW_CONF(q_near, q_rand)

            if self.IS_SEGMENT_FREE(q_near, q_new):
                q_new_index = self.ADD_VERTEX_EDGE(q_new, i_near)

                # We need to also check if segment from q_new to q_goal is free
                if q_new.dist(self.q_goal) <= self.delta_q and self.IS_SEGMENT_FREE(q_new, self.q_goal):
                    # Appending goal to states
                    self.states.append(self.q_goal)
                    i_goal = len(self.states) - 1

                    # Appending the last edge
                    self.edges.append((q_new_index, i_goal))

                    self.goal_reached = True

                    break

        if self.goal_reached:
            self.path = self.fill_path()



if __name__ == "__main__":

    # Readings of the inline commands
    map_path = sys.argv[1]
    K = int(sys.argv[2])
    delta_q = float(sys.argv[3])
    p = float(sys.argv[4])
    q_start = Point(int(sys.argv[5]), int(sys.argv[6]))
    q_goal = Point(int(sys.argv[7]), int(sys.argv[8]))
    
    
    # Initial values for the object

    # Load grid map
    image = Image.open(map_path).convert("L")
    grid_map = np.array(image.getdata()).reshape(image.size[1], image.size[0]) / 255
    # binarize the image
    grid_map[grid_map > 0.5] = 1
    grid_map[grid_map <= 0.5] = 0
    # Invert colors to make 0 -> free and 1 -> occupied
    grid_map = (grid_map * -1) + 1
    

    rrt_algo = RRT(grid_map, q_start, q_goal, K, delta_q, p)
    rrt_algo.run()

    if rrt_algo.goal_reached:
        rrt_algo.SMOOTH_PATH(rrt_algo.path)

        distance_path = rrt_algo.length_path(rrt_algo.path)
        distance_smooth_path = rrt_algo.length_path(rrt_algo.smooth_path)

        print(f"Original path distance: {distance_path}\nSmoothing path distance: {distance_smooth_path}")

        rrt_algo.plot(rrt_algo.path)
        rrt_algo.plot(rrt_algo.smooth_path)
        plt.show()
    
    else:
        print("----GOAL WAS NOT REACHED----")


