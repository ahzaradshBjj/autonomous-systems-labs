import sys
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

from rrt_Antonio_Sandoval import RRT, Point


class RRT_star(RRT):
    """
        Class for the RRT* algorithm, inherits from RRT
    """

    def __init__(self, grid_map: np.ndarray, q_start: Point, q_goal: Point, K: int, delta_q: float, p: float, max_distance: float):

        super().__init__(grid_map, q_start, q_goal, K, delta_q, p)
        self.max_distance = max_distance
        # Cost from the start of each vertex, in the same order as self.states
        self.costs = [0]

        # Information about the first solution found
        self.goal_index = None
        self.first_iteration = None
        self.first_path = []
        self.first_states = []
        self.first_edges = []
        

    def NEAR_VERTICES(self, q_new):
        """
            Method to get the indexes of the vertices within max_distance of q_new
        """

        near_indexes = []

        for i, v in enumerate(self.states):
            if v.dist(q_new) <= self.max_distance:
                near_indexes.append(i)

        return near_indexes
    

    def BEST_PARENT(self, q_new, i_near, near_indexes):
        """
            Method to choose the near vertex that gives q_new the lowest cost from the start
        """

        # We start with q_near, which we already know has a free segment to q_new
        best_parent = i_near
        best_cost = self.costs[i_near] + self.states[i_near].dist(q_new)

        for i in near_indexes:
            cost = self.costs[i] + self.states[i].dist(q_new)

            # We check the cheap condition first, the segment check only if it can improve
            if cost < best_cost and self.IS_SEGMENT_FREE(self.states[i], q_new):
                best_parent = i
                best_cost = cost

        return best_parent, best_cost
    

    def UPDATE_COSTS(self, i, delta):
        """
            Method to lower by delta the cost of every descendant of vertex i
        """

        # Look for the edges that leave from vertex i, their children are its descendants
        for parent, child in self.edges:
            if parent == i:
                # The child is reached through i, so it becomes cheaper by the same amount
                self.costs[child] -= delta
                # And so do the descendants of the child
                self.UPDATE_COSTS(child, delta)


    def ADD_VERTEX_EDGE(self, q_new, i_near):
        """
            Method to add q_new with its best parent (cost) and then rewire the near vertices through it
        """

        # Vertices within max_distance of q_new (candidates to be parent and to be rewired)
        near_indexes = self.NEAR_VERTICES(q_new)

        # COST: connect q_new with the near vertex that gives the lowest cost from the start
        best_parent, best_cost = self.BEST_PARENT(q_new, i_near, near_indexes)

        # Add q_new to the tree, with its cost and the edge from its best parent
        self.states.append(q_new)
        self.costs.append(best_cost)
        q_new_index = len(self.states) - 1
        self.edges.append((best_parent, q_new_index))

        # REWIRE: check if any near vertex is cheaper to reach through q_new
        for i in near_indexes:
            # The parent we just chose is already connected to q_new
            if i == best_parent:
                continue

            # Cost of reaching vertex i if its parent becomes q_new
            new_cost = best_cost + q_new.dist(self.states[i])

            # Rewire only if it is cheaper and the segment q_new -> i does not hit an obstacle
            if new_cost < self.costs[i] and self.IS_SEGMENT_FREE(q_new, self.states[i]):
                # Replace the edge that arrived at i, now it arrives from q_new
                for k, edge in enumerate(self.edges):
                    if edge[1] == i:
                        self.edges[k] = (q_new_index, i)
                        break

                # i (and everything below it in the tree) become cheaper by the same amount
                delta = self.costs[i] - new_cost
                self.costs[i] = new_cost
                self.UPDATE_COSTS(i, delta)

        # run needs the index of q_new, same as in RRT
        return q_new_index
    

    def fill_path(self):
        """
            Method to get the path (list of indexes) from the start to the goal following the parents
        """

        # We walk backwards from the goal, we cannot assume it is the last vertex anymore
        path = [self.goal_index]
        current = self.goal_index

        while current != 0:
            # Find the edge that arrives at the current vertex, its parent is the previous vertex
            for parent, child in self.edges:
                if child == current:
                    current = parent
                    break
            path.append(current)

        path.reverse()

        return path
    

    def run(self):
        """
            Method to run RRT*. It keeps iterating after the first solution to improve the path
        """

        for k in range(self.K):
            q_rand = self.RAND_CONF()

            i_near = self.NEAREST_VERTEX(q_rand)
            q_near = self.states[i_near]

            q_new = self.NEW_CONF(q_near, q_rand)

            # If q_rand is the goal and the goal is already in the tree, q_new is q_near: nothing to add
            if q_near.dist(q_new) == 0:
                continue

            if self.IS_SEGMENT_FREE(q_near, q_new):
                q_new_index = self.ADD_VERTEX_EDGE(q_new, i_near)

                # The goal is connected only the first time, later it can improve through rewiring
                if not self.goal_reached and q_new.dist(self.q_goal) <= self.delta_q and self.IS_SEGMENT_FREE(q_new, self.q_goal):
                    # The goal is a vertex like any other, so it also needs its cost
                    self.states.append(self.q_goal)
                    self.costs.append(self.costs[q_new_index] + q_new.dist(self.q_goal))
                    self.goal_index = len(self.states) - 1
                    self.edges.append((q_new_index, self.goal_index))

                    self.goal_reached = True

                    # Save the first solution to compare it with the final one
                    self.first_iteration = k + 1
                    self.first_path = self.fill_path()
                    self.first_states = list(self.states)
                    self.first_edges = list(self.edges)

        # The final path, after K iterations
        if self.goal_reached:
            self.path = self.fill_path()


    def plot_graph(self, states, edges, path, title=""):
        """
            Method to plot a graph (vertices and edges) with a path over the grid map
        """

        plt.figure(figsize=(10, 10))
        plt.matshow(self.grid_map, fignum=0)
        for i, v in enumerate(states):
            plt.plot(v.y, v.x, "+w")

        for e in edges:
            plt.plot(
                [states[e[0]].y, states[e[1]].y],
                [states[e[0]].x, states[e[1]].x],
                "--g",
            )

        for i in range(1, len(path)):
            plt.plot(
                [states[path[i - 1]].y, states[path[i]].y],
                [states[path[i - 1]].x, states[path[i]].x],
                "r",
            )
        # Start
        plt.plot(states[0].y, states[0].x, "r*")
        # Goal
        plt.plot(self.q_goal.y, self.q_goal.x, "g*")
        plt.title(title)



if __name__ == "__main__":

    if len(sys.argv) != 10:
        print("Usage: {} path_to_grid_map_image K delta_q p max_distance start_x start_y goal_x goal_y".format(sys.argv[0]))
        sys.exit(1)

    # Readings of the inline commands
    map_path = sys.argv[1]
    K = int(sys.argv[2])
    delta_q = float(sys.argv[3])
    p = float(sys.argv[4])
    max_distance = float(sys.argv[5])
    q_start = Point(int(sys.argv[6]), int(sys.argv[7]))
    q_goal = Point(int(sys.argv[8]), int(sys.argv[9]))

    # Load grid map
    image = Image.open(map_path).convert("L")
    grid_map = np.array(image.getdata()).reshape(image.size[1], image.size[0]) / 255
    # binarize the image
    grid_map[grid_map > 0.5] = 1
    grid_map[grid_map <= 0.5] = 0
    # Invert colors to make 0 -> free and 1 -> occupied
    grid_map = (grid_map * -1) + 1

    rrt_star = RRT_star(grid_map, q_start, q_goal, K, delta_q, p, max_distance)
    rrt_star.run()

    if rrt_star.goal_reached:
        print(f"Goal reached in {rrt_star.first_iteration} iterations. Path distance: {rrt_star.length_path(rrt_star.first_path)}")
        print(f"Path distance after {K} iterations: {rrt_star.length_path(rrt_star.path)}")

        # Figure 1: graph and path as soon as the first solution was found
        rrt_star.plot_graph(rrt_star.first_states, rrt_star.first_edges, rrt_star.first_path,
                            f"RRT*: after {rrt_star.first_iteration} iterations")
        # Figure 2: graph and path after K iterations
        rrt_star.plot_graph(rrt_star.states, rrt_star.edges, rrt_star.path, f"RRT*: after {K} iterations")
        plt.show()

    else:
        print("----GOAL WAS NOT REACHED----")
